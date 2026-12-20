"""Request validators, multimodal normalization, and response serializers for decision endpoints.

Supports:
  - POST /v1/systemone (+ /v1/v1/systemone) — TypeSafe / REAX / NInfer schema superset
  - POST /v1/decisions — OpenAI Decisions API
  - POST /v1/decide — AnyJev single & batch (`items`) API
  - GET /v1/stats — decision & sliding-window CoT escalation counters
"""
from __future__ import annotations

import json
import math
from typing import Any

from serve.api.decisions_core import QuestionSpec, ReadoutStats, apply_batch_prior, evaluate_question
from serve.frontend import openai_to_messages

VALID_LAYOUTS = frozenset({"state_first", "schema_first"})
VALID_DEBIAS = frozenset({"none", "l0", "runoff"})
VALID_PRIOR = frozenset({"none", "content_free", "batch"})
VALID_COMBINE = frozenset({"logmean", "mean"})
VALID_THINKING = frozenset({"skip", "low"})


def _check_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name}: expected true or false")
    return val


def _check_float(val: Any, name: str, lo: float | None = None, hi: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ValueError(f"{name}: expected a finite number")
    fv = float(val)
    if lo is not None and fv < lo:
        raise ValueError(f"{name}: expected >= {lo}")
    if hi is not None and fv > hi:
        raise ValueError(f"{name}: expected <= {hi}")
    return fv


def _check_int(val: Any, name: str, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name}: expected an integer")
    if lo is not None and val < lo:
        raise ValueError(f"{name}: expected >= {lo}")
    if hi is not None and val > hi:
        raise ValueError(f"{name}: expected <= {hi}")
    return val


def _normalize_images(raw_images: Any, raw_files: Any = None) -> list[dict]:
    """Normalize top-level `images` / `files` / `input_image` into Basalt image content parts."""
    items: list[Any] = []
    if raw_images is not None:
        if isinstance(raw_images, str):
            items.append(raw_images)
        elif isinstance(raw_images, list):
            items.extend(raw_images)
        else:
            raise ValueError("images: expected a list of image URLs or objects")
    if raw_files is not None:
        if not isinstance(raw_files, list):
            raise ValueError("files: expected a list")
        items.extend(raw_files)
    parts: list[dict] = []
    for item in items:
        if isinstance(item, str):
            parts.append({"type": "image", "source": item})
        elif isinstance(item, dict):
            url = item.get("url") or item.get("source") or (
                item.get("image_url", {}).get("url") if isinstance(item.get("image_url"), dict) else item.get("image_url")
            )
            if not isinstance(url, str) or not url.strip():
                raise ValueError("images: each item must provide a non-empty image URL or data URI")
            parts.append({"type": "image", "source": url})
        else:
            raise ValueError("images: expected string URLs or image objects")
    return parts


def _normalize_conversation(conv: Any, name: str = "conversation") -> list[dict] | None:
    if conv is None:
        return None
    if isinstance(conv, str):
        raise ValueError(
            f"{name}: this server keeps no conversations (stateless): pass the messages list instead of an id"
        )
    if not isinstance(conv, list) or not conv:
        raise ValueError(f"{name}: expected a non-empty list of OpenAI chat messages")
    msgs, _, _ = openai_to_messages({"messages": conv})
    return msgs


def _parse_common_opts(req: dict) -> dict[str, Any]:
    layout = req.get("layout", "state_first")
    if layout not in VALID_LAYOUTS:
        raise ValueError("layout: expected 'state_first' or 'schema_first'")
    runoff = _check_bool(req["runoff"], "runoff") if "runoff" in req else False
    debias = req.get("debias", "runoff" if runoff else "none")
    if isinstance(debias, str):
        debias = debias.lower()
    if debias not in VALID_DEBIAS:
        raise ValueError("debias: expected 'none', 'l0', or 'runoff'")
    prior = req.get("prior", "none")
    if prior not in VALID_PRIOR:
        raise ValueError("prior: expected 'none', 'content_free', or 'batch'")
    combine = req.get("combine", "logmean")
    if combine not in VALID_COMBINE:
        raise ValueError("combine: expected 'logmean' or 'mean'")
    thinking_mode = req.get("thinking_mode", "skip")
    if thinking_mode not in VALID_THINKING:
        raise ValueError("thinking_mode: expected 'skip' or 'low'")
    reasoning_effort = req.get("reasoning_effort")
    if reasoning_effort is not None and not isinstance(reasoning_effort, str):
        raise ValueError("reasoning_effort: expected a string")
    return {
        "layout": layout,
        "debias": debias,
        "canonical_order": _check_bool(req["canonical_order"], "canonical_order") if "canonical_order" in req else False,
        "max_permutations": _check_int(req["max_permutations"], "max_permutations", 1, 260) if req.get("max_permutations") is not None else None,
        "adaptive_shifts": _check_bool(req["adaptive_shifts"], "adaptive_shifts") if "adaptive_shifts" in req else False,
        "adaptive_wave": _check_int(req["adaptive_wave"], "adaptive_wave", 1, 64) if req.get("adaptive_wave") is not None else 2,
        "adaptive_margin": _check_float(req["adaptive_margin"], "adaptive_margin", 0.0) if req.get("adaptive_margin") is not None else 8.5,
        "combine": combine,
        "prior": prior,
        "prior_strength": _check_float(req["prior_strength"], "prior_strength", 0.0, 2.0) if req.get("prior_strength") is not None else 1.0,
        "temperature": _check_float(req["temperature"], "temperature", 1e-4, 100.0) if req.get("temperature") is not None else 1.0,
        "thinking_mode": thinking_mode,
        "reasoning_effort": reasoning_effort,
        "reasoning_margin": _check_float(req["reasoning_margin"], "reasoning_margin", 0.0, 1.0) if req.get("reasoning_margin") is not None else None,
        "reasoning_budget": _check_int(req["reasoning_budget"], "reasoning_budget", 1, 32768) if req.get("reasoning_budget") is not None else None,
        "recheck_margin": _check_float(req["recheck_margin"], "recheck_margin", 0.0, 1.0) if req.get("recheck_margin") is not None else None,
    }


def _parse_question_entry(qid: str, spec: Any) -> QuestionSpec:
    if not isinstance(spec, dict):
        raise ValueError(f"questions.{qid}: expected a JSON object")
    qtype = spec.get("type")
    if qtype in ("yes_no", "predicate"):
        qtype = "noul"
    if qtype not in ("choice", "noul", "score", "box"):
        raise ValueError(f"questions.{qid}.type: expected 'choice', 'noul', 'yes_no', 'score', or 'box'")
    inst = spec.get("instructions") or spec.get("question") or ""
    if not isinstance(inst, str) or not inst.strip():
        raise ValueError(f"questions.{qid}.instructions: expected a non-empty string")
    if qtype == "noul":
        crit = spec.get("criteria")
        f_desc, t_desc = "", ""
        if isinstance(crit, dict):
            f_desc = str(crit.get("false") or "")
            t_desc = str(crit.get("true") or "")
        return QuestionSpec(qid=qid, kind="noul", instructions=inst.strip(), labels=["false", "true"], descriptions=[f_desc, t_desc])
    if qtype == "score":
        crit = spec.get("criteria") if "criteria" in spec else spec.get("options")
        if not isinstance(crit, list) or not (2 <= len(crit) <= 10):
            raise ValueError(f"questions.{qid}.criteria: expected a list of 2..10 ordered level descriptions")
        first_level = _check_int(spec["first_level"], f"questions.{qid}.first_level", 0, 1) if "first_level" in spec else 0
        labels = [str(first_level + i) for i in range(len(crit))]
        descs = [str(x) for x in crit]
        return QuestionSpec(qid=qid, kind="score", instructions=inst.strip(), labels=labels, descriptions=descs, first_level=first_level)
    if qtype == "box":
        step = _check_float(spec["step"], f"questions.{qid}.step", 0.01, 0.25) if "step" in spec else 0.05
        bins = int(round(1.0 / step)) + 1
        if bins > 260:
            raise ValueError(f"questions.{qid}.step: grid exceeds 260 bins")
        labels = [f"{i * step:.4f}".rstrip("0").rstrip(".") or "0" for i in range(bins)]
        return QuestionSpec(qid=qid, kind="box", instructions=inst.strip(), labels=labels, descriptions=list(labels), step=step)
    # choice
    crit = spec.get("criteria") if "criteria" in spec else spec.get("options")
    if isinstance(crit, dict):
        if not (2 <= len(crit) <= 255):
            raise ValueError(f"questions.{qid}.criteria: expected 2..255 options")
        labels = [str(k) for k in crit.keys()]
        descs = [str(v) for v in crit.values()]
    elif isinstance(crit, list):
        if not (2 <= len(crit) <= 255):
            raise ValueError(f"questions.{qid}.options: expected 2..255 options")
        labels = [str(x) for x in crit]
        if len(set(labels)) != len(labels):
            raise ValueError(f"questions.{qid}.options: options must be distinct")
        descs = list(labels)
    else:
        raise ValueError(f"questions.{qid}.criteria: expected a dict or list of 2..255 options")
    return QuestionSpec(qid=qid, kind="choice", instructions=inst.strip(), labels=labels, descriptions=descs)


def _format_answer(q: QuestionSpec, st: ReadoutStats) -> dict[str, Any]:
    probs_dict = {lbl: round(float(p), 8) for lbl, p in zip(q.labels, st.probs)}
    base: dict[str, Any] = {
        "type": q.kind,
        "probabilities": probs_dict,
        "confidence": round(float(st.confidence), 8),
        "margin": round(float(st.margin), 8),
        "label_mass": round(float(st.label_mass), 8),
        "argmax_is_label": bool(st.argmax_is_label),
    }
    if st.route == "cot":
        base["route"] = "cot"
        base["reasoning_tokens"] = st.reasoning_tokens
    if q.kind == "choice":
        best_i = max(range(len(st.probs)), key=lambda i: st.probs[i])
        base["choice"] = q.labels[best_i]
    elif q.kind == "noul":
        base["noul"] = round(float(st.probs[1]), 8)
    elif q.kind == "score":
        exp_val = sum((q.first_level + i) * p for i, p in enumerate(st.probs))
        base["score"] = round(float(exp_val), 8)
        base["legend"] = {lbl: desc for lbl, desc in zip(q.labels, q.descriptions)}
    return base


def _eval_box(svc, state, conv, top_inst: str, q: QuestionSpec, images, image_access, cancel, opts: dict,
              session: str | None = None, stamps: dict | None = None) -> tuple[dict, int, int, int]:
    """Evaluate 4-edge bounding box [x_min, y_min, x_max, y_max] sharing image+state prefix."""
    edges = ("x_min", "y_min", "x_max", "y_max")
    coords: list[float] = []
    edge_info: dict[str, Any] = {}
    in_tok = cached_tok = out_tok = 0
    for edge in edges:
        eq = QuestionSpec(
            qid=f"{q.qid}.{edge}",
            kind="box",
            instructions=f"{q.instructions} — estimate normalized {edge} in [0, 1].",
            labels=q.labels,
            descriptions=q.descriptions,
            step=q.step,
        )
        st = evaluate_question(svc, state, conv, top_inst, eq, images, image_access, cancel,
                               session=session, stamps=stamps, **opts)
        val = sum(float(lbl) * p for lbl, p in zip(q.labels, st.probs))
        coords.append(round(min(1.0, max(0.0, val)), 6))
        edge_info[edge] = {"value": coords[-1], "confidence": round(st.confidence, 8), "label_mass": round(st.label_mass, 8)}
        in_tok += st.input_tokens
        cached_tok += st.cached_tokens
        out_tok += st.output_tokens
    ans = {
        "type": "box",
        "box": coords,
        "edges": edge_info,
        "confidence": round(sum(e["confidence"] for e in edge_info.values()) / 4.0, 8),
        "label_mass": round(sum(e["label_mass"] for e in edge_info.values()) / 4.0, 8),
    }
    return ans, in_tok, cached_tok, out_tok


def run_systemone(svc, req: dict, image_access, cancel, session: str | None = None) -> dict[str, Any]:
    """Execute POST /v1/systemone."""
    questions = req.get("questions")
    if not isinstance(questions, dict) or not (1 <= len(questions) <= 64):
        raise ValueError("questions: expected a non-empty object with 1..64 keyed questions")
    state = req.get("state")
    conv = _normalize_conversation(req.get("conversation"))
    if isinstance(state, list) and state and isinstance(state[0], dict) and "role" in state[0]:
        state = _normalize_conversation(state, name="state")
    top_inst = req.get("instructions") or ""
    if not isinstance(top_inst, str):
        raise ValueError("instructions: expected a string")
    images = _normalize_images(req.get("images"), req.get("files"))
    opts = _parse_common_opts(req)
    qspecs = [_parse_question_entry(str(qid), spec) for qid, spec in questions.items()]

    answers: dict[str, Any] = {}
    in_tok = cached_tok = out_tok = 0
    stamps: dict = {}
    for q in qspecs:
        if q.kind == "box":
            ans, it, ct, ot = _eval_box(svc, state, conv, top_inst, q, images, image_access, cancel, opts,
                                        session=session, stamps=stamps)
            answers[q.qid] = ans
            in_tok += it
            cached_tok += ct
            out_tok += ot
        else:
            st = evaluate_question(svc, state, conv, top_inst, q, images, image_access, cancel,
                                   session=session, stamps=stamps, **opts)
            answers[q.qid] = _format_answer(q, st)
            in_tok += st.input_tokens
            cached_tok += st.cached_tokens
            out_tok += st.output_tokens
    return {
        "model": svc.model,
        "answers": answers,
        "usage": {"input_tokens": in_tok, "cached_tokens": cached_tok, "output_tokens": out_tok},
    }


def run_decisions(svc, req: dict, image_access, cancel, session: str | None = None) -> dict[str, Any]:
    """Execute POST /v1/decisions (OpenAI Decisions API)."""
    if "input" not in req and "state" not in req and "conversation" not in req:
        raise ValueError("input: required")
    state = req.get("input", req.get("state"))
    conv = _normalize_conversation(req.get("conversation"))
    if isinstance(state, list) and state and isinstance(state[0], dict) and "role" in state[0]:
        state = _normalize_conversation(state, name="input")
    images = _normalize_images(req.get("input_image") or req.get("images"), req.get("files"))
    top_inst = req.get("instructions") or ""
    if not isinstance(top_inst, str):
        raise ValueError("instructions: expected a string")
    opts = _parse_common_opts(req)
    stamps: dict = {}

    # Support either keyed `questions` dict or single inline predicate/choice/score decision
    if "questions" in req:
        raw_qs = req["questions"]
        if not isinstance(raw_qs, dict) or not (1 <= len(raw_qs) <= 64):
            raise ValueError("questions: expected a non-empty object with 1..64 entries")
        qspecs = [_parse_question_entry(str(qid), spec) for qid, spec in raw_qs.items()]
        results: dict[str, Any] = {}
        in_tok = cached_tok = out_tok = 0
        for q in qspecs:
            st = evaluate_question(svc, state, conv, top_inst, q, images, image_access, cancel,
                                   session=session, stamps=stamps, **opts)
            results[q.qid] = _format_answer(q, st)
            in_tok += st.input_tokens
            cached_tok += st.cached_tokens
            out_tok += st.output_tokens
        return {
            "object": "decision",
            "model": svc.model,
            "decisions": results,
            "usage": {"input_tokens": in_tok, "cached_tokens": cached_tok, "output_tokens": out_tok},
        }

    # Inline single decision: predicate | choice | score
    if "predicate" in req:
        q = _parse_question_entry("decision", {"type": "noul", "instructions": req["predicate"]})
    elif "choice" in req:
        ch = req["choice"]
        if isinstance(ch, dict):
            q = _parse_question_entry("decision", {"type": "choice", **ch})
        else:
            q = _parse_question_entry("decision", {"type": "choice", "instructions": req.get("question", "Choose the best option."), "options": ch})
    elif "score" in req:
        sc = req["score"]
        if isinstance(sc, dict):
            q = _parse_question_entry("decision", {"type": "score", **sc})
        else:
            q = _parse_question_entry("decision", {"type": "score", "instructions": req.get("question", "Score the input."), "criteria": sc})
    else:
        raise ValueError("expected one of 'questions', 'predicate', 'choice', or 'score'")

    st = evaluate_question(svc, state, conv, top_inst, q, images, image_access, cancel,
                           session=session, stamps=stamps, **opts)
    ans = _format_answer(q, st)
    return {
        "object": "decision",
        "model": svc.model,
        **ans,
        "usage": {"input_tokens": st.input_tokens, "cached_tokens": st.cached_tokens, "output_tokens": st.output_tokens},
    }


def _parse_decide_item(item: Any, defaults: dict[str, Any]) -> tuple[Any, Any, list[dict], QuestionSpec, dict[str, Any]]:
    if not isinstance(item, dict):
        raise ValueError("decide item: expected a JSON object")
    kind = item.get("kind", "choice")
    if kind in ("yes_no", "predicate"):
        kind = "noul"
    if kind not in ("choice", "noul", "score"):
        raise ValueError("kind: expected 'choice', 'yes_no', 'noul', or 'score'")
    question = item.get("question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question: expected a non-empty string")
    if kind == "noul":
        q = QuestionSpec(qid="decide", kind="noul", instructions=question.strip(), labels=["No", "Yes"], descriptions=["", ""])
    elif kind == "score":
        opts_list = item.get("options") or item.get("criteria")
        if not isinstance(opts_list, list) or not (2 <= len(opts_list) <= 10):
            raise ValueError("options: score requires 2..10 ordered level strings")
        first_level = _check_int(item["first_level"], "first_level", 0, 1) if "first_level" in item else 1
        q = QuestionSpec(qid="decide", kind="score", instructions=question.strip(),
                         labels=[str(x) for x in opts_list], descriptions=[str(x) for x in opts_list], first_level=first_level)
    else:
        opts_list = item.get("options") or item.get("criteria")
        if not isinstance(opts_list, list) or not (2 <= len(opts_list) <= 255):
            raise ValueError("options: choice requires 2..255 distinct options")
        labels = [str(x) for x in opts_list]
        if len(set(labels)) != len(labels):
            raise ValueError("options: must be distinct")
        q = QuestionSpec(qid="decide", kind="choice", instructions=question.strip(), labels=labels, descriptions=list(labels))

    merged = {**defaults, **{k: v for k, v in item.items() if k in (
        "layout", "debias", "runoff", "canonical_order", "max_permutations", "adaptive_shifts", "adaptive_wave",
        "adaptive_margin", "combine", "prior", "prior_strength", "temperature", "thinking_mode", "reasoning_effort",
        "reasoning_margin", "reasoning_budget", "recheck_margin",
    )}}
    level = item.get("level", defaults.get("level", "raw"))
    if isinstance(level, str) and level.lower() == "l0" and "debias" not in item:
        merged["debias"] = "l0"
    opts = _parse_common_opts(merged)
    opts["adaptive_cot"] = _check_bool(item["adaptive"], "adaptive") if "adaptive" in item else bool(defaults.get("adaptive", False))
    opts["tau"] = _check_float(item["tau"], "tau", 0.0) if "tau" in item else float(defaults.get("tau", 0.5))

    state = item.get("state", "")
    conv = _normalize_conversation(item.get("conversation"))
    if isinstance(state, list) and state and isinstance(state[0], dict) and "role" in state[0]:
        state = _normalize_conversation(state, name="state")
    images = _normalize_images(item.get("images"), item.get("files"))
    return state, conv, images, q, opts


def _format_decide_resp(q: QuestionSpec, st: ReadoutStats) -> dict[str, Any]:
    best_i = max(range(len(st.probs)), key=lambda i: st.probs[i])
    resp: dict[str, Any] = {
        "answer": q.labels[best_i],
        "index": best_i,
        "probs": {lbl: round(float(p), 8) for lbl, p in zip(q.labels, st.probs)},
        "margin": round(float(st.log_margin), 8),
        "prob_margin": round(float(st.margin), 8),
        "label_mass": round(float(st.label_mass), 8),
        "argmax_is_label": bool(st.argmax_is_label),
        "route": st.route,
    }
    if q.kind == "score":
        resp["value"] = round(float(sum((q.first_level + i) * p for i, p in enumerate(st.probs))), 8)
    if st.route == "cot":
        if st.first_pass is not None:
            resp["first_pass"] = st.first_pass
        resp["reasoning_tokens"] = st.reasoning_tokens
    return resp


def _state_group_key(state: Any, conv: Any, images: list[dict]) -> str:
    return json.dumps({"s": state, "c": conv, "i": images}, ensure_ascii=False, sort_keys=True, default=str)


def run_decide(svc, req: dict, image_access, cancel, session: str | None = None) -> dict[str, Any]:
    """Execute POST /v1/decide (AnyJev single item or batch `items` grouped by shared state/images)."""
    defaults = {k: v for k, v in req.items() if k != "items"}
    if "items" in req:
        items = req["items"]
        if not isinstance(items, list) or not (1 <= len(items) <= 256):
            raise ValueError("items: expected a non-empty list of 1..256 decision items")
        parsed = [_parse_decide_item(it, defaults) for it in items]
        # Group by shared (state, conversation, images) to maximize engine ckpt_at prefix reuse, then restore order
        groups: dict[str, list[int]] = {}
        for idx, (st_v, conv_v, imgs_v, _, _) in enumerate(parsed):
            groups.setdefault(_state_group_key(st_v, conv_v, imgs_v), []).append(idx)
        stats_by_idx: list[ReadoutStats | None] = [None] * len(parsed)
        for idxs in groups.values():
            grp_stamps: dict = {}
            for idx in idxs:
                st_v, conv_v, imgs_v, q, opts = parsed[idx]
                stats_by_idx[idx] = evaluate_question(svc, st_v, conv_v, "", q, imgs_v, image_access, cancel,
                                                      session=session, stamps=grp_stamps, **opts)
        # Optional batch prior across homogeneous items
        if req.get("prior") == "batch" and all(s is not None for s in stats_by_idx):
            apply_batch_prior([s for s in stats_by_idx if s is not None],
                              prior_strength=float(req.get("prior_strength", 0.75)),
                              temperature=float(req.get("temperature", 1.0)))
        decisions = [_format_decide_resp(parsed[i][3], stats_by_idx[i]) for i in range(len(parsed))]
        return {"decisions": decisions}

    st_v, conv_v, imgs_v, q, opts = _parse_decide_item(req, {})
    st = evaluate_question(svc, st_v, conv_v, "", q, imgs_v, image_access, cancel, session=session, stamps={}, **opts)
    return _format_decide_resp(q, st)
