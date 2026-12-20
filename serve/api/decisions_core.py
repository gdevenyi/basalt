"""Core decision engine for /v1/systemone, /v1/decisions, and /v1/decide.

Provides zero-decode exact full-vocab candidate logprob readout, BPE-safe 2..255 option codebooks
(A..Z, multi-digit, and automatic 2-level A0..Z9 fallback for digit-grouping tokenizers), shared-state
prefix checkpoint planning, AnyJev L0 cyclic-shift debiasing with prior calibration and adaptive rotation
budgets, NInfer-style runoff, configurable always-think skip vs low CoT, and thread-safe sliding-window
CoT escalation caps.
"""
from __future__ import annotations

import collections
import contextlib
import json
import math
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from serve.api.logprobs import CKPT_AT_KEY, DISPOSABLE_KEY, READOUT_KEY
from serve.util.text import Detokenizer, StopMatcher

STATE_SPLIT = "\u2063BASALT_STATE_SPLIT\u2063"
DEFAULT_SYSTEM_PROMPT = (
    "You are a decision function. You will be given a state and one question. "
    "Reply with the answer label only: no words, no punctuation, no explanation."
)
COT_SYSTEM_PROMPT = (
    "You are a decision function. Think briefly through the state and question, then give only the "
    "final answer label."
)
CONTENT_FREE_PROBES = ("N/A", "", "[MASK]")


class DecisionBudget:
    """Thread-safe sliding-window escalation cap and counter for GET /v1/stats."""

    def __init__(self, max_cot_share: float = -1.0, cot_window: int = 1000, default_budget: int = 512):
        self._lock = threading.Lock()
        self.max_cot_share = (
            float(max_cot_share) if isinstance(max_cot_share, (int, float)) and not isinstance(max_cot_share, bool) else -1.0
        )
        self.cot_window = (
            int(cot_window) if isinstance(cot_window, int) and not isinstance(cot_window, bool) else 1000
        )
        self.default_budget = max(
            1, int(default_budget) if isinstance(default_budget, int) and not isinstance(default_budget, bool) else 512
        )
        self.decisions = 0
        self.escalated = 0
        self._window: collections.deque[int] | None = (
            collections.deque(maxlen=self.cot_window) if self.cot_window > 0 else None
        )

    def _window_state(self) -> tuple[int, int]:
        if self._window is None:
            return self.escalated, self.decisions
        return sum(self._window), len(self._window)

    def record_fast(self) -> None:
        with self._lock:
            self.decisions += 1
            if self._window is not None:
                self._window.append(0)

    def try_reserve_cot(self, force: bool = False) -> bool:
        """Reserve an escalation slot under lock BEFORE generation starts."""
        with self._lock:
            if not force and self.max_cot_share >= 0.0:
                if self.max_cot_share <= 0.0:
                    self.decisions += 1
                    if self._window is not None:
                        self._window.append(0)
                    return False
                win_esc, win_n = self._window_state()
                if self._window is not None and win_n >= self.cot_window:
                    next_n = self.cot_window
                    # Evicting the oldest entry if full lowers win_esc by oldest entry
                    next_esc = win_esc - self._window[0] + 1
                else:
                    next_n = win_n + 1
                    next_esc = win_esc + 1
                limit = math.ceil(self.max_cot_share * next_n - 1e-9)
                if next_esc > limit:
                    self.decisions += 1
                    if self._window is not None:
                        self._window.append(0)
                    return False
            self.decisions += 1
            self.escalated += 1
            if self._window is not None:
                self._window.append(1)
            return True

    def stats(self) -> dict[str, Any]:
        with self._lock:
            cot_share = (self.escalated / self.decisions) if self.decisions > 0 else 0.0
            out: dict[str, Any] = {
                "decisions": self.decisions,
                "escalated": self.escalated,
                "cot_share": round(cot_share, 6),
            }
            if self._window is not None:
                win_n = len(self._window)
                out["window_cot_share"] = round((sum(self._window) / win_n) if win_n > 0 else 0.0, 6)
            return out


@dataclass
class ReadoutStats:
    probs: list[float]
    raw_logprobs: list[float]
    label_mass: float
    confidence: float
    margin: float
    log_margin: float
    argmax_is_label: bool
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    route: str = "one_forward"
    first_pass: dict[str, Any] | None = None
    reasoning_tokens: int = 0
    shifts_used: int = 1


@dataclass
class QuestionSpec:
    qid: str
    kind: str  # "choice" | "noul" | "score" | "box"
    instructions: str
    labels: list[str] = field(default_factory=list)
    descriptions: list[str] = field(default_factory=list)
    first_level: int = 0
    step: float = 0.05


def _single_bpe_safe_id(tok, label: str, probe_tail: str = "") -> int | None:
    """Return single token ID for `label` if round-trip single-token and BPE-merge safe after `probe_tail`."""
    ids = tok.encode(label, parse_special=False)
    if len(ids) != 1:
        return None
    tid = int(ids[0])
    if probe_tail:
        base = tok.encode(probe_tail, parse_special=False)
        comb = tok.encode(probe_tail + label, parse_special=False)
        if comb != base + [tid]:
            return None
    return tid


def _digits_split_cleanly(tok) -> bool:
    """True if single digits '0'..'9' stay unmerged in multi-digit strings (not a digit-grouping tokenizer)."""
    dids = []
    for d in "0123456789":
        e = tok.encode(d, parse_special=False)
        if len(e) != 1:
            return False
        dids.append(int(e[0]))
    return (
        tok.encode("00", parse_special=False) == [dids[0], dids[0]]
        and tok.encode("12", parse_special=False) == [dids[1], dids[2]]
        and tok.encode("98", parse_special=False) == [dids[9], dids[8]]
    )


def build_codebook(tok, count: int, kind: str, first_level: int = 0, probe_tail: str = "") -> dict[str, Any]:
    """Select BPE-safe codebook for `kind` and `count` options.

    Returns {"mode": "single"|"trie", "codes": [...], "ids": [...], "groups": ...}.
    """
    if kind == "noul":
        pos = [t for w in ("Yes", "yes") if (t := _single_bpe_safe_id(tok, w, probe_tail)) is not None]
        neg = [t for w in ("No", "no") if (t := _single_bpe_safe_id(tok, w, probe_tail)) is not None]
        pos = list(dict.fromkeys(pos))
        neg = list(dict.fromkeys(neg))
        if pos and neg and not (set(pos) & set(neg)):
            return {"mode": "noul_words", "codes": ["No", "Yes"], "false_ids": neg, "true_ids": pos}
        # Fallback for toy/byte tokenizers where "Yes"/"No" are multi-token
        a = _single_bpe_safe_id(tok, "N", probe_tail) or _single_bpe_safe_id(tok, "0", probe_tail)
        b = _single_bpe_safe_id(tok, "Y", probe_tail) or _single_bpe_safe_id(tok, "1", probe_tail)
        if a is not None and b is not None and a != b:
            return {"mode": "noul_words", "codes": ["N", "Y"], "false_ids": [a], "true_ids": [b]}
        raise ValueError("tokenizer cannot encode single-token binary decision labels")

    if kind == "score" and 2 <= count <= 10:
        codes = [str(first_level + i) for i in range(count)]
        ids = [_single_bpe_safe_id(tok, c, probe_tail) for c in codes]
        if all(x is not None for x in ids) and len(set(ids)) == count:
            return {"mode": "single", "codes": codes, "ids": [int(x) for x in ids], "cue": "number"}
        # e.g., first_level=1 with 10 levels where "10" is 2 tokens: fall through to A..J
        codes = [chr(ord("A") + i) for i in range(count)]
        ids = [_single_bpe_safe_id(tok, c, probe_tail) for c in codes]
        if all(x is not None for x in ids) and len(set(ids)) == count:
            return {"mode": "single", "codes": codes, "ids": [int(x) for x in ids], "cue": "letter"}

    if count <= 26:
        codes = [chr(ord("A") + i) for i in range(count)]
        ids = [_single_bpe_safe_id(tok, c, probe_tail) for c in codes]
        if all(x is not None for x in ids) and len(set(ids)) == count:
            return {"mode": "single", "codes": codes, "ids": [int(x) for x in ids], "cue": "letter"}

    if count > 260:
        raise ValueError(f"at most 260 options supported, got {count}")

    # >26 options: prefer fixed-width decimal digits when digits stay unmerged; else 2-level A0..Z9 trie.
    if _digits_split_cleanly(tok):
        width = 2 if count <= 100 else 3
        codes = [f"{i:0{width}d}" for i in range(count)]
        token_seqs = [[int(t) for t in tok.encode(c, parse_special=False)] for c in codes]
        if all(len(s) == width for s in token_seqs):
            return {"mode": "trie", "codes": codes, "seqs": token_seqs, "cue": f"{width}-digit code"}

    # Automatic 2-level A0..Z9 fallback (works on digit-grouping tokenizers: Tekken v15, Muse, DeepSeek, Inkling, Flint)
    letters = [chr(ord("A") + i) for i in range(26)]
    digits = list("0123456789")
    codes, seqs = [], []
    for i in range(count):
        L, d = letters[i // 10], digits[i % 10]
        lid = _single_bpe_safe_id(tok, L, probe_tail)
        did = _single_bpe_safe_id(tok, d, "")
        if lid is None or did is None:
            raise ValueError(f"tokenizer cannot encode 2-level label {L}{d}")
        if tok.encode(L + d, parse_special=False) != [lid, did]:
            # Still factor cleanly via explicit 2-step token IDs [lid, did]
            pass
        codes.append(f"{L}{d}")
        seqs.append([lid, did])
    return {"mode": "trie", "codes": codes, "seqs": seqs, "cue": "2-character code"}


def _format_state_text(state: Any) -> str:
    if state is None:
        return "(empty)"
    if isinstance(state, str):
        return state if state else "(empty)"
    return json.dumps(state, ensure_ascii=False, sort_keys=True)


def _is_chat_messages(state: Any) -> bool:
    return (
        isinstance(state, list)
        and len(state) > 0
        and all(isinstance(m, dict) and isinstance(m.get("role"), str) for m in state)
    )


def _question_body(q: QuestionSpec, codes: list[str], order: list[int] | None = None) -> tuple[str, str]:
    """Return (question_prefix, permutation_suffix) for `q`."""
    idx_order = order if order is not None else list(range(len(q.labels)))
    q_prefix = f"Question: {q.instructions}\n"
    if q.kind == "noul":
        first_word = "Yes or No" if idx_order == [0, 1] else "No or Yes"
        if q.descriptions and any(q.descriptions):
            lines = [f"- {q.labels[i]}: {q.descriptions[i]}" for i in idx_order if q.descriptions[i]]
            body = ("\n".join(lines) + "\n") if lines else ""
        else:
            body = ""
        return q_prefix, f"{body}Answer {first_word}."
    if q.kind == "score":
        q_prefix += "Pick the level that applies (the levels are ordered):\n"
        lines = [f"{codes[pos]}. {q.descriptions[i] or q.labels[i]}" for pos, i in enumerate(idx_order)]
        return q_prefix, "\n".join(lines) + "\nAnswer with the label only."
    if q.kind == "box":
        q_prefix += "Pick the coordinate bin that best matches the edge:\n"
        lines = [f"{codes[pos]}. {q.descriptions[i]}" for pos, i in enumerate(idx_order)]
        return q_prefix, "\n".join(lines) + "\nAnswer with the label only."
    # choice
    q_prefix += "Options:\n"
    lines = []
    for pos, i in enumerate(idx_order):
        desc = q.descriptions[i]
        lbl = q.labels[i]
        text = f"{lbl}: {desc}" if (desc and desc != lbl) else lbl
        lines.append(f"{codes[pos]}. {text}")
    return q_prefix, "\n".join(lines) + "\nAnswer with the label only."


def build_messages_for_decision(
    state: Any,
    conversation: Any,
    top_instructions: str,
    q_prefix: str,
    q_suffix: str,
    images: list[dict] | None,
    layout: str = "state_first",
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> tuple[list[dict], bool]:
    """Build normalized messages ending with role='user' (never breaking continued_reply).

    Returns (messages, has_split_marker).
    """
    sys_text = f"{system_prompt}\n\n{top_instructions}".strip() if top_instructions else system_prompt
    # Live conversation prefix reuse: preserve exact prior messages verbatim so token prefix hits ConvCheckpoint
    chat_history = conversation if _is_chat_messages(conversation) else (state if _is_chat_messages(state) else None)
    if chat_history is not None:
        msgs = [dict(m) for m in chat_history]
        tail_text = f"{STATE_SPLIT}{q_prefix}{q_suffix}"
        if images:
            content: Any = [*images, {"type": "text", "text": tail_text}]
        else:
            content = tail_text
        if top_instructions and not any(m.get("role") == "system" for m in msgs):
            msgs.insert(0, {"role": "system", "content": sys_text})
        msgs.append({"role": "user", "content": content})
        return msgs, True

    state_str = _format_state_text(state)
    if layout == "schema_first":
        user_text = f"{q_prefix}{q_suffix}\n\nState:\n{state_str}"
        has_split = False
    else:
        user_text = f"State:\n{state_str}\n\n{STATE_SPLIT}{q_prefix}{q_suffix}"
        has_split = True

    user_content: Any = [*images, {"type": "text", "text": user_text}] if images else user_text
    return [{"role": "system", "content": sys_text}, {"role": "user", "content": user_content}], has_split


def _lcp_len(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _prepare_prompt_ids(svc, messages: list[dict], kwargs: dict, image_access, append_empty_think: bool) -> tuple[list[int], str | None]:
    """Tokenize prompt (including any vision media) and optionally append dialect.empty_think_prefill."""
    ids, _, _ = svc.prepare(messages, None, kwargs, max_new=1, image_access=image_access)
    emb = getattr(svc.embeddings, "path", None)
    svc.embeddings.path = None
    if hasattr(ids, "ids"):
        ids = ids.ids()
    ids = list(ids)
    if append_empty_think and svc.dialect.none_effort and svc.dialect.empty_think_prefill:
        ids = ids + list(svc.tok.encode(svc.dialect.empty_think_prefill, parse_special=True))
    return ids, emb


def _strip_split(messages: list[dict]) -> tuple[list[dict], list[dict]]:
    """Return (clean_messages, prefix_only_messages) by splitting at STATE_SPLIT inside the final user message."""
    clean = []
    prefix_only = []
    for idx, m in enumerate(messages):
        if idx < len(messages) - 1:
            clean.append(m)
            prefix_only.append(m)
            continue
        content = m.get("content")
        if isinstance(content, str):
            pre, sep, post = content.partition(STATE_SPLIT)
            clean.append({**m, "content": pre + post})
            prefix_only.append({**m, "content": pre if sep else content})
        elif isinstance(content, list):
            c_parts, p_parts = [], []
            for p in content:
                if isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str):
                    pre, sep, post = p["text"].partition(STATE_SPLIT)
                    c_parts.append({**p, "text": pre + post})
                    p_parts.append({**p, "text": pre if sep else p["text"]})
                else:
                    c_parts.append(p)
                    p_parts.append(p)
            clean.append({**m, "content": c_parts})
            prefix_only.append({**m, "content": p_parts})
        else:
            clean.append(m)
            prefix_only.append(m)
    return clean, prefix_only


def _encode_with_ckpt(svc, messages: list[dict], has_split: bool, thinking_mode: str, reasoning_effort: str | None,
                      image_access) -> tuple[list[int], int | None, str | None]:
    """Encode prompt and compute exact shared-state `ckpt_at` boundary when `has_split` is True."""
    skip_think = thinking_mode == "skip"
    kw = {"enable_thinking": False} if skip_think else {"enable_thinking": True, "reasoning_effort": reasoning_effort or "low"}
    clean_msgs, prefix_msgs = _strip_split(messages) if has_split else (messages, messages)
    full_ids, emb = _prepare_prompt_ids(svc, clean_msgs, kw, image_access, append_empty_think=skip_think)
    ckpt_at = None
    if has_split and len(full_ids) >= 32:
        # Compute prefix token boundary cleanly without re-encoding images: tokenize text-only prefix when no media,
        # or find exact LCP with a dummy suffix message when media is absent.
        if emb is None:
            dummy_msgs = list(prefix_msgs[:-1]) + [{**prefix_msgs[-1], "content": _append_dummy(prefix_msgs[-1].get("content"))}]
            dummy_ids, _ = _prepare_prompt_ids(svc, dummy_msgs, kw, image_access, append_empty_think=skip_think)
            lcp = _lcp_len(full_ids, dummy_ids)
            if 16 <= lcp < len(full_ids) - 1:
                ckpt_at = lcp
    return full_ids, ckpt_at, emb


def _append_dummy(content: Any) -> Any:
    marker = "Question: _\nAnswer."
    if isinstance(content, str):
        return content + marker
    if isinstance(content, list):
        return [*content, {"type": "text", "text": marker}]
    return marker


def _softmax_from_logprobs(raw_lps: list[float], temperature: float = 1.0) -> list[float]:
    t = max(1e-6, float(temperature))
    scaled = [lp / t for lp in raw_lps]
    finite = [v for v in scaled if math.isfinite(v)]
    if not finite:
        return [1.0 / len(raw_lps)] * len(raw_lps)
    mx = max(finite)
    exps = [math.exp(v - mx) if math.isfinite(v) else 0.0 for v in scaled]
    total = sum(exps)
    if total <= 0.0:
        return [1.0 / len(raw_lps)] * len(raw_lps)
    return [e / total for e in exps]


def _stats_from_raw(raw_lps: list[float], argmax_is_label: bool, temperature: float = 1.0,
                    input_tokens: int = 0, cached_tokens: int = 0) -> ReadoutStats:
    probs = _softmax_from_logprobs(raw_lps, temperature)
    label_mass = sum(math.exp(lp) for lp in raw_lps if math.isfinite(lp))
    s_probs = sorted(probs, reverse=True)
    s_lps = sorted(raw_lps, reverse=True)
    margin = s_probs[0] - (s_probs[1] if len(s_probs) > 1 else 0.0)
    log_margin = (s_lps[0] - s_lps[1]) if (len(s_lps) > 1 and math.isfinite(s_lps[0]) and math.isfinite(s_lps[1])) else 0.0
    return ReadoutStats(
        probs=probs,
        raw_logprobs=raw_lps,
        label_mass=min(1.0, max(0.0, label_mass)),
        confidence=max(probs) * min(1.0, max(0.0, label_mass)),
        margin=margin,
        log_margin=log_margin,
        argmax_is_label=argmax_is_label,
        input_tokens=input_tokens,
        cached_tokens=cached_tokens,
    )


def _eval_codebook_once(svc, prompt_ids: list[int], codebook: dict, ckpt_at: int | None, embeddings: str | None,
                        cancel, temperature: float = 1.0, disposable: bool = True,
                        session: str | None = None, stamps: dict | None = None) -> ReadoutStats:
    """Run zero-decode readout over `codebook` (single-token, noul_words, or multi-level trie)."""
    mode = codebook["mode"]
    if mode == "single":
        cids = codebook["ids"]
        res = svc.readout(prompt_ids, cids, ckpt_at=ckpt_at, disposable=disposable, cancel=cancel,
                          embeddings=embeddings, session=session, stamps=stamps)
        lps = [float(res["logprobs"].get(tid, -math.inf)) for tid in cids]
        return _stats_from_raw(lps, res["argmax_id"] in cids, temperature, res["prompt_tokens"], res["reused"])

    if mode == "noul_words":
        fids, tids = codebook["false_ids"], codebook["true_ids"]
        all_ids = list(dict.fromkeys(fids + tids))
        res = svc.readout(prompt_ids, all_ids, ckpt_at=ckpt_at, disposable=disposable, cancel=cancel,
                          embeddings=embeddings, session=session, stamps=stamps)
        p_false = sum(math.exp(res["logprobs"][i]) for i in fids if math.isfinite(res["logprobs"].get(i, -math.inf)))
        p_true = sum(math.exp(res["logprobs"][i]) for i in tids if math.isfinite(res["logprobs"].get(i, -math.inf)))
        lp_false = math.log(p_false) if p_false > 0.0 else -math.inf
        lp_true = math.log(p_true) if p_true > 0.0 else -math.inf
        return _stats_from_raw([lp_false, lp_true], res["argmax_id"] in all_ids, temperature, res["prompt_tokens"], res["reused"])

    # Multi-level prefix-cached trie (2-level A0..Z9 or 2/3-digit fixed-width codes)
    seqs: list[list[int]] = codebook["seqs"]
    in_tok = 0
    cached_tok = 0
    root_argmax_ok = False

    def walk(prefix_extra: list[int], indices: list[int], depth: int, base_lp: float, use_ckpt: int | None) -> dict[int, float]:
        nonlocal in_tok, cached_tok, root_argmax_ok
        by_tok: dict[int, list[int]] = {}
        for idx in indices:
            by_tok.setdefault(seqs[idx][depth], []).append(idx)
        cids = list(by_tok.keys())
        cur_ids = prompt_ids + prefix_extra
        res = svc.readout(cur_ids, cids, ckpt_at=use_ckpt, disposable=True, cancel=cancel,
                          embeddings=embeddings, session=session, stamps=stamps)
        in_tok += res["prompt_tokens"]
        cached_tok += res["reused"]
        if depth == 0:
            root_argmax_ok = res["argmax_id"] in cids
        out_lps: dict[int, float] = {}
        # Keep top branches at depth 0 if huge; for <=26 letters, all active branches with mass > 1e-6 are scored
        lps_here = [(tid, float(res["logprobs"].get(tid, -math.inf))) for tid in cids]
        best_here = max((lp for _, lp in lps_here if math.isfinite(lp)), default=-math.inf)
        for tid, lp in lps_here:
            child_idxs = by_tok[tid]
            if len(seqs[child_idxs[0]]) == depth + 1:
                for idx in child_idxs:
                    out_lps[idx] = base_lp + lp
            else:
                if not math.isfinite(lp) or (math.isfinite(best_here) and lp < best_here - 14.0):
                    for idx in child_idxs:
                        out_lps[idx] = -math.inf
                else:
                    sub_ckpt = len(prompt_ids) if depth == 0 and len(prompt_ids) >= 16 else None
                    out_lps.update(walk(prefix_extra + [tid], child_idxs, depth + 1, base_lp + lp, sub_ckpt))
        return out_lps

    lp_map = walk([], list(range(len(seqs))), 0, 0.0, ckpt_at)
    raw_lps = [lp_map.get(i, -math.inf) for i in range(len(seqs))]
    return _stats_from_raw(raw_lps, root_argmax_ok, temperature, in_tok, cached_tok)


def l0_spread_order(k: int) -> list[int]:
    """Maximally spread cyclic shift order (van der Corput-like) starting with shift 0."""
    if k <= 1:
        return [0]
    order = [0]
    seen = {0}
    step = k
    while len(order) < k:
        step = max(1, step // 2)
        for s in range(0, k, step):
            if s not in seen:
                seen.add(s)
                order.append(s)
    return order


def l0_cyclic_shift(k: int, shift: int) -> list[int]:
    return [(i + shift) % k for i in range(k)]


def _canonical_perm(labels: list[str], descriptions: list[str]) -> list[int]:
    """Deterministic caller-order-invariant index permutation."""
    return sorted(range(len(labels)), key=lambda i: (labels[i], descriptions[i], i))


def _unlink_emb(emb: str | None) -> None:
    if emb:
        Path(emb).unlink(missing_ok=True)


def _cot_then_readout(svc, messages: list[dict], codebook: dict, reasoning_effort: str | None,
                      reasoning_budget: int, image_access, cancel, temperature: float = 1.0,
                      session: str | None = None, stamps: dict | None = None) -> ReadoutStats:
    """Run bounded model-native CoT (stopped at dialect.reasoning_close), then exact 0-decode label readout."""
    clean_msgs, _ = _strip_split(messages)
    kw = {"enable_thinking": True, "reasoning_effort": reasoning_effort or "low"}
    prompt_ids, emb = _prepare_prompt_ids(svc, clean_msgs, kw, image_access, append_empty_think=False)
    try:
        close_str = svc.dialect.reasoning_close or "</think>"
        stops = StopMatcher([close_str])
        detok = Detokenizer(svc.tok, svc.marks)
        gen_ids: list[int] = []
        eos_set = set(svc.stop_ids)
        sampling = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, DISPOSABLE_KEY: True}
        par = bool(getattr(svc.engine, "batch", 0))
        ctx = contextlib.nullcontext() if par else svc.fifo
        gen_kw = {"embeddings": emb, "session": session}
        if stamps is not None:
            gen_kw["stamps"] = stamps
        with ctx:
            for tok_id in svc.engine.generate(prompt_ids, reasoning_budget, sampling, cancel, **gen_kw):
                if tok_id is None:
                    continue
                tid = int(tok_id)
                if tid in eos_set:
                    break
                gen_ids.append(tid)
                piece = detok.push(tid)
                stops.push(piece)
                if stops.hit is not None:
                    break
        closed = stops.hit is not None
        cue_text = ("" if closed else close_str) + (svc.dialect.answer_lead or "")
        cue_ids = list(svc.tok.encode(cue_text, parse_special=True)) if cue_text else []
        final_ids = prompt_ids + gen_ids + cue_ids
        st = _eval_codebook_once(svc, final_ids, codebook, ckpt_at=None, embeddings=emb, cancel=cancel,
                                 temperature=temperature, disposable=True, session=session, stamps=stamps)
        st.output_tokens = len(gen_ids)
        st.reasoning_tokens = len(gen_ids)
        st.route = "cot"
        return st
    finally:
        _unlink_emb(emb)


def evaluate_question(
    svc,
    state: Any,
    conversation: Any,
    top_instructions: str,
    q: QuestionSpec,
    images: list[dict] | None,
    image_access,
    cancel,
    *,
    layout: str = "state_first",
    debias: str = "none",
    canonical_order: bool = False,
    max_permutations: int | None = None,
    adaptive_shifts: bool = False,
    adaptive_wave: int = 2,
    adaptive_margin: float = 8.5,
    combine: str = "logmean",
    prior: str = "none",
    prior_strength: float = 1.0,
    temperature: float = 1.0,
    thinking_mode: str = "skip",
    reasoning_effort: str | None = None,
    reasoning_margin: float | None = None,
    reasoning_budget: int | None = None,
    recheck_margin: float | None = None,
    adaptive_cot: bool = False,
    tau: float = 0.5,
    session: str | None = None,
    stamps: dict | None = None,
) -> ReadoutStats:
    """Evaluate a single typed question with shared-state prefix reuse, optional debiasing, and optional CoT."""
    k = len(q.labels)
    budget_obj: DecisionBudget = svc.decision_budget
    cot_budget = int(reasoning_budget) if reasoning_budget is not None else budget_obj.default_budget
    if stamps is None:
        stamps = {}

    # Option canonicalization for caller-order invariance
    base_perm = _canonical_perm(q.labels, q.descriptions) if (canonical_order and q.kind == "choice") else list(range(k))
    inv_base = [0] * k
    for pos, orig in enumerate(base_perm):
        inv_base[orig] = pos
    q_work = QuestionSpec(
        qid=q.qid,
        kind=q.kind,
        instructions=q.instructions,
        labels=[q.labels[i] for i in base_perm],
        descriptions=[q.descriptions[i] for i in base_perm],
        first_level=q.first_level,
        step=q.step,
    )

    codebook = build_codebook(svc.tok, k, q_work.kind, first_level=q_work.first_level)

    # Direct thinking_mode="low": CoT first, then exact readout
    if thinking_mode == "low":
        q_pre, q_suf = _question_body(q_work, codebook["codes"])
        msgs, _ = build_messages_for_decision(state, conversation, top_instructions, q_pre, q_suf, images,
                                              layout=layout, system_prompt=COT_SYSTEM_PROMPT)
        budget_obj.try_reserve_cot(force=True)
        st = _cot_then_readout(svc, msgs, codebook, reasoning_effort, cot_budget, image_access, cancel, temperature,
                               session=session, stamps=stamps)
        return _unpermute_stats(st, base_perm)

    def run_perm(order: list[int], state_override: Any = None, conv_override: Any = None,
                 imgs_override: list[dict] | None = None, is_probe: bool = False) -> ReadoutStats:
        q_pre, q_suf = _question_body(q_work, codebook["codes"], order=order)
        use_state = state_override if is_probe else state
        use_conv = conv_override if is_probe else conversation
        use_imgs = imgs_override if is_probe else images
        msgs, has_split = build_messages_for_decision(use_state, use_conv, top_instructions, q_pre, q_suf, use_imgs, layout=layout)
        prompt_ids, ckpt_at, emb = _encode_with_ckpt(svc, msgs, has_split, "skip", None, image_access)
        try:
            st = _eval_codebook_once(svc, prompt_ids, codebook, ckpt_at, emb, cancel, temperature=1.0, disposable=True,
                                     session=None if is_probe else session, stamps=None if is_probe else stamps)
        finally:
            _unlink_emb(emb)
        # Map positional logprobs back into q_work option order
        un_lps = [-math.inf] * k
        if q_work.kind == "noul":
            # noul_words already returns [false, true] directly (option-bound Yes/No!)
            un_lps = list(st.raw_logprobs)
        else:
            for pos, opt_idx in enumerate(order):
                un_lps[opt_idx] = st.raw_logprobs[pos]
        return _stats_from_raw(un_lps, st.argmax_is_label, temperature=temperature,
                               input_tokens=st.input_tokens, cached_tokens=st.cached_tokens)

    # Runoff debiasing (NInfer style: pointwise yes/no -> shortlist -> rotated comparison)
    if debias == "runoff" and q_work.kind == "choice" and k >= 3:
        st = _run_runoff(svc, state, conversation, top_instructions, q_work, images, image_access, cancel, layout, temperature,
                         session=session, stamps=stamps)
        st = _unpermute_stats(st, base_perm)
        return _maybe_escalate(svc, st, state, conversation, top_instructions, q_work, base_perm, codebook,
                               images, image_access, cancel, layout, reasoning_effort, reasoning_margin,
                               cot_budget, adaptive_cot, tau, temperature, session=session, stamps=stamps)

    # L0 cyclic-rotation debiasing (AnyJev)
    if debias == "l0" and k >= 2:
        n_shifts = min(k, max_permutations) if max_permutations else k
        shift_seq = (l0_spread_order(k) if adaptive_shifts else list(range(k)))[:n_shifts]
        # Optional content-free prior in positional space (averaged over neutral probes)
        prior_pos: list[float] | None = None
        if prior == "content_free":
            probe_acc = [0.0] * k
            for probe in CONTENT_FREE_PROBES:
                pst = run_perm(list(range(k)), state_override=probe, conv_override=None, imgs_override=None, is_probe=True)
                for i in range(k):
                    probe_acc[i] += pst.raw_logprobs[i] if math.isfinite(pst.raw_logprobs[i]) else -30.0
            prior_pos = [v / len(CONTENT_FREE_PROBES) for v in probe_acc]

        acc_lps = [0.0] * k
        acc_probs = [0.0] * k
        total_in, total_cached = 0, 0
        mass_sum = 0.0
        argmax_ok = True
        used = 0
        wave = max(1, int(adaptive_wave))
        for s in shift_seq:
            order = l0_cyclic_shift(k, s) if q_work.kind != "noul" else ([0, 1] if s % 2 == 0 else [1, 0])
            pst = run_perm(order)
            total_in += pst.input_tokens
            total_cached += pst.cached_tokens
            mass_sum += pst.label_mass
            argmax_ok = argmax_ok and pst.argmax_is_label
            used += 1
            for opt_idx in range(k):
                lp = pst.raw_logprobs[opt_idx]
                if prior_pos is not None:
                    pos = order.index(opt_idx) if q_work.kind != "noul" else opt_idx
                    lp = lp - prior_strength * prior_pos[pos]
                acc_lps[opt_idx] += lp if math.isfinite(lp) else -30.0
                acc_probs[opt_idx] += pst.probs[opt_idx]
            if adaptive_shifts and used >= wave and used % wave == 0 and used < len(shift_seq):
                mean_lps = [v / used for v in acc_lps]
                top2 = sorted(mean_lps, reverse=True)
                if len(top2) >= 2 and (top2[0] - top2[1]) >= adaptive_margin:
                    break
        if combine == "mean":
            probs = [p / used for p in acc_probs]
            s = sum(probs) or 1.0
            probs = [p / s for p in probs]
            mean_lps = [math.log(max(p, 1e-30)) for p in probs]
        else:
            mean_lps = [v / used for v in acc_lps]
            probs = _softmax_from_logprobs(mean_lps, temperature)
        mean_mass = min(1.0, max(0.0, mass_sum / used))
        sp = sorted(probs, reverse=True)
        sl = sorted(mean_lps, reverse=True)
        st = ReadoutStats(
            probs=probs,
            raw_logprobs=mean_lps,
            label_mass=mean_mass,
            confidence=max(probs) * mean_mass,
            margin=sp[0] - (sp[1] if len(sp) > 1 else 0.0),
            log_margin=(sl[0] - sl[1]) if len(sl) > 1 else 0.0,
            argmax_is_label=argmax_ok,
            input_tokens=total_in,
            cached_tokens=total_cached,
            shifts_used=used,
        )
    else:
        st = run_perm(list(range(k)))
        # Optional recheck_margin: run reversed order if close and average in log-space
        if recheck_margin is not None and st.margin < recheck_margin and k >= 2:
            rev = list(reversed(range(k)))
            st2 = run_perm(rev)
            comb_lps = [0.5 * (a + b) for a, b in zip(st.raw_logprobs, st2.raw_logprobs)]
            st = _stats_from_raw(comb_lps, st.argmax_is_label and st2.argmax_is_label, temperature,
                                 st.input_tokens + st2.input_tokens, st.cached_tokens + st2.cached_tokens)
            st.shifts_used = 2

    st = _unpermute_stats(st, base_perm)
    return _maybe_escalate(svc, st, state, conversation, top_instructions, q_work, base_perm, codebook,
                           images, image_access, cancel, layout, reasoning_effort, reasoning_margin,
                           cot_budget, adaptive_cot, tau, temperature, session=session, stamps=stamps)


def _unpermute_stats(st: ReadoutStats, base_perm: list[int]) -> ReadoutStats:
    k = len(base_perm)
    if base_perm == list(range(k)):
        return st
    probs = [0.0] * k
    lps = [-math.inf] * k
    for pos, orig in enumerate(base_perm):
        probs[orig] = st.probs[pos]
        lps[orig] = st.raw_logprobs[pos]
    st.probs = probs
    st.raw_logprobs = lps
    return st


def _maybe_escalate(svc, st: ReadoutStats, state, conversation, top_instructions, q_work: QuestionSpec,
                    base_perm: list[int], codebook: dict, images, image_access, cancel, layout: str,
                    reasoning_effort: str | None, reasoning_margin: float | None, cot_budget: int,
                    adaptive_cot: bool, tau: float, temperature: float,
                    session: str | None = None, stamps: dict | None = None) -> ReadoutStats:
    budget_obj: DecisionBudget = svc.decision_budget
    trigger_margin = reasoning_margin is not None and st.margin < float(reasoning_margin)
    trigger_tau = adaptive_cot and st.log_margin < float(tau)
    if not (trigger_margin or trigger_tau):
        budget_obj.record_fast()
        return st
    if not budget_obj.try_reserve_cot(force=False):
        return st
    q_pre, q_suf = _question_body(q_work, codebook["codes"])
    msgs, _ = build_messages_for_decision(state, conversation, top_instructions, q_pre, q_suf, images,
                                          layout=layout, system_prompt=COT_SYSTEM_PROMPT)
    first_snap = {
        "probs": list(st.probs),
        "margin": st.margin,
        "log_margin": st.log_margin,
        "label_mass": st.label_mass,
        "argmax_is_label": st.argmax_is_label,
    }
    cot_st = _cot_then_readout(svc, msgs, codebook, reasoning_effort, cot_budget, image_access, cancel, temperature,
                               session=session, stamps=stamps)
    cot_st = _unpermute_stats(cot_st, base_perm)
    cot_st.input_tokens += st.input_tokens
    cot_st.cached_tokens += st.cached_tokens
    cot_st.first_pass = first_snap
    return cot_st


def _run_runoff(svc, state, conversation, top_instructions, q_work: QuestionSpec, images, image_access,
                cancel, layout: str, temperature: float,
                session: str | None = None, stamps: dict | None = None) -> ReadoutStats:
    """Pointwise Yes/No scoring per option, shortlist covering 99% odds (>=3), then balanced comparison."""
    k = len(q_work.labels)
    noul_cb = build_codebook(svc.tok, 2, "noul")
    odds = []
    in_tok, cached_tok = 0, 0
    for i in range(k):
        desc = q_work.descriptions[i]
        cand_text = f"{q_work.labels[i]}: {desc}" if (desc and desc != q_work.labels[i]) else q_work.labels[i]
        sub_q = QuestionSpec(qid=q_work.qid, kind="noul",
                             instructions=f"{q_work.instructions}\nDoes option '{cand_text}' apply?",
                             labels=["false", "true"], descriptions=["", ""])
        q_pre, q_suf = _question_body(sub_q, noul_cb["codes"])
        msgs, has_split = build_messages_for_decision(state, conversation, top_instructions, q_pre, q_suf, images, layout=layout)
        pids, ckpt_at, emb = _encode_with_ckpt(svc, msgs, has_split, "skip", None, image_access)
        try:
            pst = _eval_codebook_once(svc, pids, noul_cb, ckpt_at, emb, cancel, temperature=1.0, disposable=True,
                                      session=session, stamps=stamps)
        finally:
            _unlink_emb(emb)
        in_tok += pst.input_tokens
        cached_tok += pst.cached_tokens
        odds.append((pst.probs[1], i))
    odds.sort(reverse=True)
    tot_odds = sum(p for p, _ in odds) or 1.0
    shortlist: list[int] = []
    cum = 0.0
    for p, idx in odds:
        shortlist.append(idx)
        cum += p / tot_odds
        if len(shortlist) >= 3 and cum >= 0.99:
            break
    sub_q = QuestionSpec(
        qid=q_work.qid,
        kind="choice",
        instructions=q_work.instructions,
        labels=[q_work.labels[i] for i in shortlist],
        descriptions=[q_work.descriptions[i] for i in shortlist],
    )
    sub_cb = build_codebook(svc.tok, len(shortlist), "choice")
    acc = [0.0] * len(shortlist)
    mass_sum = 0.0
    argmax_ok = True
    for s in range(len(shortlist)):
        order = l0_cyclic_shift(len(shortlist), s)
        q_pre, q_suf = _question_body(sub_q, sub_cb["codes"], order=order)
        msgs, has_split = build_messages_for_decision(state, conversation, top_instructions, q_pre, q_suf, images, layout=layout)
        pids, ckpt_at, emb = _encode_with_ckpt(svc, msgs, has_split, "skip", None, image_access)
        try:
            rst = _eval_codebook_once(svc, pids, sub_cb, ckpt_at, emb, cancel, temperature=1.0, disposable=True,
                                      session=session, stamps=stamps)
        finally:
            _unlink_emb(emb)
        in_tok += rst.input_tokens
        cached_tok += rst.cached_tokens
        mass_sum += rst.label_mass
        argmax_ok = argmax_ok and rst.argmax_is_label
        for pos, si in enumerate(order):
            acc[si] += rst.raw_logprobs[pos] if math.isfinite(rst.raw_logprobs[pos]) else -30.0
    full_lps = [-math.inf] * k
    for si, orig_idx in enumerate(shortlist):
        full_lps[orig_idx] = acc[si] / len(shortlist)
    st = _stats_from_raw(full_lps, argmax_ok, temperature, in_tok, cached_tok)
    st.label_mass = min(1.0, max(0.0, mass_sum / len(shortlist)))
    st.confidence = max(st.probs) * st.label_mass
    st.shifts_used = len(shortlist)
    return st


def apply_batch_prior(stats_list: list[ReadoutStats], min_prior_n: int = 8, prior_strength: float = 0.75,
                      temperature: float = 1.0) -> None:
    """In-place AnyJev batch prior debiasing across homogeneous batch items (n >= min_prior_n)."""
    if len(stats_list) < min_prior_n:
        return
    k = len(stats_list[0].raw_logprobs)
    if any(len(s.raw_logprobs) != k for s in stats_list):
        return
    mean_lp = [
        sum(s.raw_logprobs[i] if math.isfinite(s.raw_logprobs[i]) else -30.0 for s in stats_list) / len(stats_list)
        for i in range(k)
    ]
    for s in stats_list:
        adj = [
            (s.raw_logprobs[i] - prior_strength * mean_lp[i]) if math.isfinite(s.raw_logprobs[i]) else -math.inf
            for i in range(k)
        ]
        s.raw_logprobs = adj
        s.probs = _softmax_from_logprobs(adj, temperature)
        sp = sorted(s.probs, reverse=True)
        sl = sorted(adj, reverse=True)
        s.margin = sp[0] - (sp[1] if len(sp) > 1 else 0.0)
        s.log_margin = (sl[0] - sl[1]) if (len(sl) > 1 and math.isfinite(sl[0]) and math.isfinite(sl[1])) else 0.0
        s.confidence = max(s.probs) * s.label_mass
