"""Tests for universal decision endpoints (/v1/systemone, /v1/decisions, /v1/decide, /v1/stats).

Exercises protocol keys/R-line parsing, BPE-safe codebooks (A..Z, digits, A0..Z9 fallback),
shared-state ckpt_at prefix reuse, AnyJev L0 cyclic-rotation & prior debiasing, NInfer runoff,
always-think empty_think_prefill vs low CoT, sliding-window CoT cap, gzip/deflate HTTP transport,
conversation message lists, and continued_reply non-regression.
"""
from __future__ import annotations

import gzip
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock
import urllib.error
import urllib.request
import zlib
from http.server import ThreadingHTTPServer

from serve.api import decisions_core, decisions_schemas, logprobs
from serve.api.decisions_core import DecisionBudget, build_codebook, l0_spread_order
from serve.api.openapi import spec as openapi_spec
from serve.engine.mock import MockEngine
from serve.engine.process import ProcessEngine
from serve.frontend import ChatTemplate
from serve.handler import make_handler
from serve.models import dialect_for
from serve.service import Service
from serve.service_prompt import continued_reply
from serve.util.lazy import Lazy


class WordTok:
    """Minimal deterministic tokenizer for decision tests (supports special tokens and optional digit grouping)."""

    def __init__(self, group_digits: bool = False):
        self.group_digits = group_digits
        self._s2i: dict[str, int] = {}
        self._i2s: dict[int, str] = {}
        base = [
            "<s>", "</s>", "<|im_start|>", "<|im_end|>", "[INST]", "[/INST]",
            "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]",
            "[THINK]", "[/THINK]", "<think>", "</think>", "[IMG]", "<|image_pad|>",
            "Yes", "yes", "No", "no", "\n", " ", "Answer:",
        ]
        for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            base.append(ch)
        for ch in "0123456789":
            base.append(ch)
        if group_digits:
            for d1 in "0123456789":
                for d2 in "0123456789":
                    base.append(d1 + d2)
        for tok in base:
            self._intern(tok)

    def _intern(self, s: str) -> int:
        if s not in self._s2i:
            tid = len(self._s2i)
            self._s2i[s] = tid
            self._i2s[tid] = s
        return self._s2i[s]

    def encode(self, text: str, parse_special: bool = True, plain=None, cuts=None) -> list[int]:
        if not text:
            return []
        specials = ["[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]",
                    "[INST]", "[/INST]", "[THINK]", "[/THINK]", "<|im_start|>", "<|im_end|>",
                    "<think>", "</think>", "<s>", "</s>", "[IMG]", "<|image_pad|>"]
        out: list[int] = []
        i = 0
        n = len(text)
        while i < n:
            if parse_special:
                matched = None
                for sp in specials:
                    if text.startswith(sp, i):
                        matched = sp
                        break
                if matched is not None:
                    out.append(self._intern(matched))
                    i += len(matched)
                    continue
            if self.group_digits and i + 1 < n and text[i].isdigit() and text[i + 1].isdigit():
                out.append(self._intern(text[i:i + 2]))
                i += 2
                continue
            if text.startswith("Yes", i) and (i + 3 == n or not text[i + 3].isalpha()):
                out.append(self._intern("Yes"))
                i += 3
                continue
            if text.startswith("yes", i) and (i + 3 == n or not text[i + 3].isalpha()):
                out.append(self._intern("yes"))
                i += 3
                continue
            if text.startswith("No", i) and (i + 2 == n or not text[i + 2].isalpha()):
                out.append(self._intern("No"))
                i += 2
                continue
            if text.startswith("no", i) and (i + 2 == n or not text[i + 2].isalpha()):
                out.append(self._intern("no"))
                i += 2
                continue
            # Single letters/digits stay individual tokens; words tokenized by runs
            ch = text[i]
            if ch in self._s2i and (len(ch) == 1) and (ch.isupper() or ch.isdigit() or ch in " \n"):
                if ch.isupper() and i + 1 < n and text[i + 1].islower():
                    j = i + 1
                    while j < n and text[j].isalnum():
                        j += 1
                    out.append(self._intern(text[i:j]))
                    i = j
                    continue
                out.append(self._intern(ch))
                i += 1
                continue
            j = i + 1
            while j < n and text[j].isalnum():
                j += 1
            out.append(self._intern(text[i:j]))
            i = j
        return out

    def decode(self, ids: list[int]) -> str:
        return "".join(self._i2s.get(int(t), "") for t in ids)

    def token_bytes(self, tid: int) -> bytes:
        return self._i2s.get(int(tid), "").encode("utf-8")


PLAIN_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "<|im_start|>assistant\n{% if enable_thinking is defined and enable_thinking == false %}<think>\n</think>\n{% endif %}"
)


def _make_service(tok=None, arch=None, readout_fn=None, script="[THINK]checking[/THINK]A",
                  max_cot_share=-1.0, cot_window=1000, cot_budget=32) -> Service:
    tok = tok or WordTok()
    dialect = dialect_for(arch, PLAIN_TEMPLATE)
    eng = MockEngine(tok, script, readout_fn=readout_fn)
    tmpl = Lazy(lambda: dialect.template(PLAIN_TEMPLATE)) if dialect.uses_template_source else Lazy(lambda: dialect.template(""))
    svc = Service(eng, tok, tmpl, model_name="test-model", dialect=dialect)
    svc.decision_budget = DecisionBudget(max_cot_share=max_cot_share, cot_window=cot_window, default_budget=cot_budget)
    return svc


def _http_server(svc: Service):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(svc))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}"


def _req_json(url: str, payload: dict | None = None, method: str = "POST", headers: dict | None = None, raw_body: bytes | None = None):
    hdrs = dict(headers or {})
    if raw_body is not None:
        data = raw_body
        hdrs.setdefault("Content-Type", "application/json")
    elif payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    else:
        data = None
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


class TestProtocolAndCodebook(unittest.TestCase):
    def test_sampling_keys_and_r_line(self):
        base = {"temperature": 0.0}
        self.assertNotIn("readout=", ProcessEngine.sampling_keys(base))
        keys = ProcessEngine.sampling_keys({
            logprobs.READOUT_KEY: [32, 33],
            logprobs.CKPT_AT_KEY: 120,
            logprobs.DISPOSABLE_KEY: True,
        })
        self.assertEqual(keys, " readout=32,33 ckpt_at=120 disposable=1")
        parsed = logprobs.parse_readout_line("32 -0.100000 4.500000 32:-0.100000 33:-2.500000 34:-inf".split())
        self.assertEqual(parsed["argmax_id"], 32)
        self.assertAlmostEqual(parsed["argmax_lp"], -0.1)
        self.assertAlmostEqual(parsed["lse"], 4.5)
        self.assertAlmostEqual(parsed["logprobs"][33], -2.5)
        self.assertTrue(math.isinf(parsed["logprobs"][34]) and parsed["logprobs"][34] < 0)
        self.assertIsNone(logprobs.parse_readout_line(["32", "bad"]))

    def test_codebooks_and_a0_z9_fallback(self):
        tok_plain = WordTok(group_digits=False)
        cb26 = build_codebook(tok_plain, 4, "choice")
        self.assertEqual(cb26["mode"], "single")
        self.assertEqual(cb26["codes"], ["A", "B", "C", "D"])

        cb50_digits = build_codebook(tok_plain, 50, "choice")
        self.assertEqual(cb50_digits["mode"], "trie")
        self.assertEqual(cb50_digits["codes"][0], "00")
        self.assertEqual(cb50_digits["codes"][49], "49")

        # Digit-grouping tokenizer falls back automatically to 2-level A0..Z9
        tok_grouped = WordTok(group_digits=True)
        cb50_a0 = build_codebook(tok_grouped, 50, "choice")
        self.assertEqual(cb50_a0["mode"], "trie")
        self.assertEqual(cb50_a0["codes"][0], "A0")
        self.assertEqual(cb50_a0["codes"][49], "E9")

        # noul sums Yes+yes vs No+no
        cb_noul = build_codebook(tok_plain, 2, "noul")
        self.assertEqual(cb_noul["mode"], "noul_words")
        self.assertEqual(len(cb_noul["true_ids"]), 2)
        self.assertEqual(len(cb_noul["false_ids"]), 2)

        # 10-level score with first_level=1 ("10" is 2 tokens) cleanly falls back to A..J
        cb_score10 = build_codebook(tok_plain, 10, "score", first_level=1)
        self.assertEqual(cb_score10["mode"], "single")
        self.assertEqual(len(cb_score10["codes"]), 10)

    def test_l0_spread_order(self):
        self.assertEqual(l0_spread_order(4), [0, 2, 1, 3])
        self.assertEqual(set(l0_spread_order(7)), set(range(7)))


class TestDecisionCoreFeatures(unittest.TestCase):
    def test_always_think_skip_vs_low_and_continued_reply_intact(self):
        tok = WordTok()
        think_id = tok.encode("[THINK]", parse_special=True)[0]
        close_id = tok.encode("[/THINK]", parse_special=True)[0]
        a_id = tok.encode("A", parse_special=False)[0]
        b_id = tok.encode("B", parse_special=False)[0]

        seen_prompts: list[list[int]] = []

        def readout_fn(ids, cand_ids, _emb):
            seen_prompts.append(ids)
            return {a_id: 4.0, b_id: 0.0}

        svc = _make_service(tok=tok, arch="mistral5", readout_fn=readout_fn, script="[THINK]brief[/THINK]A")
        srv, base = _http_server(svc)
        try:
            # 1) Default thinking_mode="skip": appends [THINK][/THINK], 0 output tokens
            code, body = _req_json(f"{base}/v1/systemone", {
                "state": "User asks for refund.",
                "questions": {"dept": {"type": "choice", "instructions": "Pick team.", "criteria": {"billing": "money", "tech": "bugs"}}},
            })
            self.assertEqual(code, 200)
            self.assertEqual(body["answers"]["dept"]["choice"], "billing")
            self.assertEqual(body["usage"]["output_tokens"], 0)
            self.assertEqual(seen_prompts[-1][-2:], [think_id, close_id])

            # 2) Opt-in thinking_mode="low": runs CoT then post-think readout
            code2, body2 = _req_json(f"{base}/v1/systemone", {
                "state": "User asks for refund.",
                "thinking_mode": "low",
                "reasoning_budget": 16,
                "questions": {"dept": {"type": "choice", "instructions": "Pick team.", "criteria": {"billing": "money", "tech": "bugs"}}},
            })
            self.assertEqual(code2, 200)
            self.assertEqual(body2["answers"]["dept"]["route"], "cot")
            self.assertGreater(body2["answers"]["dept"]["reasoning_tokens"], 0)
            self.assertGreater(body2["usage"]["output_tokens"], 0)

            # 3) continued_reply remains completely unchanged for normal chat
            msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello "}]
            out_msgs, lead = continued_reply(msgs, thinking=False)
            self.assertEqual(len(out_msgs), 1)
            self.assertEqual(lead, "hello ")
        finally:
            srv.shutdown()

    def test_shared_state_ckpt_at_reuse(self):
        tok = WordTok()
        a_id, b_id = tok.encode("A", False)[0], tok.encode("B", False)[0]
        yes_id, no_id = tok.encode("Yes", False)[0], tok.encode("No", False)[0]

        def readout_fn(_ids, cand_ids, _emb):
            return {tid: (3.0 if tid in (a_id, yes_id) else 0.0) for tid in cand_ids}

        svc = _make_service(tok=tok, readout_fn=readout_fn)
        srv, base = _http_server(svc)
        try:
            long_state = " ".join(f"fact{i}" for i in range(40))
            code, body = _req_json(f"{base}/v1/systemone", {
                "state": long_state,
                "questions": {
                    "q1": {"type": "choice", "instructions": "Pick one.", "criteria": ["alpha", "beta"]},
                    "q2": {"type": "noul", "instructions": "Is it urgent?"},
                    "q3": {"type": "score", "instructions": "Rate severity.", "criteria": ["low", "med", "high"]},
                },
            })
            self.assertEqual(code, 200)
            self.assertEqual(len(svc.engine.requests), 3)
            # Every question sent ckpt_at + disposable=1, and Q2/Q3 hit the cached state checkpoint!
            ckpts = [req_s.get(logprobs.CKPT_AT_KEY) for _, req_s in svc.engine.requests]
            self.assertTrue(all(isinstance(c, int) and c >= 16 for c in ckpts))
            self.assertEqual(len(set(ckpts)), 1)
            self.assertGreater(body["usage"]["cached_tokens"], 0)
            self.assertEqual(body["usage"]["output_tokens"], 0)
        finally:
            srv.shutdown()

    def test_l0_cancels_position_bias_and_is_order_invariant(self):
        tok = WordTok()
        # Synthetic model with HUGE +3.0 positional bias on slot A, +0.0 on B, -1.0 on C,
        # and semantic signal +2.0 for option "winner" wherever it appears!
        code_ids = {ch: tok.encode(ch, False)[0] for ch in ("A", "B", "C")}
        pos_bias = {"A": 3.0, "B": 0.0, "C": -1.0}

        def readout_fn(ids, cand_ids, _emb):
            txt = tok.decode(ids)
            logits = {}
            for ch in ("A", "B", "C"):
                # Find which option is assigned to letter ch in this prompt
                sem = 2.0 if f"{ch}. winner" in txt else 0.0
                logits[code_ids[ch]] = pos_bias[ch] + sem
            return logits

        svc = _make_service(tok=tok, readout_fn=readout_fn)
        srv, base = _http_server(svc)
        try:
            # Raw single pass gets fooled by pos_bias when "winner" is at C (A=3.0 vs C=1.0 -> picks A!)
            code_raw, raw = _req_json(f"{base}/v1/decide", {
                "state": "Context", "question": "Which?", "options": ["decoy1", "decoy2", "winner"], "level": "raw",
            })
            self.assertEqual(code_raw, 200)
            self.assertEqual(raw["answer"], "decoy1")

            # L0 with canonical_order cancels additive position bias analytically and is invariant to option order!
            c1, r1 = _req_json(f"{base}/v1/decide", {
                "state": "Context", "question": "Which?", "options": ["decoy1", "decoy2", "winner"],
                "level": "L0", "canonical_order": True,
            })
            c2, r2 = _req_json(f"{base}/v1/decide", {
                "state": "Context", "question": "Which?", "options": ["winner", "decoy2", "decoy1"],
                "level": "L0", "canonical_order": True,
            })
            self.assertEqual(c1, 200)
            self.assertEqual(c2, 200)
            self.assertEqual(r1["answer"], "winner")
            self.assertEqual(r2["answer"], "winner")
            self.assertAlmostEqual(r1["probs"]["winner"], r2["probs"]["winner"], places=5)
        finally:
            srv.shutdown()

    def test_adaptive_shifts_early_stop_and_wide_a0_z9_trie(self):
        tok = WordTok(group_digits=True)

        def readout_fn(ids, cand_ids, _emb):
            txt = tok.decode(ids)
            # Strong signal on whichever letter/digit corresponds to opt35 (code D5 -> 'D' then '5')
            d_id = tok.encode("D", False)[0]
            five_id = tok.encode("5", False)[0]
            logits = {tid: -10.0 for tid in cand_ids}
            if d_id in logits:
                logits[d_id] = 6.0
            if five_id in logits and txt.endswith("D"):
                logits[five_id] = 6.0
            # For 6-way L0 adaptive shifts test, make option "target" overwhelmingly confident (log_margin=12)
            for ch in "ABCDEF":
                cid = tok.encode(ch, False)[0]
                if cid in logits and f"{ch}. target" in txt:
                    logits[cid] = 12.0
            return logits

        svc = _make_service(tok=tok, readout_fn=readout_fn)
        srv, base = _http_server(svc)
        try:
            # 1) 40-option choice on digit-grouping tokenizer uses A0..Z9 trie cleanly
            opts40 = [f"opt{i}" for i in range(40)]
            c40, r40 = _req_json(f"{base}/v1/systemone", {
                "state": "Pick option 35.",
                "questions": {"big": {"type": "choice", "instructions": "Pick.", "options": opts40}},
            })
            self.assertEqual(c40, 200)
            self.assertEqual(r40["answers"]["big"]["choice"], "opt35")

            # 2) Adaptive shifts stops early at wave 2 (2 requests instead of 6)
            before = len(svc.engine.requests)
            c_ad, r_ad = _req_json(f"{base}/v1/decide", {
                "state": "Clear case", "question": "Pick",
                "options": ["x0", "x1", "x2", "target", "x4", "x5"],
                "level": "L0", "adaptive_shifts": True, "adaptive_wave": 2, "adaptive_margin": 8.5,
            })
            self.assertEqual(c_ad, 200)
            self.assertEqual(r_ad["answer"], "target")
            self.assertEqual(len(svc.engine.requests) - before, 2)
        finally:
            srv.shutdown()

    def test_sliding_window_cot_cap_and_stats(self):
        tok = WordTok()
        a_id, b_id = tok.encode("A", False)[0], tok.encode("B", False)[0]

        def readout_fn(ids, cand_ids, _emb):
            txt = tok.decode(ids)
            # Fast pass has tiny margin (0.1 -> triggers CoT); post-CoT ("reason</think>") is decisive!
            if "reason</think>" in txt:
                return {a_id: 5.0, b_id: 0.0}
            return {a_id: 0.1, b_id: 0.0}

        # Cap CoT at 20% over window of 5 => only 1 of 5 low-margin items may escalate!
        svc = _make_service(tok=tok, readout_fn=readout_fn, script="<think>reason</think>A",
                            max_cot_share=0.2, cot_window=5, cot_budget=16)
        srv, base = _http_server(svc)
        try:
            routes = []
            for i in range(5):
                c, r = _req_json(f"{base}/v1/decide", {
                    "state": f"Item {i}", "question": "Pick", "options": ["left", "right"],
                    "adaptive": True, "tau": 0.5,
                })
                self.assertEqual(c, 200)
                routes.append(r["route"])
            self.assertEqual(routes.count("cot"), 1)
            self.assertEqual(routes.count("one_forward"), 4)

            sc, stats = _req_json(f"{base}/v1/stats", method="GET")
            self.assertEqual(sc, 200)
            self.assertEqual(stats["decisions"], 5)
            self.assertEqual(stats["escalated"], 1)
            self.assertAlmostEqual(stats["cot_share"], 0.2, places=4)
            self.assertAlmostEqual(stats["window_cot_share"], 0.2, places=4)
        finally:
            srv.shutdown()

    def test_http_routes_compression_batch_runoff_box_and_openapi(self):
        tok = WordTok()
        svc = _make_service(tok=tok)
        srv, base = _http_server(svc)
        try:
            # 1) gzip & deflate on /v1/v1/systemone + unsupported encoding -> 415
            payload = json.dumps({
                "state": "Hello world",
                "questions": {
                    "yn": {"type": "yes_no", "instructions": "Greeting?"},
                    "bb": {"type": "box", "instructions": "Locate logo", "step": 0.25},
                },
            }).encode("utf-8")
            cg, bg = _req_json(f"{base}/v1/v1/systemone", raw_body=gzip.compress(payload),
                               headers={"Content-Encoding": "gzip"})
            self.assertEqual(cg, 200)
            self.assertIn("yn", bg["answers"])
            self.assertEqual(len(bg["answers"]["bb"]["box"]), 4)

            cd, _ = _req_json(f"{base}/v1/systemone", raw_body=zlib.compress(payload),
                              headers={"Content-Encoding": "deflate"})
            self.assertEqual(cd, 200)

            cu, _ = _req_json(f"{base}/v1/systemone", raw_body=payload, headers={"Content-Encoding": "br"})
            self.assertEqual(cu, 415)

            # 2) POST /v1/decisions (inline predicate + keyed questions)
            cdec, bdec = _req_json(f"{base}/v1/decisions", {"input": "Invoice paid.", "predicate": "Is it settled?"})
            self.assertEqual(cdec, 200)
            self.assertEqual(bdec["object"], "decision")
            self.assertIn("noul", bdec)

            # 3) POST /v1/decide batch + prior="batch" + runoff on /v1/systemone
            cbatch, bbatch = _req_json(f"{base}/v1/decide", {
                "prior": "batch",
                "items": [{"state": f"s{i % 2}", "question": f"q{i}", "options": ["x", "y"]} for i in range(8)],
            })
            self.assertEqual(cbatch, 200)
            self.assertEqual(len(bbatch["decisions"]), 8)

            crun, brun = _req_json(f"{base}/v1/systemone", {
                "state": "Router test", "runoff": True,
                "questions": {"r": {"type": "choice", "instructions": "Pick", "options": ["a", "b", "c", "d"]}},
            })
            self.assertEqual(crun, 200)
            self.assertIn(brun["answers"]["r"]["choice"], ("a", "b", "c", "d"))

            # 4) Conversation message list allowed; opaque conversation ID refused with 400
            cconv, _ = _req_json(f"{base}/v1/systemone", {
                "conversation": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}],
                "questions": {"q": {"type": "noul", "instructions": "Polite?"}},
            })
            self.assertEqual(cconv, 200)
            cbad, _ = _req_json(f"{base}/v1/systemone", {
                "conversation": "conv_abc",
                "questions": {"q": {"type": "noul", "instructions": "Polite?"}},
            })
            self.assertEqual(cbad, 400)

            # 5) GET on POST-only route -> 405; OpenAPI documents all 4 decision endpoints
            c405, _ = _req_json(f"{base}/v1/systemone", method="GET")
            self.assertEqual(c405, 405)
            paths = openapi_spec()["paths"]
            for p in ("/v1/systemone", "/v1/decisions", "/v1/decide", "/v1/stats"):
                self.assertIn(p, paths)
        finally:
            srv.shutdown()

    def test_content_free_prior_concurrency_and_vision_normalization(self):
        # 1) Vision image normalization accepts data URIs, dicts, and OpenAI image_url objects
        parts = decisions_schemas._normalize_images(
            ["data:image/png;base64,AAAA", {"image_url": {"url": "data:image/jpeg;base64,BBBB"}}],
            [{"url": "https://example.test/x.png"}],
        )
        self.assertEqual(len(parts), 3)
        self.assertTrue(all(p["type"] == "image" and p["source"] for p in parts))

        # 2) Content-free prior cancels constant positional bias when probes share the bias
        tok = WordTok()
        a_id, b_id = tok.encode("A", False)[0], tok.encode("B", False)[0]

        def cf_readout(ids, cand_ids, _emb):
            txt = tok.decode(ids)
            is_probe = any(p in txt for p in ("State:\nN/A", "State:\n(empty)", "State:\n[MASK]"))
            if is_probe:
                return {a_id: 2.0, b_id: 0.0}
            # On real state: A has +2.0 bias, B has +1.0 semantic signal when B is "real"
            return {a_id: 2.0 + (1.0 if "A. real" in txt else 0.0),
                    b_id: 0.0 + (1.0 if "B. real" in txt else 0.0)}

        svc = _make_service(tok=tok, readout_fn=cf_readout)
        srv, base = _http_server(svc)
        try:
            c, r = _req_json(f"{base}/v1/decide", {
                "state": "Real document", "question": "Pick", "options": ["fake", "real"],
                "level": "L0", "prior": "content_free", "max_permutations": 1,
            })
            self.assertEqual(c, 200)
            self.assertEqual(r["answer"], "real")
        finally:
            srv.shutdown()

        # 3) Thread-safe sliding-window DecisionBudget cap under 8 concurrent threads
        bud = DecisionBudget(max_cot_share=0.25, cot_window=20)
        grants: list[bool] = []
        glock = threading.Lock()

        def worker():
            local = [bud.try_reserve_cot(force=False) for _ in range(10)]
            with glock:
                grants.extend(local)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(grants), 80)
        self.assertEqual(bud.stats()["decisions"], 80)
        # Every sliding window of 20 allows at most ceil(0.25 * 20) = 5 escalations -> total <= 20 across 80
        self.assertLessEqual(bud.stats()["escalated"], 20)
        self.assertGreaterEqual(bud.stats()["escalated"], 5)


FAKE_READOUT_ENGINE = """
import sys
batch = "--batch" in sys.argv
info = "INFO engine=fake max_context=4096 prompt_cache=1"
if batch:
    info += " batch=2 slot0_solo=1 solo_any_slot=1"
print(info, flush=True)
print("READY 4096", flush=True)
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    if line == "QUIT":
        break
    parts = line.split()
    cmd = parts[0]
    if cmd == "PHOLD":
        print("PROMPT 1 0", flush=True)
        continue
    if cmd == "PFREE":
        continue
    if cmd in ("GEN", "SGEN", "BGEN"):
        r_ids = []
        ckpt = -1
        for tok in parts:
            if tok.startswith("readout="):
                r_ids = [int(x) for x in tok.split("=", 1)[1].split(",") if x]
            elif tok.startswith("ckpt_at="):
                ckpt = int(tok.split("=", 1)[1])
        reused = ckpt if ckpt > 0 else 0
        if reused > 0:
            print(f"RESUME {reused}", flush=True)
        if r_ids:
            fields = " ".join(f"{tid}:{-0.1 - i:.6f}" for i, tid in enumerate(r_ids))
            print(f"R {r_ids[0]} -0.100000 1.234567 {fields}", flush=True)
        print(f"DONE 0 20 1.0 0.0 stop 0 0 {reused} 0 0 0 0 0.0 20 0 1 1.0", flush=True)
        if cmd == "BGEN":
            slot = int(parts[1])
            print(f"BADM {slot} 0", flush=True)
"""


class TestProcessEngineReadoutWire(unittest.TestCase):
    def _run_wire(self, batch: int):
        with tempfile.TemporaryDirectory() as td:
            script = os.path.join(td, "fake_readout_engine.py")
            with open(script, "w", encoding="utf-8") as f:
                f.write(FAKE_READOUT_ENGINE)
            extra = ["--batch", str(batch)] if batch else []
            real_popen = subprocess.Popen
            with mock.patch.object(
                subprocess, "Popen",
                lambda cmd, **kw: real_popen([sys.executable, "-u", script, *cmd[1:]], **kw),
            ):
                eng = ProcessEngine("basalt", extra)
            try:
                tok = WordTok()
                svc = Service(eng, tok, Lazy(lambda: ChatTemplate(PLAIN_TEMPLATE)), model_name="wire-model",
                              dialect=dialect_for(None, PLAIN_TEMPLATE))
                a_id, b_id = tok.encode("A", False)[0], tok.encode("B", False)[0]
                res = svc.readout([1] * 24, [a_id, b_id], ckpt_at=12, disposable=True)
                self.assertEqual(res["argmax_id"], a_id)
                self.assertAlmostEqual(res["logprobs"][a_id], -0.1, places=5)
                self.assertAlmostEqual(res["logprobs"][b_id], -1.1, places=5)
                self.assertEqual(res["reused"], 12)
            finally:
                eng.close()

    def test_process_engine_solo_readout_wire(self):
        self._run_wire(batch=0)

    def test_process_engine_batch_readout_wire(self):
        self._run_wire(batch=2)


if __name__ == "__main__":
    unittest.main()
