"""The decision routes: /v1/systemone (+ /v1/v1/systemone), /v1/decisions, /v1/decide, and GET /v1/stats."""
from __future__ import annotations

import gzip
import json
import zlib

from serve.api.decisions_schemas import run_decide, run_decisions, run_systemone
from serve.handler_body import BadBody

DECISION_POST_PATHS = frozenset({"/v1/systemone", "/v1/decisions", "/v1/decide"})
MAX_DECOMPRESSED_BYTES = 64 << 20   # 64 MiB cap against decompression bombs


def _decompress_zstd(raw: bytes, limit: int) -> bytes:
    try:
        from compression import zstd as _zstd  # Python 3.14+ stdlib
        dec = _zstd.ZstdDecompressor()
        out = dec.decompress(raw, max_length=limit + 1)
        if len(out) > limit:
            raise BadBody(413, "decompressed request body exceeds 64 MiB limit")
        return out
    except ImportError:
        pass
    try:
        import zstandard as _zstd_pkg  # optional third-party fallback
        dctx = _zstd_pkg.ZstdDecompressor()
        with dctx.stream_reader(raw) as reader:
            out = reader.read(limit + 1)
        if len(out) > limit:
            raise BadBody(413, "decompressed request body exceeds 64 MiB limit")
        return out
    except ImportError:
        raise BadBody(415, "Content-Encoding: zstd is not supported by this Python runtime") from None


def decode_decision_body(raw: bytes, encoding: str | None, limit: int = MAX_DECOMPRESSED_BYTES) -> bytes:
    """Decode optional Content-Encoding (`gzip`, `deflate`, `zstd`) with strict decompressed size limit."""
    if not encoding:
        return raw
    enc = encoding.strip().lower()
    if not enc or enc == "identity":
        return raw
    try:
        if enc == "gzip":
            dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
            out = dec.decompress(raw, limit + 1) + dec.flush()
            if len(out) > limit or dec.unconsumed_tail:
                raise BadBody(413, "decompressed request body exceeds 64 MiB limit")
            return out
        if enc == "deflate":
            dec = zlib.decompressobj(zlib.MAX_WBITS)
            try:
                out = dec.decompress(raw, limit + 1) + dec.flush()
            except zlib.error:
                dec = zlib.decompressobj(-zlib.MAX_WBITS)
                out = dec.decompress(raw, limit + 1) + dec.flush()
            if len(out) > limit or dec.unconsumed_tail:
                raise BadBody(413, "decompressed request body exceeds 64 MiB limit")
            return out
        if enc == "zstd":
            return _decompress_zstd(raw, limit)
    except BadBody:
        raise
    except (OSError, zlib.error, gzip.BadGzipFile, ValueError) as e:
        raise BadBody(400, f"malformed {enc} request body: {e}") from None
    raise BadBody(415, f"unsupported Content-Encoding {enc!r}: use identity, gzip, deflate, or zstd")


def parse_decision_json(raw: bytes, encoding: str | None) -> dict:
    body = decode_decision_body(raw, encoding)
    try:
        req = json.loads(body or b"{}")
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"malformed JSON body: {e}") from None
    if not isinstance(req, dict):
        raise ValueError("send a JSON object")
    return req


class DecisionRoutes:
    """Handler mixin behind POST /v1/systemone, POST /v1/decisions, POST /v1/decide, and GET /v1/stats."""

    def _run_decision_route(self, runner, req: dict) -> None:
        self._take_turn(False)
        self.svc.load()
        cancel = self._client_cancel()
        result = runner(self.svc, req, self._image_access(), cancel, session=self._session_id(req))
        self._json(200, result)

    def _systemone(self, req: dict) -> None:
        self._run_decision_route(run_systemone, req)

    def _decisions(self, req: dict) -> None:
        self._run_decision_route(run_decisions, req)

    def _decide(self, req: dict) -> None:
        self._run_decision_route(run_decide, req)

    def _decision_stats(self, router) -> None:
        svc = router.shown()
        self._json(200, svc.decision_budget.stats())
