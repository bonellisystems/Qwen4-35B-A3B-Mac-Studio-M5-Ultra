#!/usr/bin/env python3
"""qwen4_m5_router.py — Mac Studio M5 Ultra Prefix-Aware Gateway + Opt-In Neural & Verification Looping.

Exposes a single OpenAI-compatible endpoint (default http://127.0.0.1:8895) over co-resident
Apple M5 Ultra (512 GiB) backends with zero switching downtime:

  - `qwen4-35b-a3b`           : Default d=1 (100% untouched base weights, maximum speed + lossless IQ).
  - `qwen4-35b-a3b-loop`      : Opt-in T=2 neural recurrent depth (56 effective layers via
                                `sliderforthewin/Looped-Qwen4-35B-A3B` mlx/default_t2 or sushi/default_t2).
                                Also triggered by `"loop_depth": 2` or header `X-Qwen4-Loop-Depth: 2`.
  - `qwen4-35b-a3b-loop-t3`   : Opt-in T=3 neural recurrent depth (72 effective layers via default_t3).
                                Also triggered by `"loop_depth": 3` or header `X-Qwen4-Loop-Depth: 3`.
  - `qwen4-35b-a3b-verify`    : Opt-in KV-cache-hot Pass 2 self-verification on top of d=1 or neural loop
                                (also triggered by `"loop_verify": true` or `X-Qwen4-Loop-Verify: 1`).
  - `qwen4-35b-a3b-auto`      : Task-adaptive router — routes hard algorithmic coding/proofs to T=3/T=2
                                when co-resident and fast STEM/IF/tool prompts to d=1.
  - `qwen4-35b-a3b-max`       : Opt-in parallel Best-of-N (default N=3) trajectory consensus + verification
                                (also triggered by `"best_of_n": 2..4` or `X-Qwen4-Best-Of-N: 3`).
  - `POST /v1/dream/reload`   : Atomic hot-reload of Nighttime Dreaming Tier 1/2 router hints (0 ms downtime).
  - Secret-redacted live trace logging for Nighttime Dreaming consolidation.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.client
import json
import os
import re
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

BASE_MODEL_NAME = os.environ.get("QWEN4_MODEL_ALIAS", "qwen4-35b-a3b")
LOOP_T2_ALIAS = f"{BASE_MODEL_NAME}-loop"
LOOP_T3_ALIAS = f"{BASE_MODEL_NAME}-loop-t3"
VERIFY_ALIAS = f"{BASE_MODEL_NAME}-verify"
AUTO_ALIAS = f"{BASE_MODEL_NAME}-auto"
MAX_ALIAS = f"{BASE_MODEL_NAME}-max"

HARD_ALGO_RE = re.compile(
    r"\b(dynamic programming|segment tree|fenwick|bitmask|shortest path|dijkstra|bellman|topological|"
    r"bipartite|max flow|min cut|suffix array|aho-corasick|tarjan|modulo 10\^9|1000000007|998244353|"
    r"time limit|stdin|stdout|competitive programming|olympiad|prove that|find the number of ways)\b",
    re.IGNORECASE,
)

BEST_OF_N_SYSTEM = (
    "You are a precision consensus verifier synthesizing multiple independent candidate solutions "
    "to the user's request. Compare all candidates carefully:\n"
    "1. For code: check edge cases (empty inputs, ties, integer overflow, exact types like bool vs int, "
    "nested quotes/escapes, exact function signatures and I/O format), identify the bug-free algorithm, "
    "and output ONLY the clean final code/answer.\n"
    "2. For math/logic/MCQ: verify every algebraic step and arithmetic calculation; choose or fix the "
    "mathematically rigorous answer.\n"
    "3. Output ONLY the final verified answer directly fulfilling the user's original prompt — "
    "do NOT mention candidates, voting, or verification commentary."
)

SECRET_PATTERNS = [
    (re.compile(r"sk-[A-Za-z0-9_\-]{16,}"), "[REDACTED_KEY]"),
    (re.compile(r"hf_[A-Za-z0-9]{16,}"), "[REDACTED_HF]"),
    (re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"), "[REDACTED_GH]"),
    (re.compile(r"/(?:Users|home)/[A-Za-z0-9._\-]+"), "~"),
]

LOOP_VERIFY_SYSTEM = (
    "You are running Pass 2 (Recurrent Self-Verification) of a two-pass inference loop. "
    "Carefully verify the Pass 1 draft against EVERY explicit and implicit requirement in the user's prompt:\n"
    "1. For code: mentally trace tricky edge cases (nested strings/quotes, escapes, empty inputs, "
    "boundary indices, KeyError/IndexError, exact function signatures and return types).\n"
    "2. For strict formatting / instruction following: count sentences, lines, bullets, columns, "
    "check acrostic initials letter-by-letter, verify exact numeric sort order (ascending vs descending), "
    "and ensure no extra markdown fences or chatter if raw output was requested.\n"
    "3. For math/logic/MCQ: re-verify arithmetic, recurrences, units, and exact requested answer format.\n"
    "4. Output ONLY the final verified answer that directly answers the original user prompt — "
    "do NOT mention Pass 1, Pass 2, verification, or commentary."
)


def redact(text: str) -> str:
    for pat, rep in SECRET_PATTERNS:
        text = pat.sub(rep, text)
    return text


def extract_prefix_key(payload: dict[str, Any]) -> str:
    msgs = payload.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return str(payload.get("prompt", ""))[:512]
    parts: list[str] = []
    for m in msgs[:2]:
        role = str(m.get("role", ""))
        content = m.get("content", "")
        if isinstance(content, list):
            txt = " ".join(str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text")
        else:
            txt = str(content)
        parts.append(f"{role}:{txt[:512]}")
    return "|".join(parts)


def has_multimodal_content(payload: dict[str, Any]) -> bool:
    for m in payload.get("messages") or []:
        c = m.get("content")
        if isinstance(c, list):
            for part in c:
                if isinstance(part, dict) and part.get("type") in ("image_url", "video_url", "input_audio"):
                    return True
    return False


def estimate_prompt_chars(payload: dict[str, Any]) -> int:
    total = 0
    for m in payload.get("messages") or []:
        c = m.get("content")
        if isinstance(c, str):
            total += len(c)
        elif isinstance(c, list):
            for p in c:
                if isinstance(p, dict) and isinstance(p.get("text"), str):
                    total += len(p["text"])
    return total


def extract_full_text(payload: dict[str, Any]) -> str:
    parts: list[str] = []
    for m in payload.get("messages") or []:
        c = m.get("content")
        if isinstance(c, str):
            parts.append(c)
        elif isinstance(c, list):
            for p in c:
                if isinstance(p, dict) and isinstance(p.get("text"), str):
                    parts.append(p["text"])
    return "\n".join(parts)


def resolve_routing(payload: dict[str, Any], headers: Any) -> tuple[int, bool, int]:
    """Return (neural_loop_depth in {1,2,3}, enable_pass2_verify, best_of_n in {1..4})."""
    model = str(payload.get("model", ""))
    hdr_depth = headers.get("X-Qwen4-Loop-Depth") or headers.get("x-qwen4-loop-depth") if headers else None
    hdr_verify = headers.get("X-Qwen4-Loop-Verify") or headers.get("x-qwen4-loop-verify") if headers else None
    hdr_bon = headers.get("X-Qwen4-Best-Of-N") or headers.get("x-qwen4-best-of-n") if headers else None

    depth = 1
    raw_d = payload.get("loop_depth", hdr_depth)
    if raw_d is not None:
        try:
            depth = max(1, min(int(raw_d), 3))
        except (TypeError, ValueError):
            depth = 1
    elif model == LOOP_T3_ALIAS or model.endswith("-loop-t3"):
        depth = 3
    elif model == LOOP_T2_ALIAS or model.endswith("-loop") or model.endswith("-loop-t2"):
        depth = 2
    elif model == AUTO_ALIAS or model.endswith("-auto"):
        if not payload.get("tools") and not has_multimodal_content(payload):
            txt = extract_full_text(payload)
            if len(txt) <= 24000 and HARD_ALGO_RE.search(txt):
                depth = 3

    verify = bool(payload.get("loop_verify", False))
    if hdr_verify and str(hdr_verify).lower() in ("1", "true", "yes"):
        verify = True
    if model == VERIFY_ALIAS or model.endswith("-verify"):
        verify = True

    best_of_n = 1
    raw_bon = payload.get("best_of_n", hdr_bon)
    if raw_bon is not None:
        try:
            best_of_n = max(1, min(int(raw_bon), 4))
        except (TypeError, ValueError):
            best_of_n = 1
    elif model == MAX_ALIAS or model.endswith("-max"):
        best_of_n = 3

    return depth, verify, best_of_n


class Backend:
    def __init__(self, url: str, name: str, model_id: str | None = None):
        self.url = url.rstrip("/")
        self.parsed = urllib.parse.urlparse(self.url)
        self.name = name
        self.model_id = model_id
        self.inflight = 0
        self.total_requests = 0
        self.total_errors = 0


class M5Qwen4Router:
    def __init__(
        self,
        base_backends: list[Backend],
        loop_t2_backend: Backend | None = None,
        loop_t3_backend: Backend | None = None,
        trace_dir: Path | None = None,
        dream_state_dir: Path | None = None,
        spillover_threshold: int = 8,
    ):
        self.base_backends = base_backends
        self.loop_t2_backend = loop_t2_backend
        self.loop_t3_backend = loop_t3_backend
        self.trace_dir = trace_dir
        self.dream_state_dir = dream_state_dir
        self.spillover_threshold = max(1, int(spillover_threshold))
        self.lock = threading.Lock()
        self.router_hints: dict[str, Any] = {}
        self.reload_hints()

    def reload_hints(self) -> dict[str, Any]:
        if self.dream_state_dir is None:
            return {"reloaded": False, "reason": "no_dream_state_dir"}
        hints_path = self.dream_state_dir / "drafter" / "router_hints.json"
        if not hints_path.is_file():
            with self.lock:
                self.router_hints = {}
            return {"reloaded": True, "hints": 0}
        try:
            data = json.loads(hints_path.read_text(encoding="utf-8"))
            with self.lock:
                self.router_hints = data
            return {"reloaded": True, "hints": len(data.get("prefix_pins", {}))}
        except Exception as e:
            return {"reloaded": False, "error": str(e)}

    def pick_backend(self, depth: int, prefix_key: str) -> tuple[Backend, bool]:
        """Return (backend, used_native_neural_loop)."""
        if depth == 3 and self.loop_t3_backend is not None:
            return self.loop_t3_backend, True
        if depth >= 2 and self.loop_t2_backend is not None:
            return self.loop_t2_backend, True

        # Consistent-hash across base backends with load-aware burst spillover
        with self.lock:
            pins = self.router_hints.get("prefix_pins", {})
            h = hashlib.sha256(prefix_key.encode("utf-8", errors="ignore")).hexdigest()[:16]
            if h in pins:
                idx = int(pins[h]) % len(self.base_backends)
            else:
                idx = int(h[:8], 16) % len(self.base_backends)
            primary = self.base_backends[idx]
            if len(self.base_backends) > 1:
                least = min(self.base_backends, key=lambda b: (b.inflight, b.total_requests))
                if primary.inflight >= self.spillover_threshold and least.inflight < primary.inflight:
                    return least, False
                if (h not in pins) and (primary.inflight - least.inflight >= 2):
                    return least, False
            return primary, False

    def log_trace(self, entry: dict[str, Any]) -> None:
        if self.trace_dir is None:
            return
        try:
            self.trace_dir.mkdir(parents=True, exist_ok=True)
            with open(self.trace_dir / "traces.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception:
            pass


def relax_strict_tools(body: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Return a copy with tools[*].function.strict=False when a strict JSON schema is unsatisfiable."""
    tools = body.get("tools")
    if not isinstance(tools, list):
        return body, False
    changed = False
    new_tools = []
    for t in tools:
        if isinstance(t, dict):
            t2 = dict(t)
            fn = t2.get("function")
            if isinstance(fn, dict) and fn.get("strict") is True:
                fn2 = dict(fn)
                fn2["strict"] = False
                t2["function"] = fn2
                changed = True
            if t2.get("strict") is True:
                t2["strict"] = False
                changed = True
            new_tools.append(t2)
        else:
            new_tools.append(t)
    if not changed:
        return body, False
    out = dict(body)
    out["tools"] = new_tools
    return out, True


def forward_json(backend: Backend, path: str, body_dict: dict[str, Any], timeout: float = 3600.0) -> tuple[int, dict[str, Any], bytes]:
    send_body = dict(body_dict)
    send_body.pop("loop_depth", None)
    send_body.pop("loop_verify", None)
    send_body.pop("best_of_n", None)
    if backend.model_id:
        send_body["model"] = backend.model_id
    for attempt in range(2):
        raw = json.dumps(send_body).encode("utf-8")
        conn = http.client.HTTPConnection(backend.parsed.hostname, backend.parsed.port or 80, timeout=timeout)
        try:
            conn.request("POST", path, body=raw, headers={"Content-Type": "application/json", "Content-Length": str(len(raw))})
            resp = conn.getresponse()
            data = resp.read()
        finally:
            conn.close()
        if resp.status == 400 and attempt == 0 and b"schema" in data.lower():
            relaxed, changed = relax_strict_tools(send_body)
            if changed:
                send_body = relaxed
                continue
        try:
            parsed = json.loads(data.decode("utf-8", errors="replace"))
        except Exception:
            parsed = {}
        return resp.status, parsed, data
    return 500, {}, b"{}"


def make_handler(router: M5Qwen4Router):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path in ("/health", "/ready"):
                self._send_json(200, {
                    "status": "ok",
                    "base_backends": [b.url for b in router.base_backends],
                    "loop_t2_backend": router.loop_t2_backend.url if router.loop_t2_backend else None,
                    "loop_t3_backend": router.loop_t3_backend.url if router.loop_t3_backend else None,
                })
                return
            if self.path == "/v1/models":
                now = int(time.time())
                models = [
                    {"id": BASE_MODEL_NAME, "object": "model", "created": now, "owned_by": "bonellisystems"},
                    {"id": LOOP_T2_ALIAS, "object": "model", "created": now, "owned_by": "bonellisystems"},
                    {"id": LOOP_T3_ALIAS, "object": "model", "created": now, "owned_by": "bonellisystems"},
                    {"id": VERIFY_ALIAS, "object": "model", "created": now, "owned_by": "bonellisystems"},
                    {"id": AUTO_ALIAS, "object": "model", "created": now, "owned_by": "bonellisystems"},
                    {"id": MAX_ALIAS, "object": "model", "created": now, "owned_by": "bonellisystems"},
                ]
                self._send_json(200, {"object": "list", "data": models})
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path == "/v1/dream/reload":
                res = router.reload_hints()
                self._send_json(200, res)
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
            except Exception as e:
                self._send_json(400, {"error": f"invalid json: {e}"})
                return

            t0 = time.monotonic()
            depth, verify, best_of_n = resolve_routing(payload, self.headers)
            pkey = extract_prefix_key(payload)
            backend, used_neural = router.pick_backend(depth, pkey)

            # If caller explicitly requested depth >= 2 (not -auto) without a neural backend, enable Pass 2 verify
            if depth >= 2 and not used_neural and not str(payload.get("model", "")).endswith("-auto"):
                verify = True

            # Short-circuit multi-pass modes for tools, multimodal, or long-needle prompts where Pass 1 is optimal
            bypass_multi = bool(payload.get("tools") or has_multimodal_content(payload) or estimate_prompt_chars(payload) > 24000)
            if bypass_multi:
                verify = False
                best_of_n = 1

            stream = bool(payload.get("stream", False))
            backend.inflight += 1
            backend.total_requests += 1
            try:
                if best_of_n >= 2:
                    self._run_best_of_n(backend, self.path, payload, stream, best_of_n)
                elif verify:
                    self._run_kv_hot_verify(backend, self.path, payload, stream)
                else:
                    self._proxy_direct(backend, self.path, payload, stream)
                dt_ms = round((time.monotonic() - t0) * 1000.0, 1)
                router.log_trace({
                    "ts": time.time(),
                    "model": payload.get("model"),
                    "depth": depth,
                    "neural_loop": used_neural,
                    "verify": verify,
                    "best_of_n": best_of_n,
                    "backend": backend.name,
                    "prefix_hash": hashlib.sha256(pkey.encode("utf-8", errors="ignore")).hexdigest()[:16],
                    "prefix_preview": redact(pkey[:160]),
                    "latency_ms": dt_ms,
                })
            except Exception as e:
                backend.total_errors += 1
                try:
                    self._send_json(502, {"error": str(e)})
                except Exception:
                    pass
            finally:
                backend.inflight = max(0, backend.inflight - 1)

        def _proxy_direct(self, backend: Backend, path: str, payload: dict[str, Any], stream: bool) -> None:
            send_body = dict(payload)
            send_body.pop("loop_depth", None)
            send_body.pop("loop_verify", None)
            send_body.pop("best_of_n", None)
            if backend.model_id:
                send_body["model"] = backend.model_id
            for attempt in range(2):
                data = json.dumps(send_body).encode("utf-8")
                conn = http.client.HTTPConnection(backend.parsed.hostname, backend.parsed.port or 80, timeout=3600.0)
                try:
                    conn.request("POST", path, body=data, headers={"Content-Type": "application/json", "Content-Length": str(len(data))})
                    resp = conn.getresponse()
                    if resp.status == 400 and attempt == 0:
                        err_body = resp.read()
                        if b"schema" in err_body.lower():
                            relaxed, changed = relax_strict_tools(send_body)
                            if changed:
                                send_body = relaxed
                                continue
                        self.send_response(400)
                        self.send_header("Content-Type", resp.getheader("Content-Type") or "application/json")
                        self.send_header("Content-Length", str(len(err_body)))
                        self.end_headers()
                        self.wfile.write(err_body)
                        return
                    self.send_response(resp.status)
                    if stream:
                        self.send_header("Content-Type", resp.getheader("Content-Type") or "text/event-stream")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        while True:
                            chunk = resp.read(4096)
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            self.wfile.flush()
                    else:
                        out = resp.read()
                        self.send_header("Content-Type", resp.getheader("Content-Type") or "application/json")
                        self.send_header("Content-Length", str(len(out)))
                        self.end_headers()
                        self.wfile.write(out)
                    return
                finally:
                    conn.close()

        def _run_kv_hot_verify(self, backend: Backend, path: str, payload: dict[str, Any], stream: bool) -> None:
            p1 = dict(payload)
            p1["stream"] = False
            status1, parsed1, raw1 = forward_json(backend, path, p1)
            if status1 != 200 or not parsed1.get("choices"):
                self.send_response(status1)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw1)))
                self.end_headers()
                self.wfile.write(raw1)
                return

            draft_msg = (parsed1["choices"][0].get("message") or {})
            draft_text = draft_msg.get("content") or ""
            orig_msgs = list(payload.get("messages") or [])
            p2_msgs = [{"role": "system", "content": LOOP_VERIFY_SYSTEM}] + orig_msgs + [
                {"role": "assistant", "content": draft_text},
                {
                    "role": "user",
                    "content": (
                        "Verify your answer above against every requirement and edge case of my original request. "
                        "If anything is flawed or violates a formatting rule, fix it; otherwise keep it clean. "
                        "Output ONLY the final verified answer."
                    ),
                },
            ]
            p2 = dict(payload)
            p2["messages"] = p2_msgs
            self._proxy_direct(backend, path, p2, stream)

        def _run_best_of_n(self, backend: Backend, path: str, payload: dict[str, Any], stream: bool, n: int) -> None:
            def call_one(i: int) -> tuple[int, dict[str, Any], bytes]:
                sub = dict(payload)
                sub["stream"] = False
                # Ensure diverse parallel sampling across trajectories
                if sub.get("temperature") is None or float(sub.get("temperature", 0.0)) == 0.0:
                    sub["temperature"] = 0.7 if i > 0 else 0.0
                return forward_json(backend, path, sub)

            with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:
                results = list(pool.map(call_one, range(n)))

            good = [(st, parsed, raw) for st, parsed, raw in results if st == 200 and parsed.get("choices")]
            if not good:
                st, _, raw = results[0]
                self.send_response(st)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            texts = [((p["choices"][0].get("message") or {}).get("content") or "").strip() for _, p, _ in good]
            # Fast-path: if all non-empty candidates agree verbatim, return immediately with zero judge overhead
            non_empty = [t for t in texts if t]
            if non_empty and len(set(non_empty)) == 1 and not stream:
                _, _, raw0 = good[0]
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw0)))
                self.end_headers()
                self.wfile.write(raw0)
                return

            cand_block = "\n\n".join(f"=== Candidate {idx+1} ===\n{txt}" for idx, txt in enumerate(texts))
            orig_msgs = list(payload.get("messages") or [])
            judge_msgs = [{"role": "system", "content": BEST_OF_N_SYSTEM}] + orig_msgs + [
                {
                    "role": "user",
                    "content": (
                        f"Here are {len(texts)} independent candidate solutions to the original request above:\n\n"
                        f"{cand_block}\n\n"
                        "Compare them rigorously, verify every edge case and calculation, fix any error, "
                        "and output ONLY the single best, verified final answer."
                    ),
                }
            ]
            p_judge = dict(payload)
            p_judge["messages"] = judge_msgs
            p_judge["temperature"] = 0.0
            self._proxy_direct(backend, path, p_judge, stream)

    return Handler


class HighConcHTTPServer(ThreadingHTTPServer):
    request_queue_size = 256
    allow_reuse_address = True
    daemon_threads = True


def main() -> int:
    ap = argparse.ArgumentParser(description="Mac Studio M5 Ultra Qwen4-35B-A3B Loop & Dreaming Router")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8895)
    ap.add_argument("--base-url", required=True, help="Comma-separated primary d=1 backend URL(s)")
    ap.add_argument("--base-model", default="", help="Override upstream model name for base backend")
    ap.add_argument("--loop-t2-url", default="", help="Optional co-resident T=2 neural loop backend URL")
    ap.add_argument("--loop-t2-model", default="", help="Override upstream model name for T=2 backend")
    ap.add_argument("--loop-t3-url", default="", help="Optional co-resident T=3 neural loop backend URL")
    ap.add_argument("--loop-t3-model", default="", help="Override upstream model name for T=3 backend")
    ap.add_argument("--trace-dir", default="")
    ap.add_argument("--dream-state-dir", default="")
    ap.add_argument("--spillover-threshold", type=int, default=8, help="Inflight threshold before spilling prefix to least-loaded base replica")
    args = ap.parse_args()

    bases = [
        Backend(u.strip(), f"m5-base-{i+1}", args.base_model or None)
        for i, u in enumerate(args.base_url.split(","))
        if u.strip()
    ]
    t2 = Backend(args.loop_t2_url, "m5-loop-t2", args.loop_t2_model or None) if args.loop_t2_url else None
    t3 = Backend(args.loop_t3_url, "m5-loop-t3", args.loop_t3_model or None) if args.loop_t3_url else None
    router = M5Qwen4Router(
        base_backends=bases,
        loop_t2_backend=t2,
        loop_t3_backend=t3,
        trace_dir=Path(args.trace_dir).expanduser() if args.trace_dir else None,
        dream_state_dir=Path(args.dream_state_dir).expanduser() if args.dream_state_dir else None,
        spillover_threshold=args.spillover_threshold,
    )
    srv = HighConcHTTPServer((args.host, args.port), make_handler(router))
    print(f"Qwen4 M5 Ultra Router listening on http://{args.host}:{args.port}", flush=True)
    print(f"  d=1 base   : {[b.url for b in bases]}", flush=True)
    print(f"  T=2 neural : {t2.url if t2 else 'fallback to KV-hot Pass 2 verify'}", flush=True)
    print(f"  T=3 neural : {t3.url if t3 else 'fallback to T=2 / verify'}", flush=True)
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
