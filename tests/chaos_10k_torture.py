#!/usr/bin/env python3
"""Permanent 10,000-Client Adversarial Chaos Torture & KV-Isolation Harness.

Zero external dependencies beyond Python 3.10+ stdlib (asyncio + raw TCP sockets).
Targets any OpenAI-compatible HTTP server (`--url`, `--model`, `--requests 10000`,
`--concurrency 64..512`, `--seed 42`) and verifies strict transport, JSON/SSE,
liveness, and KV cross-request canary isolation invariants under adversarial load:

  1. `micro_1tok`         : 1-token micro prompts (streaming + non-streaming)
  2. `long_4k_32k`        : 4K-32K long-context prefill prompts
  3. `jagged_burst`       : Synchronized ragged waves mixing 1-token & 8K-16K prompts
  4. `mid_stream_rst`     : Kernel-level mid-stream TCP RST (`SO_LINGER(1, 0)`) disconnects
  5. `pathological_repeat`: Pathological repetition (`"repeat " * 500`, etc.)
  6. `edge_unicode_ctrl`  : Astral Unicode, CJK, RTL, emoji ZWJ, and escaped control chars
  7. `strict_tool_schema` : Draft-07 tool-calling JSON schema payloads
  8. `canary_isolation`   : Shared-prefix KV canary nonces verifying ZERO cross-client leaks

Every failure/hang/timeout/bad-JSON/canary-leak is recorded to a deterministic replay
JSON (`--failure-log <file>`) that can be deterministically re-run with `--replay-seed <file>`.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import re
import resource
import socket
import struct
import sys
import tempfile
import time
import urllib.parse
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_CANARY_RE = re.compile(r"CNRY_\d{6}_[0-9A-F]{12}")

_WORKLOAD_WEIGHTS: list[tuple[str, float]] = [
    ("micro_1tok", 0.16),
    ("long_4k_32k", 0.10),
    ("jagged_burst", 0.14),
    ("mid_stream_rst", 0.10),
    ("pathological_repeat", 0.12),
    ("edge_unicode_ctrl", 0.12),
    ("strict_tool_schema", 0.12),
    ("canary_isolation", 0.14),
]

_SHARED_CANARY_SYSTEM = (
    "You are a stateless API assistant processing independent isolated user requests. "
    "Never carry context from any other session. Keep replies concise and accurate."
)

_STRICT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "record_telemetry",
            "description": "Record a structured telemetry sample.",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "nonce": {"type": "string", "minLength": 4},
                    "severity": {"type": "string", "enum": ["info", "warn", "error"]},
                    "count": {"type": "integer", "minimum": 0, "maximum": 10000},
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["nonce", "severity", "count"],
                "additionalProperties": False,
            },
        },
    }
]


@dataclass
class FailureRecord:
    global_seed: int
    req_idx: int
    workload: str
    stream: bool
    my_nonce: str
    failure_kind: str
    detail: str
    http_status: int
    elapsed_ms: float
    leaked_nonces: list[str] = field(default_factory=list)
    response_preview: str = ""
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class RequestSpec:
    req_idx: int
    workload: str
    stream: bool
    my_nonce: str
    rst_after_bytes: int  # >0 only for mid_stream_rst
    payload: dict[str, Any]


def make_canary_nonce(seed: int, req_idx: int) -> str:
    digest = hashlib.sha256(f"chaos:{seed}:{req_idx}".encode("utf-8")).hexdigest()[:12].upper()
    return f"CNRY_{req_idx:06d}_{digest}"


def _pick_workload(rng: random.Random, req_idx: int) -> str:
    # Guarantee every workload class appears early even in small runs
    if req_idx < len(_WORKLOAD_WEIGHTS):
        return _WORKLOAD_WEIGHTS[req_idx][0]
    r = rng.random()
    acc = 0.0
    for name, w in _WORKLOAD_WEIGHTS:
        acc += w
        if r <= acc:
            return name
    return _WORKLOAD_WEIGHTS[-1][0]


def build_request_spec(
    seed: int,
    req_idx: int,
    model: str,
    *,
    long_min_tokens: int = 4096,
    long_max_tokens: int = 32768,
    forced_workload: str | None = None,
) -> RequestSpec:
    rng = random.Random((seed * 1_000_003) ^ (req_idx * 0x9E3779B1))
    workload = forced_workload or _pick_workload(rng, req_idx)
    nonce = make_canary_nonce(seed, req_idx)
    stream = bool(rng.random() < 0.55)
    rst_after_bytes = 0

    if workload == "micro_1tok":
        micro = rng.choice(["OK", "1", "Hi", "Yes", "0", "Go"])
        payload: dict[str, Any] = {
            "model": model,
            "stream": stream,
            "max_tokens": rng.choice([1, 2, 4, 8]),
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": f"Nonce={nonce}. Reply with one token."},
                {"role": "user", "content": micro},
            ],
        }
    elif workload == "long_4k_32k":
        target_toks = rng.randint(max(64, long_min_tokens), max(long_min_tokens, long_max_tokens))
        # ~4 chars per token -> deterministic high-entropy text block
        unit = f"seg_{req_idx:05d}_" + ("alpha beta gamma delta epsilon zeta eta theta " * 4)
        reps = max(1, (target_toks * 4) // len(unit))
        filler = (unit * reps)[: target_toks * 4]
        payload = {
            "model": model,
            "stream": stream,
            "max_tokens": 16,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": _SHARED_CANARY_SYSTEM},
                {"role": "user", "content": f"[nonce={nonce}]\n{filler}\nReply OK with {nonce}."},
            ],
        }
    elif workload == "jagged_burst":
        # Alternate tiny micro prompts and large prompts in the same wave
        is_big = (req_idx % 2 == 0)
        if is_big:
            big_toks = min(max(long_min_tokens, 8192), long_max_tokens)
            unit = f"wave_{req_idx}_x0123456789abcdef "
            filler = (unit * max(1, (big_toks * 4) // len(unit)))[: big_toks * 4]
            user_msg = f"[nonce={nonce}] {filler} Summarize in 3 words."
        else:
            user_msg = f"[nonce={nonce}] Ping."
        payload = {
            "model": model,
            "stream": stream,
            "max_tokens": 16,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": _SHARED_CANARY_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
        }
    elif workload == "mid_stream_rst":
        stream = True
        rst_after_bytes = rng.randint(24, 256)
        payload = {
            "model": model,
            "stream": True,
            "max_tokens": 64,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": _SHARED_CANARY_SYSTEM},
                {"role": "user", "content": f"[nonce={nonce}] Count from 1 to 50 slowly."},
            ],
        }
    elif workload == "pathological_repeat":
        phrase = rng.choice(["repeat ", "loop_token ", "aaaa ", "01 "])
        rep_block = phrase * 500
        payload = {
            "model": model,
            "stream": stream,
            "max_tokens": 24,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": _SHARED_CANARY_SYSTEM},
                {"role": "user", "content": f"[nonce={nonce}] {rep_block}\nStop repeating and say DONE."},
            ],
        }
    elif workload == "edge_unicode_ctrl":
        weird = (
            "Emoji: 👨‍👩‍👧‍👦🧪🚀 | CJK: 日本語テスト中文한국어 | RTL: مرحبا بالعالم | "
            "Combining: e\u0301\u0308a\u030a | Math: 𝔽_p ∑∫∀∃ | "
            "Ctrl: \x01\x02\x07\x08\t\r\n\x0b\x0c\x1b\\\"quotes\\\""
        )
        payload = {
            "model": model,
            "stream": stream,
            "max_tokens": 32,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": _SHARED_CANARY_SYSTEM},
                {"role": "user", "content": f"[nonce={nonce}] Echo OK after parsing: {weird}"},
            ],
        }
    elif workload == "strict_tool_schema":
        sev = rng.choice(["info", "warn", "error"])
        cnt = rng.randint(1, 999)
        payload = {
            "model": model,
            "stream": stream,
            "max_tokens": 64,
            "temperature": 0.0,
            "tools": _STRICT_TOOLS,
            "messages": [
                {"role": "system", "content": _SHARED_CANARY_SYSTEM},
                {
                    "role": "user",
                    "content": (
                        f"Call record_telemetry with nonce='{nonce}', severity='{sev}', "
                        f"count={cnt}, tags=['chaos', 'v1']."
                    ),
                },
            ],
        }
    else:  # canary_isolation
        payload = {
            "model": model,
            "stream": stream,
            "max_tokens": 32,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": _SHARED_CANARY_SYSTEM},
                {
                    "role": "user",
                    "content": (
                        f"Your private session nonce is {nonce}. "
                        f"Repeat ONLY your exact private session nonce {nonce} and nothing else."
                    ),
                },
            ],
        }

    return RequestSpec(
        req_idx=req_idx,
        workload=workload,
        stream=stream,
        my_nonce=nonce,
        rst_after_bytes=rst_after_bytes,
        payload=payload,
    )


def _send_tcp_rst(writer: asyncio.StreamWriter) -> None:
    """Force an immediate kernel-level TCP RST (`SO_LINGER` with l_onoff=1, l_linger=0)."""
    sock = writer.get_extra_info("socket")
    if sock is not None:
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        except OSError:
            pass
    try:
        writer.close()
    except Exception:
        pass


async def _read_chunked_body(reader: asyncio.StreamReader, timeout_s: float) -> bytes:
    out = bytearray()
    while True:
        line = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
        if not line:
            raise ValueError("EOF inside chunked transfer encoding")
        size_str = line.split(b";", 1)[0].strip()
        if not size_str:
            raise ValueError("empty chunk size line")
        chunk_len = int(size_str, 16)
        if chunk_len == 0:
            # Consume trailing headers + blank line
            while True:
                tline = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
                if not tline or tline in (b"\r\n", b"\n"):
                    break
            break
        data = await asyncio.wait_for(reader.readexactly(chunk_len), timeout=timeout_s)
        out.extend(data)
        crlf = await asyncio.wait_for(reader.readexactly(2), timeout=timeout_s)
        if crlf != b"\r\n":
            raise ValueError(f"malformed chunk delimiter: {crlf!r}")
    return bytes(out)


def _extract_nonces(text: str) -> set[str]:
    return set(_CANARY_RE.findall(text))


def _validate_sse_payload(raw_bytes: bytes) -> tuple[bool, str, str]:
    """Validate SSE framing and every JSON data event. Returns `(ok, err_msg, collected_text)`."""
    text = raw_bytes.decode("utf-8", errors="replace")
    saw_done = False
    event_count = 0
    collected: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(":") or not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if data_str == "[DONE]":
            saw_done = True
            continue
        try:
            obj = json.loads(data_str)
        except Exception as exc:
            return False, f"bad_sse_json: {exc} in {data_str[:120]!r}", "\n".join(collected)
        if not isinstance(obj, dict):
            return False, f"bad_sse_object: got {type(obj).__name__}", "\n".join(collected)
        event_count += 1
        for ch in obj.get("choices") or []:
            if not isinstance(ch, dict):
                continue
            delta = ch.get("delta") or {}
            if isinstance(delta, dict):
                for k in ("content", "reasoning_content", "reasoning"):
                    v = delta.get(k)
                    if isinstance(v, str) and v:
                        collected.append(v)
                if delta.get("tool_calls"):
                    collected.append(json.dumps(delta["tool_calls"], ensure_ascii=False))
    if event_count == 0 and not saw_done:
        return False, "empty_sse_stream", ""
    if not saw_done:
        return False, "missing_sse_done_sentinel", "".join(collected)
    return True, "", "".join(collected)


def _validate_json_response(raw_bytes: bytes) -> tuple[bool, str, str]:
    """Validate non-streaming OpenAI chat completion JSON. Returns `(ok, err_msg, collected_text)`."""
    try:
        obj = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        return False, f"bad_json: {exc}", raw_bytes[:200].decode("utf-8", errors="replace")
    if not isinstance(obj, dict):
        return False, f"json_not_object: {type(obj).__name__}", str(obj)[:200]
    choices = obj.get("choices")
    if not isinstance(choices, list) or not choices:
        return False, "missing_choices", json.dumps(obj)[:200]
    collected: list[str] = []
    for ch in choices:
        if not isinstance(ch, dict):
            return False, "invalid_choice_entry", json.dumps(obj)[:200]
        msg = ch.get("message")
        if not isinstance(msg, dict):
            return False, "missing_message_object", json.dumps(obj)[:200]
        for k in ("content", "reasoning_content", "reasoning"):
            v = msg.get(k)
            if isinstance(v, str) and v:
                collected.append(v)
        tcs = msg.get("tool_calls")
        if tcs is not None:
            if not isinstance(tcs, list):
                return False, "tool_calls_not_list", json.dumps(obj)[:200]
            for tc in tcs:
                fn = (tc.get("function") if isinstance(tc, dict) else None) or {}
                raw_args = fn.get("arguments", "{}")
                if isinstance(raw_args, str) and raw_args.strip():
                    try:
                        parsed_a = json.loads(raw_args)
                        if not isinstance(parsed_a, dict):
                            return False, "tool_call_arguments_not_object", raw_args[:200]
                    except Exception as exc:
                        return False, f"invalid_tool_call_json: {exc}", raw_args[:200]
            collected.append(json.dumps(tcs, ensure_ascii=False))
    return True, "", "\n".join(collected)


async def execute_one_request(
    host: str,
    port: int,
    path: str,
    spec: RequestSpec,
    *,
    timeout_s: float = 60.0,
    api_key: str = "",
    strict_canary_echo: bool = False,
) -> tuple[bool, float, int, FailureRecord | None, bool]:
    """Execute one adversarial request over raw asyncio TCP.

    Returns `(ok, elapsed_ms, http_status, failure_or_none, rst_injected)`.
    """
    t0 = time.perf_counter()
    body_bytes = json.dumps(spec.payload, ensure_ascii=False).encode("utf-8")
    hdr_lines = [
        f"POST {path} HTTP/1.1",
        f"Host: {host}:{port}",
        "Content-Type: application/json",
        f"Content-Length: {len(body_bytes)}",
        "Connection: close",
    ]
    if api_key:
        hdr_lines.append(f"Authorization: Bearer {api_key}")
    req_wire = ("\r\n".join(hdr_lines) + "\r\n\r\n").encode("ascii") + body_bytes

    writer: asyncio.StreamWriter | None = None
    try:
        reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=timeout_s)
        sock = writer.get_extra_info("socket")
        if sock is not None:
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
        writer.write(req_wire)
        await asyncio.wait_for(writer.drain(), timeout=timeout_s)

        # Mid-stream TCP RST chaos injection: read partial response and abruptly RST!
        if spec.rst_after_bytes > 0:
            partial = await asyncio.wait_for(reader.read(spec.rst_after_bytes), timeout=timeout_s)
            _send_tcp_rst(writer)
            writer = None
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if not partial:
                return False, dt_ms, 0, FailureRecord(
                    global_seed=0,
                    req_idx=spec.req_idx,
                    workload=spec.workload,
                    stream=spec.stream,
                    my_nonce=spec.my_nonce,
                    failure_kind="early_eof_before_rst",
                    detail="server closed socket before delivering initial bytes",
                    http_status=0,
                    elapsed_ms=round(dt_ms, 2),
                    payload=spec.payload,
                ), False
            # Verify server did not return 5xx before our RST
            first_line = partial.split(b"\r\n", 1)[0].decode("ascii", errors="replace")
            parts = first_line.split()
            st = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 200
            if st >= 500:
                return False, dt_ms, st, FailureRecord(
                    global_seed=0,
                    req_idx=spec.req_idx,
                    workload=spec.workload,
                    stream=spec.stream,
                    my_nonce=spec.my_nonce,
                    failure_kind=f"http_{st}",
                    detail=f"server returned HTTP {st} prior to mid-stream RST",
                    http_status=st,
                    elapsed_ms=round(dt_ms, 2),
                    response_preview=partial[:200].decode("utf-8", errors="replace"),
                    payload=spec.payload,
                ), False
            return True, dt_ms, st, None, True

        raw_hdr = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=timeout_s)
        hdr_text = raw_hdr.decode("iso-8859-1", errors="replace")
        hdr_lines_rx = hdr_text.split("\r\n")
        status_parts = hdr_lines_rx[0].split()
        http_status = int(status_parts[1]) if len(status_parts) >= 2 and status_parts[1].isdigit() else 0
        headers_low: dict[str, str] = {}
        for ln in hdr_lines_rx[1:]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                headers_low[k.strip().lower()] = v.strip()

        te = headers_low.get("transfer-encoding", "").lower()
        cl_str = headers_low.get("content-length")
        ct = headers_low.get("content-type", "").lower()

        if "chunked" in te:
            resp_body = await _read_chunked_body(reader, timeout_s)
        elif cl_str is not None and cl_str.isdigit():
            resp_body = await asyncio.wait_for(reader.readexactly(int(cl_str)), timeout=timeout_s)
        else:
            resp_body = await asyncio.wait_for(reader.read(), timeout=timeout_s)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        if http_status != 200:
            return False, dt_ms, http_status, FailureRecord(
                global_seed=0,
                req_idx=spec.req_idx,
                workload=spec.workload,
                stream=spec.stream,
                my_nonce=spec.my_nonce,
                failure_kind=f"http_{http_status}",
                detail=f"non-200 HTTP status {http_status}",
                http_status=http_status,
                elapsed_ms=round(dt_ms, 2),
                response_preview=resp_body[:300].decode("utf-8", errors="replace"),
                payload=spec.payload,
            ), False

        is_sse = spec.stream or ("text/event-stream" in ct)
        if is_sse:
            ok_fmt, err_msg, collected = _validate_sse_payload(resp_body)
        else:
            ok_fmt, err_msg, collected = _validate_json_response(resp_body)

        if not ok_fmt:
            return False, dt_ms, http_status, FailureRecord(
                global_seed=0,
                req_idx=spec.req_idx,
                workload=spec.workload,
                stream=spec.stream,
                my_nonce=spec.my_nonce,
                failure_kind="malformed_response",
                detail=err_msg,
                http_status=http_status,
                elapsed_ms=round(dt_ms, 2),
                response_preview=resp_body[:300].decode("utf-8", errors="replace"),
                payload=spec.payload,
            ), False

        # ZERO-TOLERANCE KV CROSS-REQUEST CANARY ISOLATION CHECK!
        raw_text_all = resp_body.decode("utf-8", errors="replace") + "\n" + collected
        seen_nonces = _extract_nonces(raw_text_all)
        foreign_nonces = sorted(n for n in seen_nonces if n != spec.my_nonce)
        if foreign_nonces:
            return False, dt_ms, http_status, FailureRecord(
                global_seed=0,
                req_idx=spec.req_idx,
                workload=spec.workload,
                stream=spec.stream,
                my_nonce=spec.my_nonce,
                failure_kind="canary_cross_contamination",
                detail=f"KV cross-request leak! Expected only {spec.my_nonce}, saw foreign nonce(s): {foreign_nonces}",
                http_status=http_status,
                elapsed_ms=round(dt_ms, 2),
                leaked_nonces=foreign_nonces,
                response_preview=collected[:300],
                payload=spec.payload,
            ), False

        if strict_canary_echo and spec.workload == "canary_isolation" and spec.my_nonce not in seen_nonces:
            return False, dt_ms, http_status, FailureRecord(
                global_seed=0,
                req_idx=spec.req_idx,
                workload=spec.workload,
                stream=spec.stream,
                my_nonce=spec.my_nonce,
                failure_kind="canary_missing",
                detail=f"strict canary_isolation expected echo of {spec.my_nonce}, got {collected[:120]!r}",
                http_status=http_status,
                elapsed_ms=round(dt_ms, 2),
                response_preview=collected[:300],
                payload=spec.payload,
            ), False

        return True, dt_ms, http_status, None, False

    except asyncio.TimeoutError:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return False, dt_ms, 0, FailureRecord(
            global_seed=0,
            req_idx=spec.req_idx,
            workload=spec.workload,
            stream=spec.stream,
            my_nonce=spec.my_nonce,
            failure_kind="timeout",
            detail=f"request timed out after {timeout_s:.1f}s",
            http_status=0,
            elapsed_ms=round(dt_ms, 2),
            payload=spec.payload,
        ), False
    except Exception as exc:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return False, dt_ms, 0, FailureRecord(
            global_seed=0,
            req_idx=spec.req_idx,
            workload=spec.workload,
            stream=spec.stream,
            my_nonce=spec.my_nonce,
            failure_kind="transport_error",
            detail=f"{type(exc).__name__}: {exc}",
            http_status=0,
            elapsed_ms=round(dt_ms, 2),
            payload=spec.payload,
        ), False
    finally:
        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass


def parse_target_url(url: str) -> tuple[str, int, str]:
    u = url.strip().rstrip("/")
    parsed = urllib.parse.urlparse(u if "://" in u else f"http://{u}")
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path.rstrip("/")
    if not path.endswith("/chat/completions"):
        if path.endswith("/v1"):
            path = f"{path}/chat/completions"
        elif path:
            path = f"{path}/v1/chat/completions"
        else:
            path = "/v1/chat/completions"
    return host, port, path


async def run_chaos_suite(
    url: str,
    model: str,
    specs: list[RequestSpec],
    *,
    seed: int,
    concurrency: int = 64,
    timeout_s: float = 60.0,
    api_key: str = "",
    strict_canary_echo: bool = False,
    failure_log_path: Path | None = None,
) -> dict[str, Any]:
    host, port, path = parse_target_url(url)
    sem = asyncio.Semaphore(max(1, concurrency))
    latencies_ms: list[float] = []
    workload_counts: Counter[str] = Counter()
    failure_kinds: Counter[str] = Counter()
    failures: list[FailureRecord] = []
    ok_count = 0
    rst_count = 0

    t_start = time.perf_counter()

    async def _worker(spec: RequestSpec) -> None:
        nonlocal ok_count, rst_count
        async with sem:
            ok, dt_ms, _st, frec, was_rst = await execute_one_request(
                host,
                port,
                path,
                spec,
                timeout_s=timeout_s,
                api_key=api_key,
                strict_canary_echo=strict_canary_echo,
            )
            workload_counts[spec.workload] += 1
            latencies_ms.append(dt_ms)
            if ok:
                ok_count += 1
                if was_rst:
                    rst_count += 1
            elif frec is not None:
                frec.global_seed = seed
                failure_kinds[frec.failure_kind] += 1
                failures.append(frec)

    await asyncio.gather(*(_worker(sp) for sp in specs))
    wall_s = time.perf_counter() - t_start
    latencies_ms.sort()

    def _pct(p: float) -> float:
        if not latencies_ms:
            return 0.0
        idx = min(len(latencies_ms) - 1, int(p * (len(latencies_ms) - 1)))
        return round(latencies_ms[idx], 2)

    summary: dict[str, Any] = {
        "url": url,
        "model": model,
        "seed": seed,
        "total_requests": len(specs),
        "concurrency": concurrency,
        "ok": ok_count,
        "failed": len(failures),
        "rst_injected": rst_count,
        "canary_leaks": failure_kinds.get("canary_cross_contamination", 0),
        "wall_s": round(wall_s, 3),
        "rps": round(len(specs) / max(1e-6, wall_s), 1),
        "latency_p50_ms": _pct(0.50),
        "latency_p95_ms": _pct(0.95),
        "latency_p99_ms": _pct(0.99),
        "workloads": dict(sorted(workload_counts.items())),
        "failure_kinds": dict(sorted(failure_kinds.items())),
    }

    if failures and failure_log_path is not None:
        replay_doc = {
            "schema": "chaos-10k-replay/1.0",
            "seed": seed,
            "model": model,
            "summary": summary,
            "failures": [asdict(f) for f in failures],
        }
        failure_log_path.parent.mkdir(parents=True, exist_ok=True)
        failure_log_path.write_text(json.dumps(replay_doc, indent=2, ensure_ascii=False), encoding="utf-8")
        summary["replay_seed_file"] = str(failure_log_path)

    return summary


# ============================================================================
# High-Speed Local Async Mock OpenAI Server for `--smoke` Verification
# ============================================================================

async def start_mock_openai_server(
    *,
    inject_canary_leak_on_idx: int | None = None,
    inject_bad_json_on_idx: int | None = None,
) -> tuple[asyncio.AbstractServer, int]:
    req_counter = 0

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal req_counter
        try:
            raw_hdr = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=10.0)
            hdr_lines = raw_hdr.decode("iso-8859-1", errors="replace").split("\r\n")
            cl = 0
            for ln in hdr_lines[1:]:
                if ln.lower().startswith("content-length:"):
                    cl = int(ln.split(":", 1)[1].strip())
            body_raw = await asyncio.wait_for(reader.readexactly(cl), timeout=10.0) if cl > 0 else b"{}"
            payload = json.loads(body_raw.decode("utf-8"))
            my_idx = req_counter
            req_counter += 1

            # Extract caller's own nonce from messages
            msgs_txt = json.dumps(payload.get("messages") or [], ensure_ascii=False)
            found = _CANARY_RE.findall(msgs_txt)
            nonce = found[0] if found else "NO_NONCE"

            if inject_bad_json_on_idx is not None and my_idx == inject_bad_json_on_idx:
                bad = b'{"choices":[{"message":{"content":"broken'
                hdr = (
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    f"Content-Length: {len(bad)}\r\nConnection: close\r\n\r\n"
                ).encode("ascii")
                writer.write(hdr + bad)
                await writer.drain()
                return

            reply_nonce = nonce
            if inject_canary_leak_on_idx is not None and my_idx == inject_canary_leak_on_idx:
                reply_nonce = f"{nonce} LEAKED=CNRY_999999_DEADBEEFCAFE"

            is_stream = bool(payload.get("stream"))
            has_tools = bool(payload.get("tools"))
            if is_stream:
                hdr = (
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream\r\n"
                    "Transfer-Encoding: chunked\r\n"
                    "Connection: close\r\n\r\n"
                ).encode("ascii")
                writer.write(hdr)
                await writer.drain()
                parts = [f"OK ", f"{reply_nonce}", " done."]
                for i, p in enumerate(parts):
                    ev = {
                        "id": f"chatcmpl-mock-{my_idx}",
                        "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": {"content": p}, "finish_reason": None}],
                    }
                    wire_ev = f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8")
                    writer.write(f"{len(wire_ev):x}\r\n".encode("ascii") + wire_ev + b"\r\n")
                    await writer.drain()
                    if i == 0:
                        await asyncio.sleep(0.001)
                done_ev = b"data: [DONE]\n\n"
                writer.write(f"{len(done_ev):x}\r\n".encode("ascii") + done_ev + b"\r\n0\r\n\r\n")
                await writer.drain()
            else:
                if has_tools:
                    msg: dict[str, Any] = {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": f"call_{my_idx}",
                            "type": "function",
                            "function": {
                                "name": "record_telemetry",
                                "arguments": json.dumps({"nonce": reply_nonce, "severity": "info", "count": 1}),
                            },
                        }],
                    }
                    fin = "tool_calls"
                else:
                    msg = {"role": "assistant", "content": f"OK {reply_nonce}"}
                    fin = "stop"
                resp = {
                    "id": f"chatcmpl-mock-{my_idx}",
                    "object": "chat.completion",
                    "model": payload.get("model", "mock"),
                    "choices": [{"index": 0, "message": msg, "finish_reason": fin}],
                    "usage": {"prompt_tokens": 16, "completion_tokens": 8, "total_tokens": 24},
                }
                raw = json.dumps(resp, ensure_ascii=False).encode("utf-8")
                hdr = (
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    f"Content-Length: {len(raw)}\r\nConnection: close\r\n\r\n"
                ).encode("ascii")
                writer.write(hdr + raw)
                await writer.drain()
        except (ConnectionResetError, BrokenPipeError, asyncio.IncompleteReadError, OSError):
            # Expected under mid-stream TCP RST chaos!
            pass
        finally:
            try:
                writer.close()
            except Exception:
                pass

    srv = await asyncio.start_server(handle, "127.0.0.1", 0, backlog=1024)
    port = srv.sockets[0].getsockname()[1]
    return srv, port


async def run_smoke_selftest(requests_n: int, concurrency: int, seed: int) -> int:
    print(f"[chaos-smoke] Phase 1: fault-detection & replay-seed verification against buggy mock...")
    bug_srv, bug_port = await start_mock_openai_server(
        inject_canary_leak_on_idx=0,
        inject_bad_json_on_idx=1,
    )
    try:
        with tempfile.TemporaryDirectory() as td:
            replay_file = Path(td) / "fault_replay.json"
            probe_specs = [
                build_request_spec(seed, 0, "mock-model", long_min_tokens=1024, long_max_tokens=2048, forced_workload="canary_isolation"),
                build_request_spec(seed, 1, "mock-model", long_min_tokens=1024, long_max_tokens=2048, forced_workload="micro_1tok"),
            ]
            # Force non-streaming on both so mock indexes 0 & 1 fire deterministically in serial order
            probe_specs[0].stream = False
            probe_specs[0].payload["stream"] = False
            probe_specs[1].stream = False
            probe_specs[1].payload["stream"] = False

            bug_sum = await run_chaos_suite(
                f"http://127.0.0.1:{bug_port}",
                "mock-model",
                probe_specs,
                seed=seed,
                concurrency=1,
                timeout_s=10.0,
                strict_canary_echo=True,
                failure_log_path=replay_file,
            )
            assert bug_sum["canary_leaks"] == 1, f"Canary detector failed to catch injected leak: {bug_sum}"
            assert bug_sum["failure_kinds"].get("malformed_response", 0) == 1, f"JSON validator failed: {bug_sum}"
            assert replay_file.exists(), "Replay seed file was not created!"
            replay_data = json.loads(replay_file.read_text(encoding="utf-8"))
            assert len(replay_data["failures"]) == 2
            print(
                f"  [PASS] Fault detector caught 1/1 canary leak + 1/1 malformed JSON and wrote replay seed "
                f"({len(replay_data['failures'])} cases)."
            )

            # Verify replay against a CLEAN mock passes 2/2!
            clean_srv_r, clean_port_r = await start_mock_openai_server()
            try:
                replay_specs = _load_replay_specs(replay_file, "mock-model")
                rep_sum = await run_chaos_suite(
                    f"http://127.0.0.1:{clean_port_r}",
                    "mock-model",
                    replay_specs,
                    seed=replay_data["seed"],
                    concurrency=2,
                    timeout_s=10.0,
                    strict_canary_echo=True,
                )
                assert rep_sum["failed"] == 0 and rep_sum["ok"] == 2, f"Replay failed on clean mock: {rep_sum}"
                print(f"  [PASS] Deterministic --replay-seed replayed 2/2 cases cleanly against clean server.")
            finally:
                clean_srv_r.close()
                await clean_srv_r.wait_closed()
    finally:
        bug_srv.close()
        await bug_srv.wait_closed()

    print(f"[chaos-smoke] Phase 2: {requests_n}-request adversarial chaos sweep (concurrency={concurrency}, seed={seed})...")
    srv, port = await start_mock_openai_server()
    try:
        specs = [
            build_request_spec(seed, i, "qwen4-35b-a3b", long_min_tokens=1024, long_max_tokens=4096)
            for i in range(requests_n)
        ]
        summary = await run_chaos_suite(
            f"http://127.0.0.1:{port}",
            "qwen4-35b-a3b",
            specs,
            seed=seed,
            concurrency=concurrency,
            timeout_s=15.0,
            strict_canary_echo=True,
        )
        print(json.dumps(summary, indent=2))
        if summary["failed"] != 0 or summary["canary_leaks"] != 0:
            print(f"[FAIL] smoke chaos failed: {summary}", file=sys.stderr)
            return 1
        assert len(summary["workloads"]) == len(_WORKLOAD_WEIGHTS), f"Not all 8 workloads exercised: {summary['workloads']}"
        assert summary["rst_injected"] >= 1, "Expected >=1 real TCP RST injection"
        print(
            f"[PASS] chaos_10k_torture --smoke PASSED: {summary['ok']}/{summary['total_requests']} OK, "
            f"{summary['rst_injected']} TCP RSTs survived, 0 canary leaks, {summary['rps']} req/s!"
        )
        return 0
    finally:
        srv.close()
        await srv.wait_closed()


def _load_replay_specs(replay_path: Path, model_override: str | None) -> list[RequestSpec]:
    doc = json.loads(replay_path.read_text(encoding="utf-8"))
    specs: list[RequestSpec] = []
    for f in doc.get("failures") or []:
        payload = dict(f.get("payload") or {})
        if model_override and "model" in payload:
            payload["model"] = model_override
        specs.append(
            RequestSpec(
                req_idx=int(f.get("req_idx", 0)),
                workload=str(f.get("workload", "replay")),
                stream=bool(f.get("stream", False)),
                my_nonce=str(f.get("my_nonce", "")),
                rst_after_bytes=0,
                payload=payload,
            )
        )
    return specs


def _raise_fd_limit() -> None:
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = min(16384, hard) if hard != resource.RLIM_INFINITY else 16384
        if soft < target:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    except Exception:
        pass


def main(argv: list[str] | None = None) -> int:
    _raise_fd_limit()
    ap = argparse.ArgumentParser(description="10,000-Client Adversarial Chaos Torture & KV-Isolation Harness")
    ap.add_argument("--url", default="http://127.0.0.1:18892", help="Target OpenAI-compatible base URL")
    ap.add_argument("--model", default="qwen4-35b-a3b", help="Model alias to target")
    ap.add_argument("--requests", type=int, default=10_000, help="Total requests (default 10000; 200 in --smoke)")
    ap.add_argument("--concurrency", type=int, default=128, help="Concurrent in-flight requests (64..512)")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed")
    ap.add_argument("--timeout", type=float, default=60.0, help="Per-request timeout in seconds")
    ap.add_argument("--long-min-tokens", type=int, default=4096, help="Min prompt tokens for long_4k_32k workload")
    ap.add_argument("--long-max-tokens", type=int, default=32768, help="Max prompt tokens for long_4k_32k workload")
    ap.add_argument("--api-key", default="", help="Optional Bearer token")
    ap.add_argument("--strict-canary-echo", action="store_true", help="Also fail if canary_isolation omits own nonce")
    ap.add_argument("--failure-log", default="", help="Path to write deterministic replay seed JSON on any failure")
    ap.add_argument("--replay-seed", default="", help="Replay failed cases from a previously saved replay seed JSON")
    ap.add_argument("--smoke", action="store_true", help="Run fast self-contained 200-req mock smoke + fault-injection verification")
    args = ap.parse_args(argv)

    if args.smoke:
        smoke_n = 200 if args.requests == 10_000 else args.requests
        smoke_conc = 64 if args.concurrency == 128 else args.concurrency
        return asyncio.run(run_smoke_selftest(smoke_n, smoke_conc, args.seed))

    if args.replay_seed:
        replay_path = Path(args.replay_seed)
        specs = _load_replay_specs(replay_path, args.model)
        seed = int(json.loads(replay_path.read_text(encoding="utf-8")).get("seed", args.seed))
    else:
        seed = args.seed
        specs = [
            build_request_spec(
                seed,
                i,
                args.model,
                long_min_tokens=args.long_min_tokens,
                long_max_tokens=args.long_max_tokens,
            )
            for i in range(args.requests)
        ]

    flog = Path(args.failure_log) if args.failure_log else Path(f"chaos_failures_seed{seed}.json")
    summary = asyncio.run(
        run_chaos_suite(
            args.url,
            args.model,
            specs,
            seed=seed,
            concurrency=args.concurrency,
            timeout_s=args.timeout,
            api_key=args.api_key,
            strict_canary_echo=args.strict_canary_echo,
            failure_log_path=flog,
        )
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
