#!/usr/bin/env python3
"""Integration & 640-concurrent-stream stress tests for Zero-Python Direct-SPLH mode
in `qwen4_m5_gateway` (AF_UNIX `--direct-splh-socket` & child pipe `--direct-splh-cmd`).

Zero external dependencies (pure Python 3.9+ stdlib).
Zero GPU usage — uses an in-process Protocol v17 mock SPLH engine.
"""

import argparse
import asyncio
import json
import os
import resource
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# =============================================================================
# Protocol v17 (`SPLH`) Pure-Python Wire Codec (matches splh_protocol.hpp)
# =============================================================================

SPLH_MAGIC = b"SPLH"
SPLH_VERSION = 17
HDR_STRUCT = struct.Struct("<4sHHQ")

FRAME_REQUEST = 0x0001
FRAME_CANCEL = 0x0002
FRAME_STATUS_REQUEST = 0x0004
FRAME_RELEASE_REQUEST = 0x0005
FRAME_STOP = 0x0006

FRAME_READY = 0x0100
FRAME_START = 0x0101
FRAME_TOKENS = 0x0102
FRAME_DONE = 0x0104
FRAME_ERROR = 0x0105
FRAME_WARMING = 0x010A

# Request fixed header: 118 bytes
REQ_FIXED = struct.Struct("<QBBQQIIIffIffffQIIIQQIIII")
assert REQ_FIXED.size == 118

READY_FIXED = struct.Struct("<IIBIII")
assert READY_FIXED.size == 21

START_FIXED = struct.Struct("<QIIIBBBI")
assert START_FIXED.size == 27

TOKENS_FIXED = struct.Struct("<QII")
assert TOKENS_FIXED.size == 16

DONE_FIXED = struct.Struct("<QBBIIQQQIIIII")
assert DONE_FIXED.size == 62

ERROR_FIXED = struct.Struct("<BBIQBIII")
assert ERROR_FIXED.size == 27


def pack_frame(ftype: int, payload: bytes) -> bytes:
    return HDR_STRUCT.pack(SPLH_MAGIC, SPLH_VERSION, ftype, len(payload)) + payload


def pack_ready(
    max_conc: int = 1024,
    max_ctx: int = 131072,
    vision: bool = False,
    vocab_size: int = 248077,
    mask_rows: int = 7753,
    stop_tokens: Tuple[int, ...] = (248044, 248046),
) -> bytes:
    payload = READY_FIXED.pack(
        max_conc, max_ctx, 1 if vision else 0, vocab_size, mask_rows, len(stop_tokens)
    ) + struct.pack(f"<{len(stop_tokens)}I", *stop_tokens)
    return pack_frame(FRAME_READY, payload)


def pack_start(req_id: int, lane: int = 0, matched_prompt_tokens: int = 0) -> bytes:
    payload = START_FIXED.pack(req_id, lane, matched_prompt_tokens, matched_prompt_tokens, 1, 0, 1, 0)
    return pack_frame(FRAME_START, payload)


def pack_tokens(req_id: int, seq_offset: int, tokens: List[int]) -> bytes:
    payload = TOKENS_FIXED.pack(req_id, seq_offset, len(tokens)) + struct.pack(f"<{len(tokens)}I", *tokens)
    return pack_frame(FRAME_TOKENS, payload)


def pack_done(
    req_id: int,
    prompt_tokens: int,
    completion_tokens: int,
    reason: int = 0,
) -> bytes:
    payload = DONE_FIXED.pack(
        req_id, reason, 0, prompt_tokens, completion_tokens, 500, 1000, 1500, 0, 0, 0, 0, 0
    )
    return pack_frame(FRAME_DONE, payload)


def pack_error(req_id: int, code: str, message: str, retryable: bool = False) -> bytes:
    cb = code.encode("utf-8")
    mb = message.encode("utf-8")
    payload = ERROR_FIXED.pack(1, 1 if retryable else 0, 0, req_id, 0, 0, len(cb), len(mb)) + cb + mb
    return pack_frame(FRAME_ERROR, payload)


def decode_request_payload(payload: bytes) -> dict:
    assert len(payload) >= REQ_FIXED.size, f"short request payload {len(payload)}"
    fields = REQ_FIXED.unpack_from(payload, 0)
    (
        req_id,
        priority,
        constraint,
        abs_dl,
        rem_dl,
        max_out,
        prompt_cnt,
        span_cnt,
        temperature,
        top_p,
        top_k,
        pres_pen,
        freq_pen,
        rep_pen,
        min_p,
        seed,
        score_cnt,
        gen_prompt_tokens,
        flags,
        salt_lo,
        salt_hi,
        tb_tokens,
        tb_end_cnt,
        tb_also_ends,
        head_tokens,
    ) = fields
    off = REQ_FIXED.size
    prompt_tokens = list(struct.unpack_from(f"<{prompt_cnt}I", payload, off))
    return {
        "request_id": req_id,
        "priority": priority,
        "constraint": constraint,
        "max_output_tokens": max_out,
        "prompt_tokens": prompt_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "seed": seed,
        "generation_prompt_tokens": gen_prompt_tokens,
        "flags": flags,
        "cache_salt_lo": salt_lo,
        "cache_salt_hi": salt_hi,
        "thinking_budget_tokens": tb_tokens,
        "thinking_end_count": tb_end_cnt,
        "thinking_also_ends": tb_also_ends,
        "head_tokens": head_tokens,
    }


# =============================================================================
# Synthetic Qwen4 Byte-Level BPE Tokenizer (100% self-contained, zero paths!)
# =============================================================================

def gpt2_bytes_to_unicode() -> Dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + list(range(ord("\xae"), ord("\xff") + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def build_synthetic_tokenizer(path: Path) -> dict:
    b2u = gpt2_bytes_to_unicode()
    vocab: Dict[str, int] = {}
    for b in range(256):
        vocab[b2u[b]] = b

    merges: List[str] = []
    next_id = 256

    def add_word(word_bytes: bytes) -> int:
        nonlocal next_id
        syms = [b2u[b] for b in word_bytes]
        while len(syms) > 1:
            a, b = syms[0], syms[1]
            ab = a + b
            if ab not in vocab:
                vocab[ab] = next_id
                next_id += 1
                merges.append(f"{a} {b}")
            syms = [ab] + syms[2:]
        return vocab[syms[0]]

    for w in (b"Hello", b" world", b"The", b" answer", b" is", b" verify", b" think", b" canary",
              b"assistant", b"user", b"system"):
        add_word(w)

    specials = [
        ("<|endoftext|>", next_id + 0),
        ("<|im_start|>", next_id + 1),
        ("<|im_end|>", next_id + 2),
        ("<tool_call>", next_id + 3),
        ("</tool_call>", next_id + 4),
        ("<think>", next_id + 5),
        ("</think>", next_id + 6),
    ]
    added_tokens = [
        {
            "id": tid,
            "content": tok,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        for tok, tid in specials
    ]

    tok_json = {
        "version": "1.0",
        "added_tokens": added_tokens,
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel"},
        "model": {
            "type": "BPE",
            "ignore_merges": True,
            "byte_fallback": False,
            "vocab": vocab,
            "merges": merges,
        },
    }
    path.write_text(json.dumps(tok_json), encoding="utf-8")
    return {tok: tid for tok, tid in specials}


def load_tokenizer_tables(path: Path) -> Tuple[Dict[int, bytes], Dict[str, int], Dict[int, int]]:
    """Minimal Python helper to decode prompt tokens & encode single-byte test outputs."""
    data = json.loads(path.read_text(encoding="utf-8"))
    b2u = gpt2_bytes_to_unicode()
    u2b = {u: bytes([b]) for b, u in b2u.items()}

    id_to_bytes: Dict[int, bytes] = {}
    byte_to_id: Dict[int, int] = {}
    for piece, tid in data["model"]["vocab"].items():
        raw = b"".join(u2b[ch] for ch in piece)
        id_to_bytes[tid] = raw
        if len(raw) == 1:
            byte_to_id[raw[0]] = tid

    special_ids: Dict[str, int] = {}
    for at in data.get("added_tokens", []):
        tid = at["id"]
        content = at["content"]
        id_to_bytes[tid] = content.encode("utf-8")
        special_ids[content] = tid
    return id_to_bytes, special_ids, byte_to_id


def bytes_to_token_ids(raw: bytes, byte_to_id: Dict[int, int]) -> List[int]:
    return [byte_to_id[b] for b in raw]


def decode_prompt_text(prompt_tokens: List[int], id_to_bytes: Dict[int, bytes]) -> str:
    return b"".join(id_to_bytes.get(tid, b"") for tid in prompt_tokens).decode("utf-8", errors="replace")


# =============================================================================
# Async Mock SPLH v17 AF_UNIX Engine Server
# =============================================================================

class MockSplhEngine:
    def __init__(self, sock_path: str, id_to_bytes: Dict[int, bytes], special_ids: Dict[str, int], byte_to_id: Dict[int, int]):
        self.sock_path = sock_path
        self.id_to_bytes = id_to_bytes
        self.special_ids = special_ids
        self.byte_to_id = byte_to_id
        self.received_requests: Dict[int, dict] = {}
        self.cancelled_ids: Dict[int, float] = {}
        self.active_tasks: Dict[int, asyncio.Task] = {}
        self.server: Optional[asyncio.AbstractServer] = None
        self.writer: Optional[asyncio.StreamWriter] = None
        self.write_lock = asyncio.Lock()

    async def _send(self, writer: asyncio.StreamWriter, data: bytes) -> None:
        async with self.write_lock:
            writer.write(data)
            await writer.drain()

    def _toks(self, s: str) -> List[int]:
        return bytes_to_token_ids(s.encode("utf-8"), self.byte_to_id)

    async def start(self) -> None:
        if os.path.exists(self.sock_path):
            os.unlink(self.sock_path)
        self.server = await asyncio.start_unix_server(self._handle_conn, path=self.sock_path)

    async def stop(self) -> None:
        for t in list(self.active_tasks.values()):
            t.cancel()
        if self.writer is not None:
            self.writer.close()
            try:
                await self.writer.wait_closed()
            except Exception:
                pass
            self.writer = None
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()
        if os.path.exists(self.sock_path):
            os.unlink(self.sock_path)

    async def _handle_conn(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.writer = writer
        stop_toks = (self.special_ids["<|endoftext|>"], self.special_ids["<|im_end|>"])
        await self._send(writer, pack_ready(max_conc=1024, max_ctx=131072, vocab_size=len(self.id_to_bytes), stop_tokens=stop_toks))

        try:
            while True:
                hdr = await reader.readexactly(HDR_STRUCT.size)
                magic, ver, ftype, plen = HDR_STRUCT.unpack(hdr)
                assert magic == SPLH_MAGIC and ver == SPLH_VERSION, f"bad header {magic!r} v{ver}"
                payload = await reader.readexactly(plen) if plen else b""
                if ftype == FRAME_REQUEST:
                    req = decode_request_payload(payload)
                    rid = req["request_id"]
                    self.received_requests[rid] = req
                    task = asyncio.create_task(self._serve_request(rid, req, writer))
                    self.active_tasks[rid] = task
                elif ftype == FRAME_CANCEL or ftype == FRAME_STOP:
                    (rid,) = struct.unpack("<Q", payload)
                    self.cancelled_ids[rid] = time.monotonic()
                    task = self.active_tasks.pop(rid, None)
                    if task is not None:
                        task.cancel()
        except (asyncio.IncompleteReadError, ConnectionResetError, BrokenPipeError):
            pass

    async def _serve_request(self, rid: int, req: dict, writer: asyncio.StreamWriter) -> None:
        try:
            prompt_text = decode_prompt_text(req["prompt_tokens"], self.id_to_bytes)
            think_end = self.special_ids["</think>"]
            im_end = self.special_ids["<|im_end|>"]
            pt_len = len(req["prompt_tokens"])

            if "SLOW_CANCEL_TEST" in prompt_text:
                first_toks = self._toks("step0 ")
                await self._send(writer, pack_start(rid, lane=0, matched_prompt_tokens=4) + pack_tokens(rid, 0, first_toks))
                seq = len(first_toks)
                for step in range(1, 60):
                    await asyncio.sleep(0.015)
                    chunk = self._toks(f"s{step} ")
                    await self._send(writer, pack_tokens(rid, seq, chunk))
                    seq += len(chunk)
                await self._send(writer, pack_done(rid, pt_len, seq, reason=0))
                return

            if "TRIGGER_SPLH_ERROR" in prompt_text:
                await self._send(writer, pack_error(rid, "context_exceeded", "mock context limit reached", retryable=False))
                return

            if "CANARY:" in prompt_text:
                # Extract unique canary token for 640-stream cross-contamination check!
                marker = prompt_text.split("CANARY:", 1)[1].split()[0].split("<|im_end|>")[0]
                t_rc = self._toks(f"chk:{marker}")
                t_ans_head = self._toks(f"OK-{marker}-")
                t_piece = self._toks("x")
                t_ans_tail = self._toks("-DONE")
                parts = [pack_start(rid, lane=rid % 64, matched_prompt_tokens=8)]
                seq = 0
                # Stream 16 separate Tokens frames per client (think + </think> + 13 answer frames + im_end)
                parts.append(pack_tokens(rid, seq, t_rc))
                seq += len(t_rc)
                parts.append(pack_tokens(rid, seq, [think_end]))
                seq += 1
                parts.append(pack_tokens(rid, seq, t_ans_head))
                seq += len(t_ans_head)
                for _ in range(12):
                    parts.append(pack_tokens(rid, seq, t_piece))
                    seq += len(t_piece)
                parts.append(pack_tokens(rid, seq, t_ans_tail + [im_end]))
                seq += len(t_ans_tail) + 1
                parts.append(pack_done(rid, pt_len, seq, reason=0))
                await self._send(writer, b"".join(parts))
                return

            if "CHAOS_ABORT:" in prompt_text:
                first = self._toks("abort0 ")
                await self._send(writer, pack_start(rid, lane=rid % 64, matched_prompt_tokens=4) + pack_tokens(rid, 0, first))
                seq = len(first)
                for step in range(1, 50):
                    await asyncio.sleep(0.01)
                    ch = self._toks(f"a{step} ")
                    await self._send(writer, pack_tokens(rid, seq, ch))
                    seq += len(ch)
                await self._send(writer, pack_done(rid, pt_len, seq, reason=0))
                return

            if "EFFORT_OFF_TEST" in prompt_text:
                # Prompt already ends with <think></think>
                ans = self._toks("Direct answer 42.")
                await self._send(
                    writer,
                    pack_start(rid, lane=0, matched_prompt_tokens=6)
                    + pack_tokens(rid, 0, ans + [im_end])
                    + pack_done(rid, pt_len, len(ans) + 1, reason=0),
                )
                return

            if "RAW_COMPLETION_TEST" in prompt_text:
                out = self._toks("completed-text-ok")
                await self._send(
                    writer,
                    pack_start(rid, lane=0, matched_prompt_tokens=2)
                    + pack_tokens(rid, 0, out + [im_end])
                    + pack_done(rid, pt_len, len(out) + 1, reason=0),
                )
                return

            # Default: <think> reasoning -> </think> -> split 4-byte UTF-8 emoji 🚀 across two frames -> answer!
            rc_toks = self._toks("Let me verify 2+2.")
            emoji_bytes = "🚀".encode("utf-8")  # 4 bytes: F0 9F 9A 80
            emoji_part1 = bytes_to_token_ids(emoji_bytes[:2], self.byte_to_id)
            emoji_part2 = bytes_to_token_ids(emoji_bytes[2:], self.byte_to_id)
            ans_toks = self._toks(" The answer is 4!")

            seq = 0
            await self._send(writer, pack_start(rid, lane=0, matched_prompt_tokens=12) + pack_tokens(rid, seq, rc_toks))
            seq += len(rc_toks)
            await self._send(writer, pack_tokens(rid, seq, [think_end] + emoji_part1))
            seq += 1 + len(emoji_part1)
            await self._send(
                writer,
                pack_tokens(rid, seq, emoji_part2 + ans_toks + [im_end])
                + pack_done(rid, pt_len, seq + len(emoji_part2) + len(ans_toks) + 1, reason=0),
            )
        except asyncio.CancelledError:
            pass
        finally:
            self.active_tasks.pop(rid, None)


# =============================================================================
# Mock Child Process Mode (`--direct-splh-cmd`) over STDIN / STDOUT
# =============================================================================

def run_mock_child(tokenizer_path: str) -> None:
    id_to_bytes, special_ids, byte_to_id = load_tokenizer_tables(Path(tokenizer_path))
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer

    stop_toks = (special_ids["<|endoftext|>"], special_ids["<|im_end|>"])
    stdout.write(pack_ready(max_conc=64, max_ctx=32768, vocab_size=len(id_to_bytes), stop_tokens=stop_toks))
    stdout.flush()

    think_end = special_ids["</think>"]
    im_end = special_ids["<|im_end|>"]

    while True:
        hdr = stdin.read(HDR_STRUCT.size)
        if not hdr or len(hdr) < HDR_STRUCT.size:
            break
        magic, ver, ftype, plen = HDR_STRUCT.unpack(hdr)
        if magic != SPLH_MAGIC or ver != SPLH_VERSION:
            break
        payload = stdin.read(plen) if plen else b""
        if ftype == FRAME_REQUEST:
            req = decode_request_payload(payload)
            rid = req["request_id"]
            pt = len(req["prompt_tokens"])
            rc = bytes_to_token_ids(b"child-thought", byte_to_id)
            ans = bytes_to_token_ids(b"child-ok!", byte_to_id)
            stdout.write(pack_start(rid, lane=0, matched_prompt_tokens=3))
            stdout.write(pack_tokens(rid, 0, rc + [think_end] + ans + [im_end]))
            stdout.write(pack_done(rid, pt, len(rc) + 1 + len(ans) + 1, reason=0))
            stdout.flush()


# =============================================================================
# Mock Python Fallback HTTP Server (`--fallback-py-url`)
# =============================================================================

class FallbackStats:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.hits: List[Tuple[str, dict]] = []


def start_mock_fallback_server() -> Tuple[ThreadingHTTPServer, int, FallbackStats]:
    stats = FallbackStats()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            cl = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(cl) if cl else b"{}"
            body = json.loads(raw.decode("utf-8"))
            with stats.lock:
                stats.hits.append((self.path, body))
            resp = json.dumps({
                "id": "fallback-py-1",
                "object": "chat.completion",
                "model": body.get("model", "fallback"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "HANDLED_BY_FALLBACK_PY"}, "finish_reason": "stop"}],
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, port, stats


# =============================================================================
# HTTP / SSE Client Helpers
# =============================================================================

def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def async_http_json(port: int, method: str, path: str, body: Optional[dict] = None) -> Tuple[int, dict]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    payload = json.dumps(body).encode("utf-8") if body is not None else b""
    hdr_lines = [
        f"{method} {path} HTTP/1.1",
        f"Host: 127.0.0.1:{port}",
        "Connection: close",
    ]
    if body is not None:
        hdr_lines.append("Content-Type: application/json")
        hdr_lines.append(f"Content-Length: {len(payload)}")
    req = ("\r\n".join(hdr_lines) + "\r\n\r\n").encode("ascii") + payload
    writer.write(req)
    await writer.drain()

    hdr_bytes = await reader.readuntil(b"\r\n\r\n")
    lines = hdr_bytes.decode("ascii", errors="replace").split("\r\n")
    status = int(lines[0].split(" ")[1])
    cl = None
    chunked = False
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            kl = k.strip().lower()
            if kl == "content-length":
                cl = int(v.strip())
            elif kl == "transfer-encoding" and "chunked" in v.lower():
                chunked = True
    if chunked:
        buf = bytearray()
        while True:
            sz_line = await reader.readline()
            if not sz_line:
                break
            sz = int(sz_line.strip().split(b";", 1)[0], 16)
            if sz == 0:
                await reader.readline()
                break
            buf.extend(await reader.readexactly(sz))
            await reader.readexactly(2)
        raw = bytes(buf)
    elif cl is not None:
        raw = await reader.readexactly(cl)
    else:
        raw = await reader.read()

    writer.close()
    try:
        await writer.wait_closed()
    except Exception:
        pass
    return status, json.loads(raw.decode("utf-8"))


async def async_sse_request(port: int, path: str, body: dict) -> dict:
    """Async HTTP/1.1 chunked SSE client collecting all parsed events + TTFB."""
    t0 = time.monotonic()
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    payload = json.dumps(body).encode("utf-8")
    req = (
        f"POST {path} HTTP/1.1\r\n"
        f"Host: 127.0.0.1:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(payload)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("ascii") + payload
    writer.write(req)
    await writer.drain()

    hdr_bytes = await reader.readuntil(b"\r\n\r\n")
    status_line = hdr_bytes.split(b"\r\n", 1)[0].decode("ascii")
    status = int(status_line.split(" ")[1])
    assert status == 200, f"expected 200, got {status_line}"

    # Read chunked transfer encoding cleanly
    buf = bytearray()
    ttfb_ms: Optional[float] = None
    while True:
        size_line = await reader.readline()
        if not size_line:
            break
        chunk_size = int(size_line.strip().split(b";", 1)[0], 16)
        if chunk_size == 0:
            await reader.readline()
            break
        data = await reader.readexactly(chunk_size)
        await reader.readexactly(2)  # \r\n
        if ttfb_ms is None:
            ttfb_ms = (time.monotonic() - t0) * 1000.0
        buf.extend(data)

    writer.close()
    try:
        await writer.wait_closed()
    except Exception:
        pass

    text = buf.decode("utf-8")
    events = []
    saw_done = False
    for block in text.split("\n\n"):
        line = block.strip()
        if not line:
            continue
        assert line.startswith("data: "), f"unexpected SSE line: {line!r}"
        data_str = line[6:]
        if data_str == "[DONE]":
            saw_done = True
            continue
        events.append(json.loads(data_str))

    return {
        "status": status,
        "events": events,
        "saw_done": saw_done,
        "ttfb_ms": ttfb_ms or 0.0,
        "elapsed_ms": (time.monotonic() - t0) * 1000.0,
    }


async def wait_gateway_ready(
    port: int,
    require_splh_ready: bool = True,
    timeout: float = 10.0,
    expected_splh_backends: int = 1,
) -> dict:
    deadline = time.monotonic() + timeout
    last_err = None
    while time.monotonic() < deadline:
        try:
            code, h = await async_http_json(port, "GET", "/health")
            if code == 200 and (
                not require_splh_ready
                or (h.get("direct_splh_ready") and h.get("direct_splh_ready_backends", 0) >= expected_splh_backends)
            ):
                return h
        except Exception as exc:
            last_err = exc
        await asyncio.sleep(0.02)
    raise RuntimeError(f"gateway on port {port} did not become ready: {last_err}")


def percentile(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    sv = sorted(vals)
    idx = min(len(sv) - 1, int(p * (len(sv) - 1)))
    return sv[idx]


# =============================================================================
# Main Test Suite
# =============================================================================

async def run_all_tests(tokenizer_override: Optional[str]) -> None:
    repo_dir = Path(__file__).resolve().parent
    gw_bin = repo_dir / "qwen4_m5_gateway"
    assert gw_bin.exists(), f"missing binary {gw_bin}; run `make all` first"

    with tempfile.TemporaryDirectory(prefix="splh_gw_test_") as td:
        tmp = Path(td)
        if tokenizer_override:
            tok_path = Path(tokenizer_override)
            tok_label = f"real ({tok_path.name})"
        else:
            tok_path = tmp / "tokenizer.json"
            build_synthetic_tokenizer(tok_path)
            tok_label = "synthetic"

        id_to_bytes, special_ids, byte_to_id = load_tokenizer_tables(tok_path)
        sock_path = str(tmp / "mock_splh.sock")

        engine = MockSplhEngine(sock_path, id_to_bytes, special_ids, byte_to_id)
        await engine.start()

        fb_srv, fb_port, fb_stats = start_mock_fallback_server()
        gw_port = pick_free_port()

        gw_proc = subprocess.Popen(
            [
                str(gw_bin),
                "--host", "127.0.0.1",
                "--port", str(gw_port),
                "--direct-splh-socket", sock_path,
                "--tokenizer", str(tok_path),
                "--model-id", "qwen4-35b-a3b-direct",
                "--fallback-py-url", f"http://127.0.0.1:{fb_port}",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        try:
            print(f"Running Zero-Python Direct-SPLH gateway tests (10/10, tokenizer={tok_label})...")

            # ------------------------------------------------------------------
            # Test 1: /health, /v1/models, /metrics
            # ------------------------------------------------------------------
            health = await wait_gateway_ready(gw_port, require_splh_ready=True)
            assert health["direct_splh_enabled"] is True
            assert health["direct_splh_ready"] is True
            assert health["fallback_py_enabled"] is True

            code, models = await async_http_json(gw_port, "GET", "/v1/models")
            assert code == 200
            assert models["data"][0]["id"] == "qwen4-35b-a3b-direct"
            assert models["data"][0]["owned_by"] == "direct_splh"

            code, metrics = await async_http_json(gw_port, "GET", "/metrics")
            assert code == 200 and metrics["direct_splh_ready"] is True
            print(f"  [PASS] test_1_health_models_metrics (RSS={metrics['rss_mib']:.2f} MiB, vocab={len(id_to_bytes)})")

            # ------------------------------------------------------------------
            # Test 2: Streaming <think>...</think> split + split 4-byte UTF-8 emoji + usage
            # ------------------------------------------------------------------
            res = await async_sse_request(
                gw_port,
                "/v1/chat/completions",
                {
                    "model": "qwen4-35b-a3b-direct",
                    "messages": [{"role": "user", "content": "What is 2+2?"}],
                    "stream": True,
                    "temperature": 0.6,
                    "top_p": 0.95,
                    "seed": 42,
                    "cache_salt": "tenant-alpha",
                    "thinking_token_budget": 128,
                    "max_tokens": 512,
                },
            )
            assert res["saw_done"] is True
            rc_parts, ct_parts = [], []
            saw_role = False
            final_usage = None
            final_reason = None
            for ev in res["events"]:
                ch = ev["choices"][0]
                d = ch["delta"]
                if d.get("role") == "assistant":
                    saw_role = True
                if "reasoning_content" in d:
                    rc_parts.append(d["reasoning_content"])
                if "content" in d:
                    ct_parts.append(d["content"])
                if ch.get("finish_reason") is not None:
                    final_reason = ch["finish_reason"]
                if "usage" in ev:
                    final_usage = ev["usage"]

            rc_full = "".join(rc_parts)
            ct_full = "".join(ct_parts)
            assert saw_role, "missing assistant role on first SSE delta"
            assert rc_full == "Let me verify 2+2.", f"unexpected reasoning: {rc_full!r}"
            assert ct_full == "🚀 The answer is 4!", f"unexpected content (split UTF-8): {ct_full!r}"
            assert final_reason == "stop"
            assert final_usage is not None
            assert final_usage["prompt_tokens_details"]["cached_tokens"] == 12
            assert final_usage["completion_tokens_details"]["reasoning_tokens"] > 0
            assert final_usage["total_tokens"] == final_usage["prompt_tokens"] + final_usage["completion_tokens"]

            # Verify decoded SPLH Request wire fields!
            req1 = engine.received_requests[1]
            assert abs(req1["temperature"] - 0.6) < 1e-4
            assert abs(req1["top_p"] - 0.95) < 1e-4
            assert req1["seed"] == 42
            assert req1["cache_salt_lo"] != 0 and req1["cache_salt_hi"] != 0
            assert req1["generation_prompt_tokens"] == 4
            assert req1["thinking_budget_tokens"] == 128
            assert req1["thinking_end_count"] == 1
            assert req1["thinking_also_ends"] == special_ids["</think>"]
            print(
                f"  [PASS] test_2_streaming_think_split_and_utf8_emoji "
                f"(rc={rc_full!r}, content={ct_full!r}, cached={final_usage['prompt_tokens_details']['cached_tokens']}, "
                f"ttfb={res['ttfb_ms']:.2f}ms)"
            )

            # ------------------------------------------------------------------
            # Test 3: Non-streaming chat + streaming & non-streaming /v1/completions + SPLH Error
            # ------------------------------------------------------------------
            code, chat_ns = await async_http_json(
                gw_port,
                "POST",
                "/v1/chat/completions",
                {"model": "qwen4-35b-a3b-direct", "messages": [{"role": "user", "content": "Hi"}], "stream": False},
            )
            assert code == 200
            msg = chat_ns["choices"][0]["message"]
            assert msg["reasoning_content"] == "Let me verify 2+2."
            assert msg["content"] == "🚀 The answer is 4!"
            assert chat_ns["usage"]["prompt_tokens_details"]["cached_tokens"] == 12

            code, comp_ns = await async_http_json(
                gw_port,
                "POST",
                "/v1/completions",
                {"model": "qwen4-35b-a3b-direct", "prompt": "RAW_COMPLETION_TEST", "stream": False},
            )
            assert code == 200
            assert comp_ns["object"] == "text_completion"
            assert comp_ns["choices"][0]["text"] == "completed-text-ok"

            comp_s = await async_sse_request(
                gw_port,
                "/v1/completions",
                {"model": "qwen4-35b-a3b-direct", "prompt": "RAW_COMPLETION_TEST", "stream": True},
            )
            assert comp_s["saw_done"] is True
            assert "".join(e["choices"][0]["text"] for e in comp_s["events"]) == "completed-text-ok"

            code, err_resp = await async_http_json(
                gw_port,
                "POST",
                "/v1/chat/completions",
                {"model": "qwen4-35b-a3b-direct", "messages": [{"role": "user", "content": "TRIGGER_SPLH_ERROR"}]},
            )
            assert code == 400 and err_resp["error"]["code"] == "context_exceeded"
            print("  [PASS] test_3_non_streaming_chat_completions_and_error (chat+completions+SPLH error 400 OK)")

            # ------------------------------------------------------------------
            # Test 4: effort=off / enable_thinking=false
            # ------------------------------------------------------------------
            res_off = await async_sse_request(
                gw_port,
                "/v1/chat/completions",
                {
                    "model": "qwen4-35b-a3b-direct",
                    "messages": [{"role": "user", "content": "EFFORT_OFF_TEST"}],
                    "enable_thinking": False,
                    "stream": True,
                },
            )
            assert res_off["saw_done"] is True
            rc_off = "".join(e["choices"][0]["delta"].get("reasoning_content", "") for e in res_off["events"])
            ct_off = "".join(e["choices"][0]["delta"].get("content", "") for e in res_off["events"])
            assert rc_off == "", f"expected empty reasoning for effort=off, got {rc_off!r}"
            assert ct_off == "Direct answer 42.", f"unexpected content: {ct_off!r}"
            # Verify prompt ended with <think></think> (5 generation prompt tokens)
            last_rid = max(engine.received_requests.keys())
            assert engine.received_requests[last_rid]["generation_prompt_tokens"] == 5
            print("  [PASS] test_4_effort_off_no_thinking (gen_prompt_tokens=5, reasoning=0, content='Direct answer 42.')")

            # ------------------------------------------------------------------
            # Test 5: Mid-stream client disconnect (TCP RST + TCP FIN) -> instant SPLH Cancel!
            # ------------------------------------------------------------------
            async def run_abort_client(use_rst: bool) -> Tuple[int, float]:
                pre_ids = set(engine.received_requests.keys())
                reader, writer = await asyncio.open_connection("127.0.0.1", gw_port)
                body = json.dumps({
                    "model": "qwen4-35b-a3b-direct",
                    "messages": [{"role": "user", "content": "SLOW_CANCEL_TEST"}],
                    "stream": True,
                }).encode("utf-8")
                req_bytes = (
                    f"POST /v1/chat/completions HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{gw_port}\r\n"
                    f"Content-Type: application/json\r\n"
                    f"Content-Length: {len(body)}\r\n"
                    f"Connection: close\r\n\r\n"
                ).encode("ascii") + body
                writer.write(req_bytes)
                await writer.drain()
                # Wait until first SSE chunk arrives so stream is actively running
                await reader.readuntil(b"\r\n\r\n")
                first_chunk = await reader.read(256)
                assert b"step0" in first_chunk, f"expected step0 in first chunk: {first_chunk!r}"
                new_ids = set(engine.received_requests.keys()) - pre_ids
                assert len(new_ids) == 1
                rid = next(iter(new_ids))

                t_disc = time.monotonic()
                if use_rst:
                    raw_sock = writer.get_extra_info("socket")
                    raw_sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                writer.close()

                # Wait for SPLH Cancel to arrive at mock engine
                deadline = time.monotonic() + 2.0
                while rid not in engine.cancelled_ids and time.monotonic() < deadline:
                    await asyncio.sleep(0.001)
                assert rid in engine.cancelled_ids, f"SPLH Cancel never arrived for req_id={rid} (rst={use_rst})"
                cancel_ms = (engine.cancelled_ids[rid] - t_disc) * 1000.0
                return rid, cancel_ms

            rid_rst, rst_ms = await run_abort_client(use_rst=True)
            rid_fin, fin_ms = await run_abort_client(use_rst=False)
            await asyncio.sleep(0.02)
            _, m5 = await async_http_json(gw_port, "GET", "/metrics")
            assert m5["direct_splh_cancels"] >= 2, f"expected >=2 cancels, got {m5['direct_splh_cancels']}"
            assert m5["direct_splh_inflight"] == 0, f"expected 0 inflight, got {m5['direct_splh_inflight']}"
            assert rst_ms < 50.0 and fin_ms < 50.0, f"cancel too slow: rst={rst_ms:.2f}ms fin={fin_ms:.2f}ms"
            print(
                f"  [PASS] test_5_midstream_disconnect_instant_cancel "
                f"(RST req#{rid_rst} cancel={rst_ms:.2f}ms, FIN req#{rid_fin} cancel={fin_ms:.2f}ms, inflight=0)"
            )

            # ------------------------------------------------------------------
            # Test 6: --fallback-py-url delegation for tools/schema/images/-r5/-auto//v1/messages
            # ------------------------------------------------------------------
            _, m_before = await async_http_json(gw_port, "GET", "/metrics")
            splh_before = m_before["direct_splh_requests"]
            fb_before = len(fb_stats.hits)

            # Empty tools: [] must stay on direct-SPLH!
            code, empty_tools_resp = await async_http_json(
                gw_port,
                "POST",
                "/v1/chat/completions",
                {
                    "model": "qwen4-35b-a3b-direct",
                    "messages": [{"role": "user", "content": "Hi"}],
                    "tools": [],
                    "stream": False,
                },
            )
            assert code == 200 and empty_tools_resp["choices"][0]["message"]["content"] == "🚀 The answer is 4!"

            fallback_cases = [
                ("/v1/chat/completions", {
                    "model": "qwen4-35b-a3b-direct",
                    "messages": [{"role": "user", "content": "call weather"}],
                    "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
                }),
                ("/v1/chat/completions", {
                    "model": "qwen4-35b-a3b-direct",
                    "messages": [{"role": "user", "content": "json"}],
                    "response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": {"type": "object"}}},
                }),
                ("/v1/chat/completions", {
                    "model": "qwen4-35b-a3b-direct",
                    "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}],
                }),
                ("/v1/chat/completions", {
                    "model": "qwen4-35b-a3b-r5",
                    "messages": [{"role": "user", "content": "solve hard problem"}],
                }),
                ("/v1/chat/completions", {
                    "model": "qwen4-35b-a3b-auto",
                    "messages": [{"role": "user", "content": "auto route"}],
                }),
                ("/v1/messages", {
                    "model": "qwen4-35b-a3b-direct",
                    "messages": [{"role": "user", "content": "anthropic msg"}],
                }),
            ]
            for ep, payload in fallback_cases:
                code, resp = await async_http_json(gw_port, "POST", ep, payload)
                assert code == 200, f"fallback failed for {ep}: {code}"
                assert resp["choices"][0]["message"]["content"] == "HANDLED_BY_FALLBACK_PY"

            _, m_after = await async_http_json(gw_port, "GET", "/metrics")
            assert m_after["direct_splh_requests"] == splh_before + 1  # only tools=[] hit direct SPLH
            assert len(fb_stats.hits) == fb_before + len(fallback_cases)
            print(
                f"  [PASS] test_6_fallback_py_delegation "
                f"(tools=[] -> direct-SPLH, {len(fallback_cases)}/{len(fallback_cases)} tools/schema/image/-r5/-auto//v1/messages -> fallback_py)"
            )

            # ------------------------------------------------------------------
            # Test 7: --direct-splh-cmd child process stdin/stdout pipe mode
            # ------------------------------------------------------------------
            child_port = pick_free_port()
            child_cmd = f'"{sys.executable}" "{Path(__file__).resolve()}" --mock-child "{tok_path}"'
            child_gw = subprocess.Popen(
                [
                    str(gw_bin),
                    "--host", "127.0.0.1",
                    "--port", str(child_port),
                    "--direct-splh-cmd", child_cmd,
                    "--tokenizer", str(tok_path),
                    "--model-id", "qwen4-child-native",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            try:
                await wait_gateway_ready(child_port, require_splh_ready=True)
                cres = await async_sse_request(
                    child_port,
                    "/v1/chat/completions",
                    {"model": "qwen4-child-native", "messages": [{"role": "user", "content": "ping child"}], "stream": True},
                )
                assert cres["saw_done"] is True
                c_rc = "".join(e["choices"][0]["delta"].get("reasoning_content", "") for e in cres["events"])
                c_ct = "".join(e["choices"][0]["delta"].get("content", "") for e in cres["events"])
                assert c_rc == "child-thought" and c_ct == "child-ok!", f"bad child output rc={c_rc!r} ct={c_ct!r}"
                print("  [PASS] test_7_direct_splh_cmd_child_mode (stdin/stdout pipe to serve-native child OK)")
            finally:
                child_gw.terminate()
                child_gw.wait(timeout=5)

            # ------------------------------------------------------------------
            # Test 8: 640-Concurrent Direct-SPLH Streaming SSE Stress + Canary Integrity
            # ------------------------------------------------------------------
            N_CONC = 640
            _, m_pre640 = await async_http_json(gw_port, "GET", "/metrics")
            toks_pre = m_pre640["direct_splh_tokens"]
            sse_pre = m_pre640["sse_chunks_total"]

            async def one_canary_stream(i: int) -> Tuple[bool, float, int]:
                canary = f"C{i:04d}X{(i * 7919) % 9973:04d}"
                r = await async_sse_request(
                    gw_port,
                    "/v1/chat/completions",
                    {
                        "model": "qwen4-35b-a3b-direct",
                        "messages": [{"role": "user", "content": f"Verify CANARY:{canary}"}],
                        "stream": True,
                    },
                )
                rc = "".join(e["choices"][0]["delta"].get("reasoning_content", "") for e in r["events"])
                ct = "".join(e["choices"][0]["delta"].get("content", "") for e in r["events"])
                ok = (
                    r["saw_done"]
                    and rc == f"chk:{canary}"
                    and ct == f"OK-{canary}-" + ("x" * 12) + "-DONE"
                )
                if not ok:
                    raise AssertionError(f"stream {i} mismatch: rc={rc!r} ct={ct!r} canary={canary}")
                return True, r["ttfb_ms"], len(r["events"])

            t_start = time.monotonic()
            results = await asyncio.gather(*(one_canary_stream(i) for i in range(N_CONC)))
            wall_s = time.monotonic() - t_start

            assert len(results) == N_CONC and all(r[0] for r in results)
            ttfbs = [r[1] for r in results]
            _, m_post640 = await async_http_json(gw_port, "GET", "/metrics")
            toks_delta = m_post640["direct_splh_tokens"] - toks_pre
            sse_delta = m_post640["sse_chunks_total"] - sse_pre
            assert m_post640["direct_splh_inflight"] == 0
            assert m_post640["active_streams"] == 0

            print(
                f"  [PASS] test_8_640_concurrent_direct_splh_sse_stress: {N_CONC}/{N_CONC} OK (0 errors, 0 canary leaks), "
                f"{toks_delta:,} tokens & {sse_delta:,} SSE chunks in {wall_s:.3f}s = "
                f"{toks_delta / wall_s:,.1f} tok/s, {sse_delta / wall_s:,.1f} SSE/s, "
                f"TTFB p50={percentile(ttfbs, 0.50):.2f}ms p95={percentile(ttfbs, 0.95):.2f}ms p99={percentile(ttfbs, 0.99):.2f}ms, "
                f"peak_streams={m_post640['peak_streams']}, RSS={m_post640['rss_mib']:.2f} MiB"
            )

            # ------------------------------------------------------------------
            # Test 9: Mixed 640-stream chaos (512 completions + 128 mid-stream RST/FIN aborts)
            # ------------------------------------------------------------------
            cancels_pre = len(engine.cancelled_ids)
            gw_cancels_pre = m_post640["direct_splh_cancels"]

            async def one_chaos_abort(i: int) -> bool:
                reader, writer = await asyncio.open_connection("127.0.0.1", gw_port)
                body = json.dumps({
                    "model": "qwen4-35b-a3b-direct",
                    "messages": [{"role": "user", "content": f"CHAOS_ABORT:{i}"}],
                    "stream": True,
                }).encode("utf-8")
                req_bytes = (
                    f"POST /v1/chat/completions HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{gw_port}\r\n"
                    f"Content-Type: application/json\r\n"
                    f"Content-Length: {len(body)}\r\n"
                    f"Connection: close\r\n\r\n"
                ).encode("ascii") + body
                writer.write(req_bytes)
                await writer.drain()
                await reader.readuntil(b"\r\n\r\n")
                chunk = await reader.read(256)
                assert b"abort0" in chunk
                if i % 2 == 0:
                    raw_sock = writer.get_extra_info("socket")
                    raw_sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                writer.close()
                return True

            tasks_mix = [one_canary_stream(1000 + i) for i in range(512)] + [one_chaos_abort(i) for i in range(128)]
            t_mix0 = time.monotonic()
            mix_res = await asyncio.gather(*tasks_mix)
            mix_wall = time.monotonic() - t_mix0
            assert len(mix_res) == 640

            deadline = time.monotonic() + 3.0
            while len(engine.cancelled_ids) < cancels_pre + 128 and time.monotonic() < deadline:
                await asyncio.sleep(0.005)

            _, m_mix = await async_http_json(gw_port, "GET", "/metrics")
            new_engine_cancels = len(engine.cancelled_ids) - cancels_pre
            new_gw_cancels = m_mix["direct_splh_cancels"] - gw_cancels_pre
            assert new_engine_cancels == 128, f"expected 128 engine cancels, got {new_engine_cancels}"
            assert new_gw_cancels == 128, f"expected 128 gateway cancels, got {new_gw_cancels}"
            assert m_mix["direct_splh_inflight"] == 0, f"expected 0 inflight, got {m_mix['direct_splh_inflight']}"
            assert m_mix["active_streams"] == 0, f"expected 0 active_streams, got {m_mix['active_streams']}"
            print(
                f"  [PASS] test_9_mixed_640_chaos_512_ok_128_aborts "
                f"(512/512 canary OK + 128/128 RST/FIN SPLH Cancels verified in {mix_wall:.3f}s, inflight=0, RSS={m_mix['rss_mib']:.2f} MiB)"
            )

            # ------------------------------------------------------------------
            # Test 10: DP=2 Multi-Instance Direct-SPLH (Prefix Affinity + 320/320 Spillover + Exact-Backend Cancel)
            # ------------------------------------------------------------------
            sock0 = str(tmp / "dp2_splh_0.sock")
            sock1 = str(tmp / "dp2_splh_1.sock")
            eng0 = MockSplhEngine(sock0, id_to_bytes, special_ids, byte_to_id)
            eng1 = MockSplhEngine(sock1, id_to_bytes, special_ids, byte_to_id)
            await eng0.start()
            await eng1.start()
            dp2_port = pick_free_port()
            dp2_gw = subprocess.Popen(
                [
                    str(gw_bin),
                    "--host", "127.0.0.1",
                    "--port", str(dp2_port),
                    "--direct-splh-socket", f"{sock0},{sock1}",
                    "--tokenizer", str(tok_path),
                    "--model-id", "qwen4-35b-a3b-dp2",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            try:
                h_dp2 = await wait_gateway_ready(dp2_port, require_splh_ready=True, expected_splh_backends=2)
                assert h_dp2["direct_splh_backends"] == 2
                assert h_dp2["direct_splh_ready_backends"] == 2

                # 10a) Prefix-hash affinity: 6 sequential identical prompts stick 100% to 1 backend!
                for _ in range(6):
                    r_aff = await async_sse_request(
                        dp2_port,
                        "/v1/chat/completions",
                        {
                            "model": "qwen4-35b-a3b-dp2",
                            "messages": [{"role": "user", "content": "STICKY_PREFIX_ALPHA_001"}],
                            "stream": True,
                        },
                    )
                    assert r_aff["saw_done"] is True
                aff_c0, aff_c1 = len(eng0.received_requests), len(eng1.received_requests)
                assert sorted([aff_c0, aff_c1]) == [0, 6], f"expected 6/0 sticky prefix affinity, got {aff_c0}/{aff_c1}"

                # 10b) 640-concurrent SSE spillover balance across DP=2 (even with shared prefix burst -> ~320/320!)
                _, m_dp2_pre = await async_http_json(dp2_port, "GET", "/metrics")
                b0_pre = len(eng0.received_requests)
                b1_pre = len(eng1.received_requests)
                toks_dp2_pre = m_dp2_pre["direct_splh_tokens"]
                sse_dp2_pre = m_dp2_pre["sse_chunks_total"]

                async def one_dp2_canary(i: int) -> Tuple[bool, float]:
                    canary = f"DP{i:04d}Z{(i * 6151) % 9973:04d}"
                    r = await async_sse_request(
                        dp2_port,
                        "/v1/chat/completions",
                        {
                            "model": "qwen4-35b-a3b-dp2",
                            "messages": [{"role": "user", "content": f"Verify CANARY:{canary}"}],
                            "stream": True,
                        },
                    )
                    rc = "".join(e["choices"][0]["delta"].get("reasoning_content", "") for e in r["events"])
                    ct = "".join(e["choices"][0]["delta"].get("content", "") for e in r["events"])
                    ok = r["saw_done"] and rc == f"chk:{canary}" and ct == f"OK-{canary}-" + ("x" * 12) + "-DONE"
                    if not ok:
                        raise AssertionError(f"dp2 stream {i} mismatch: rc={rc!r} ct={ct!r}")
                    return True, r["ttfb_ms"]

                t_dp2_0 = time.monotonic()
                dp2_res = await asyncio.gather(*(one_dp2_canary(i) for i in range(640)))
                dp2_wall = time.monotonic() - t_dp2_0
                assert len(dp2_res) == 640 and all(x[0] for x in dp2_res)
                dp2_ttfbs = [x[1] for x in dp2_res]

                b0_delta = len(eng0.received_requests) - b0_pre
                b1_delta = len(eng1.received_requests) - b1_pre
                assert b0_delta + b1_delta == 640
                assert abs(b0_delta - b1_delta) <= 24, f"DP=2 imbalanced: b0={b0_delta}, b1={b1_delta}"

                _, m_dp2_post = await async_http_json(dp2_port, "GET", "/metrics")
                assert m_dp2_post["direct_splh_backends_count"] == 2
                assert m_dp2_post["direct_splh_inflight"] == 0
                assert len(m_dp2_post["direct_splh_backends"]) == 2
                assert all(b["inflight"] == 0 and b["ready"] for b in m_dp2_post["direct_splh_backends"])
                assert m_dp2_post["direct_splh_backends"][0]["requests"] == len(eng0.received_requests)
                assert m_dp2_post["direct_splh_backends"][1]["requests"] == len(eng1.received_requests)

                # 10c) Instant Cancel routed to EXACT owning backend across 20 simultaneous RST/FIN aborts!
                e0_ids_pre = set(eng0.received_requests.keys())
                e1_ids_pre = set(eng1.received_requests.keys())

                async def one_dp2_abort(i: int) -> float:
                    reader, writer = await asyncio.open_connection("127.0.0.1", dp2_port)
                    body = json.dumps({
                        "model": "qwen4-35b-a3b-dp2",
                        "messages": [{"role": "user", "content": f"CHAOS_ABORT:DP2_{i}"}],
                        "stream": True,
                    }).encode("utf-8")
                    req_bytes = (
                        f"POST /v1/chat/completions HTTP/1.1\r\n"
                        f"Host: 127.0.0.1:{dp2_port}\r\n"
                        f"Content-Type: application/json\r\n"
                        f"Content-Length: {len(body)}\r\n"
                        f"Connection: close\r\n\r\n"
                    ).encode("ascii") + body
                    writer.write(req_bytes)
                    await writer.drain()
                    await reader.readuntil(b"\r\n\r\n")
                    chunk = await reader.read(256)
                    assert b"abort0" in chunk
                    t_disc = time.monotonic()
                    if i % 2 == 0:
                        raw_sock = writer.get_extra_info("socket")
                        raw_sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                    writer.close()
                    return t_disc

                t_discs = await asyncio.gather(*(one_dp2_abort(i) for i in range(20)))
                t_last_disc = max(t_discs)
                deadline = time.monotonic() + 2.0
                while (len(eng0.cancelled_ids) + len(eng1.cancelled_ids)) < 20 and time.monotonic() < deadline:
                    await asyncio.sleep(0.002)

                new_e0_ids = set(eng0.received_requests.keys()) - e0_ids_pre
                new_e1_ids = set(eng1.received_requests.keys()) - e1_ids_pre
                assert len(new_e0_ids) > 0 and len(new_e1_ids) > 0, f"expected aborts on both backends: {len(new_e0_ids)}/{len(new_e1_ids)}"
                assert set(eng0.cancelled_ids.keys()) == new_e0_ids, "engine0 cancel IDs mismatch!"
                assert set(eng1.cancelled_ids.keys()) == new_e1_ids, "engine1 cancel IDs mismatch!"
                max_cancel_ms = max(
                    max(eng0.cancelled_ids.values()), max(eng1.cancelled_ids.values())
                ) - t_last_disc
                max_cancel_ms *= 1000.0

                _, m_dp2_end = await async_http_json(dp2_port, "GET", "/metrics")
                assert m_dp2_end["direct_splh_inflight"] == 0
                assert m_dp2_end["direct_splh_backends"][0]["cancels"] == len(new_e0_ids)
                assert m_dp2_end["direct_splh_backends"][1]["cancels"] == len(new_e1_ids)

                # 10d) Repeatable --direct-splh-cmd DP=2 child spawn smoke check!
                dp2_cmd_port = pick_free_port()
                dp2_cmd_gw = subprocess.Popen(
                    [
                        str(gw_bin),
                        "--host", "127.0.0.1",
                        "--port", str(dp2_cmd_port),
                        "--direct-splh-cmd", child_cmd,
                        "--direct-splh-cmd", child_cmd,
                        "--tokenizer", str(tok_path),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                try:
                    h_cmd2 = await wait_gateway_ready(dp2_cmd_port, require_splh_ready=True, expected_splh_backends=2)
                    assert h_cmd2["direct_splh_backends"] == 2 and h_cmd2["direct_splh_ready_backends"] == 2
                    r_c2 = await async_sse_request(
                        dp2_cmd_port,
                        "/v1/chat/completions",
                        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "dp2 child"}], "stream": True},
                    )
                    assert r_c2["saw_done"] is True
                finally:
                    dp2_cmd_gw.terminate()
                    dp2_cmd_gw.wait(timeout=5)

                dp2_toks = m_dp2_post["direct_splh_tokens"] - toks_dp2_pre
                dp2_sse = m_dp2_post["sse_chunks_total"] - sse_dp2_pre
                print(
                    f"  [PASS] test_10_dp2_multi_instance_affinity_balance_and_cancel: "
                    f"sticky={aff_c0}/{aff_c1}, 640-stream split={b0_delta}/{b1_delta} "
                    f"({dp2_toks / dp2_wall:,.1f} tok/s, {dp2_sse / dp2_wall:,.1f} SSE/s, "
                    f"TTFB p50={percentile(dp2_ttfbs, 0.50):.2f}ms p99={percentile(dp2_ttfbs, 0.99):.2f}ms), "
                    f"exact-backend cancels={len(new_e0_ids)}/{len(new_e1_ids)} (max={max(0.0, max_cancel_ms):.2f}ms), "
                    f"DP=2 cmd OK, RSS={m_dp2_end['rss_mib']:.2f} MiB"
                )
            finally:
                dp2_gw.terminate()
                try:
                    dp2_gw.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    dp2_gw.kill()
                await eng0.stop()
                await eng1.stop()

            print("ALL 10/10 ZERO-PYTHON DIRECT-SPLH GATEWAY TESTS PASSED!")
        finally:
            gw_proc.terminate()
            try:
                gw_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                gw_proc.kill()
            fb_srv.shutdown()
            await engine.stop()


def raise_nofile() -> None:
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    for target in (16384, 10240, 8192, 4096):
        want = min(target, hard) if hard != resource.RLIM_INFINITY else target
        if soft >= want:
            return
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
            return
        except (OSError, ValueError):
            continue


def main() -> None:
    raise_nofile()
    parser = argparse.ArgumentParser(description="Direct-SPLH zero-Python gateway integration test")
    parser.add_argument("--tokenizer", default=os.environ.get("QWEN4_TOKENIZER_JSON", ""), help="Optional real tokenizer.json path")
    parser.add_argument("--mock-child", default="", help="Internal flag: run as stdin/stdout mock SPLH child process")
    args = parser.parse_args()

    if args.mock_child:
        run_mock_child(args.mock_child)
        return

    asyncio.run(run_all_tests(args.tokenizer or None))


if __name__ == "__main__":
    main()
