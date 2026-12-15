#!/usr/bin/env python3
"""Unit + 256-stream SSE proxy benchmark suite for qwen4_m5_gateway (Zero-GIL C++20 kqueue)."""
from __future__ import annotations

import asyncio
import http.client
import json
import os
import resource
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

GATEWAY_BIN = Path(__file__).resolve().parent / "qwen4_m5_gateway"


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_port(port: int, timeout: float = 5.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.02)
    raise RuntimeError(f"port {port} did not open in {timeout}s")


class MockBackend:
    def __init__(self, tag: str, keep_alive: bool = True):
        self.tag = tag
        self.port = free_port()
        self.received_bodies: list[str] = []
        self.req_count = 0
        self.keep_alive = keep_alive
        backend = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                payload = json.dumps({"backend": backend.tag, "path": self.path}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Connection", "keep-alive" if backend.keep_alive else "close")
                self.end_headers()
                self.wfile.write(payload)

            def do_POST(self):
                cl = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(cl).decode("utf-8", errors="replace") if cl else ""
                backend.req_count += 1
                backend.received_bodies.append(body)
                data = json.loads(body) if body else {}
                if data.get("stream"):
                    chunks = int(data.get("mock_chunks", 5))
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.send_header("Connection", "keep-alive" if backend.keep_alive else "close")
                    self.end_headers()
                    for i in range(chunks):
                        ev = f"data: {json.dumps({'backend': backend.tag, 'idx': i})}\n\n".encode()
                        self.wfile.write(f"{len(ev):x}\r\n".encode() + ev + b"\r\n")
                        self.wfile.flush()
                    done = b"data: [DONE]\n\n"
                    self.wfile.write(f"{len(done):x}\r\n".encode() + done + b"\r\n0\r\n\r\n")
                    self.wfile.flush()
                else:
                    payload = json.dumps({"backend": backend.tag, "echo": data}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.send_header("Connection", "keep-alive" if backend.keep_alive else "close")
                    self.end_headers()
                    self.wfile.write(payload)

        self.server = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        wait_port(self.port)

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


def start_gateway(backends: list[str], extra_args: list[str] | None = None) -> tuple[subprocess.Popen, int]:
    port = free_port()
    cmd = [str(GATEWAY_BIN), "--host", "127.0.0.1", "--port", str(port), "--backends", ",".join(backends)]
    if extra_args:
        cmd.extend(extra_args)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    wait_port(port)
    return proc, port


def test_1_health_and_metrics():
    b = MockBackend("b0")
    gw, port = start_gateway([f"http://127.0.0.1:{b.port}"])
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/health")
        r = conn.getresponse()
        body = json.loads(r.read())
        assert r.status == 200 and body["status"] == "ok" and body["backends"] == 1
        conn.request("GET", "/metrics")
        r2 = conn.getresponse()
        m = json.loads(r2.read())
        assert r2.status == 200 and m["engine"] == "qwen4_m5_gateway_cpp" and m["rss_mib"] < 20.0
        conn.close()
        print(f"  [PASS] test_1_health_and_metrics (RSS={m['rss_mib']:.2f} MiB)")
    finally:
        gw.terminate(); gw.wait(timeout=3); b.stop()


def test_2_json_and_keepalive_reuse():
    b = MockBackend("b0")
    gw, port = start_gateway([f"http://127.0.0.1:{b.port}"])
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        for i in range(6):
            payload = json.dumps({"messages": [{"role": "user", "content": f"ping {i}"}]}).encode()
            conn.request("POST", "/v1/chat/completions", body=payload,
                         headers={"Content-Type": "application/json"})
            r = conn.getresponse()
            j = json.loads(r.read())
            assert r.status == 200 and j["backend"] == "b0" and j["echo"]["messages"][0]["content"] == f"ping {i}"
        conn.request("GET", "/metrics")
        m = json.loads(conn.getresponse().read())
        assert m["upstream_reuses"] >= 4, f"expected pool reuse, got {m}"
        conn.close()
        print(f"  [PASS] test_2_json_and_keepalive_reuse (reuses={m['upstream_reuses']}/6)")
    finally:
        gw.terminate(); gw.wait(timeout=3); b.stop()


def test_3_streaming_sse():
    b = MockBackend("b0")
    gw, port = start_gateway([f"http://127.0.0.1:{b.port}"])
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        payload = json.dumps({"stream": True, "mock_chunks": 12}).encode()
        conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
        r = conn.getresponse()
        assert r.status == 200 and "text/event-stream" in r.getheader("Content-Type", "")
        raw = r.read().decode()
        events = [ln for ln in raw.splitlines() if ln.startswith("data: ")]
        assert len(events) == 13 and events[-1] == "data: [DONE]"
        conn.request("GET", "/metrics")
        m = json.loads(conn.getresponse().read())
        assert m["sse_chunks_total"] >= 13
        conn.close()
        print(f"  [PASS] test_3_streaming_sse (events={len(events)}, ttfb_p50={m['ttfb_p50_ms']:.2f} ms)")
    finally:
        gw.terminate(); gw.wait(timeout=3); b.stop()


def test_4_affinity_and_failover():
    b0, b1 = MockBackend("b0", keep_alive=False), MockBackend("b1", keep_alive=False)
    gw, port = start_gateway([f"http://127.0.0.1:{b0.port}", f"http://127.0.0.1:{b1.port}"])
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        body = json.dumps({"messages": [{"role": "system", "content": "STICKY_PREFIX_SYSTEM_PROMPT_V1"}]}).encode()
        seen = set()
        for _ in range(5):
            conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
            seen.add(json.loads(conn.getresponse().read())["backend"])
        assert len(seen) == 1, f"expected sticky affinity to 1 backend, got {seen}"
        winner = next(iter(seen))
        # Kill the sticky winner and verify zero-error failover to survivor
        (b0 if winner == "b0" else b1).stop()
        time.sleep(0.05)
        conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
        r = conn.getresponse()
        res = json.loads(r.read())
        assert r.status == 200 and res["backend"] != winner
        conn.close()
        print(f"  [PASS] test_4_affinity_and_failover (sticky={winner} -> failover={res['backend']})")
    finally:
        gw.terminate(); gw.wait(timeout=3)
        for b in (b0, b1):
            try:
                b.stop()
            except Exception:
                pass


def test_5_sim_epoch_compaction():
    b = MockBackend("b0")
    gw, port = start_gateway(
        [f"http://127.0.0.1:{b.port}"],
        ["--sim-compact", "--sim-threshold-bytes", "500", "--sim-keep-tail-turns", "2", "--sim-epoch-stride", "4"],
    )
    try:
        def make_msgs(n_assistant: int) -> list[dict]:
            msgs = [{"role": "system", "content": "You are a coding agent."}]
            for i in range(n_assistant):
                msgs.append({"role": "user", "content": f"step {i}"})
                msgs.append({
                    "role": "assistant",
                    "reasoning_content": f"long hidden chain of thought turn {i} " * 8,
                    "content": f"<think>internal {i}</think>final answer {i}",
                    "tool_calls": [{"id": f"call_{i}", "type": "function", "function": {"name": "read", "arguments": "{}"}}],
                })
                msgs.append({"role": "tool", "tool_call_id": f"call_{i}", "content": f"result {i}"})
            return msgs

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        # Turn 7 (eligible = 7-2 = 5 -> watermark = 4) and Turn 8 (eligible = 6 -> watermark = 4):
        # Prefix through assistant 0..3 MUST be byte-identical!
        b7 = json.dumps({"messages": make_msgs(7)}).encode()
        conn.request("POST", "/v1/chat/completions", body=b7, headers={"Content-Type": "application/json"})
        r7 = json.loads(conn.getresponse().read())["echo"]["messages"]

        b8 = json.dumps({"messages": make_msgs(8)}).encode()
        conn.request("POST", "/v1/chat/completions", body=b8, headers={"Content-Type": "application/json"})
        r8 = json.loads(conn.getresponse().read())["echo"]["messages"]

        # Turns 0..3 compacted (empty reasoning_content, no <think>, tool_call_id intact)
        for i in range(4):
            a_msg = r7[1 + i * 3 + 1]
            assert a_msg["reasoning_content"] == "", f"turn {i} reasoning not stripped"
            assert "<think>" not in a_msg["content"] and f"final answer {i}" in a_msg["content"]
            assert a_msg["tool_calls"][0]["id"] == f"call_{i}"
        # Tail turns 4..6 preserved verbatim
        for i in range(4, 7):
            a_msg = r7[1 + i * 3 + 1]
            assert f"long hidden chain of thought turn {i}" in a_msg["reasoning_content"]
            assert f"<think>internal {i}</think>" in a_msg["content"]
        # Sticky prefix byte-identical between turn 7 and turn 8!
        assert json.dumps(r7[:13]) == json.dumps(r8[:13]), "sticky epoch prefix drifted!"
        conn.request("GET", "/metrics")
        m = json.loads(conn.getresponse().read())
        assert m["sim_compactions"] == 2 and m["sim_bytes_saved"] > 1000
        conn.close()
        print(f"  [PASS] test_5_sim_epoch_compaction (saved={m['sim_bytes_saved']} B, sticky prefix 100% identical)")
    finally:
        gw.terminate(); gw.wait(timeout=3); b.stop()


def test_6_relax_strict_tools():
    b = MockBackend("b0")
    gw_off, p_off = start_gateway([f"http://127.0.0.1:{b.port}"])
    gw_on, p_on = start_gateway([f"http://127.0.0.1:{b.port}"], ["--relax-strict-tools"])
    try:
        req = {"messages": [{"role": "user", "content": "hi"}],
               "tools": [{"type": "function", "function": {"name": "f", "strict": True}}]}
        payload = json.dumps(req).encode()
        for port, expected in [(p_off, True), (p_on, False)]:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
            got = json.loads(conn.getresponse().read())["echo"]["tools"][0]["function"]["strict"]
            assert got is expected, f"port {port}: expected strict={expected}, got {got}"
            conn.close()
        print("  [PASS] test_6_relax_strict_tools (default=verbatim, flag=relaxed)")
    finally:
        gw_off.terminate(); gw_off.wait(timeout=3)
        gw_on.terminate(); gw_on.wait(timeout=3)
        b.stop()


async def run_async_mock_sse_server(port: int, chunks: int):
    # High-speed asyncio mock SSE server so the benchmark measures gateway throughput, not ThreadingHTTPServer!
    header = (
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Transfer-Encoding: chunked\r\n"
        "Connection: keep-alive\r\n\r\n"
    ).encode()
    ev = b'data: {"choices":[{"delta":{"content":"tok"}}]}\n\n'
    chunk_wire = f"{len(ev):x}\r\n".encode() + ev + b"\r\n"
    done_ev = b"data: [DONE]\n\n"
    done_wire = f"{len(done_ev):x}\r\n".encode() + done_ev + b"\r\n0\r\n\r\n"

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        try:
            while True:
                hdr = await reader.readuntil(b"\r\n\r\n")
                cl = 0
                for ln in hdr.decode(errors="ignore").splitlines():
                    if ln.lower().startswith("content-length:"):
                        cl = int(ln.split(":", 1)[1].strip())
                if cl:
                    await reader.readexactly(cl)
                writer.write(header)
                await writer.drain()
                for _ in range(chunks):
                    writer.write(chunk_wire)
                writer.write(done_wire)
                await writer.drain()
        except Exception:
            pass
        finally:
            writer.close()

    srv = await asyncio.start_server(handle, "127.0.0.1", port, backlog=1024)
    return srv


async def stress_concurrent_sse(n_streams: int, chunks_per_stream: int, test_label: str):
    bports = [free_port() for _ in range(4)]
    srvs = [await run_async_mock_sse_server(p, chunks_per_stream) for p in bports]
    gw, port = start_gateway([f"http://127.0.0.1:{p}" for p in bports], ["--no-affinity"])
    try:
        body = b'{"stream":true,"messages":[{"role":"user","content":"bench"}]}'
        req_wire = (
            f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode() + body

        async def one_client():
            t0 = time.perf_counter()
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.write(req_wire)
            await writer.drain()
            first = await reader.read(4096)
            ttfb_ms = (time.perf_counter() - t0) * 1000.0
            buf = bytearray(first)
            while True:
                part = await reader.read(65536)
                if not part:
                    break
                buf.extend(part)
            writer.close()
            cnt = buf.count(b"data: ")
            assert cnt == chunks_per_stream + 1, f"expected {chunks_per_stream+1} events, got {cnt}"
            return ttfb_ms, cnt

        t_start = time.perf_counter()
        results = await asyncio.gather(*(one_client() for _ in range(n_streams)))
        wall = time.perf_counter() - t_start
        ttfbs = sorted(r[0] for r in results)
        total_events = sum(r[1] for r in results)
        rate = total_events / wall

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/metrics")
        m = json.loads(conn.getresponse().read())
        conn.close()
        assert m["error_requests"] == 0, f"expected 0 errors, got {m}"
        assert m["max_pool_per_backend"] >= 1024, f"expected >=1024 default pool, got {m}"
        assert m["fd_limit"] >= 4096, f"expected >=4096 fd limit, got {m}"
        p50 = ttfbs[len(ttfbs) // 2]
        p95 = ttfbs[int(len(ttfbs) * 0.95)]
        p99 = ttfbs[int(len(ttfbs) * 0.99)]
        print(
            f"  [PASS] {test_label}: {n_streams}/{n_streams} OK (0 errors), "
            f"{total_events:,} SSE chunks in {wall:.3f}s = {rate:,.1f} SSE/s, "
            f"TTFB p50={p50:.2f}ms p95={p95:.2f}ms p99={p99:.2f}ms, "
            f"RSS={m['rss_mib']:.2f} MiB, fd_limit={m['fd_limit']}, max_pool={m['max_pool_per_backend']}"
        )
    finally:
        gw.terminate(); gw.wait(timeout=3)
        for s in srvs:
            s.close()


async def stress_256_sse():
    await stress_concurrent_sse(256, 200, "test_7_256_concurrent_sse_stress")


async def stress_640_sse():
    await stress_concurrent_sse(640, 80, "test_10_640_concurrent_sse_stress")


def test_8_fallback_py_routing():
    b_fast = MockBackend("fast_cpp")
    b_py = MockBackend("py_router")
    gw, port = start_gateway(
        [f"http://127.0.0.1:{b_fast.port}"],
        ["--fallback-py-url", f"http://127.0.0.1:{b_py.port}"],
    )
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        # Standard d=1 traffic stays 100% on fast C++ backend!
        for model in ("qwen4-35b-a3b", "ollama:qwen4-35b-a3b"):
            body = json.dumps({"model": model, "messages": [{"role": "user", "content": "hello"}]}).encode()
            conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
            res = json.loads(conn.getresponse().read())
            assert res["backend"] == "fast_cpp", f"expected fast_cpp for {model}, got {res}"

        # Opt-in intelligence aliases route seamlessly to --fallback-py-url!
        for alias in (
            "qwen4-35b-a3b-auto",
            "qwen4-35b-a3b-r5",
            "qwen4-35b-a3b-best4",
            "qwen4-35b-a3b-loop",
            "qwen4-35b-a3b-loop-t3",
            "qwen4-35b-a3b-verify",
            "qwen4-35b-a3b-max",
        ):
            body = json.dumps({"model": alias, "messages": [{"role": "user", "content": "solve"}]}).encode()
            conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
            res = json.loads(conn.getresponse().read())
            assert res["backend"] == "py_router", f"expected py_router for {alias}, got {res}"

        # Anthropic /v1/messages routes to --fallback-py-url!
        body_anth = json.dumps({"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "hi"}]}).encode()
        conn.request("POST", "/v1/messages", body=body_anth, headers={"Content-Type": "application/json"})
        res_anth = json.loads(conn.getresponse().read())
        assert res_anth["backend"] == "py_router", f"expected py_router for /v1/messages, got {res_anth}"

        # X-Qwen4-* header routes to --fallback-py-url even with base model!
        body_hdr = json.dumps({"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "hi"}]}).encode()
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=body_hdr,
            headers={"Content-Type": "application/json", "X-Qwen4-Loop-Depth": "2"},
        )
        res_hdr = json.loads(conn.getresponse().read())
        assert res_hdr["backend"] == "py_router", f"expected py_router for X-Qwen4-* header, got {res_hdr}"

        conn.request("GET", "/metrics")
        m = json.loads(conn.getresponse().read())
        assert m["fallback_py_requests"] == 9, f"expected 9 fallback_py_requests, got {m}"
        assert m["fallback_py_url"].endswith(f":{b_py.port}")
        conn.close()
        print(f"  [PASS] test_8_fallback_py_routing (d1=fast_cpp, 9/9 intelligence+/v1/messages/X-Qwen4-* -> py_router)")
    finally:
        gw.terminate(); gw.wait(timeout=3)
        b_fast.stop(); b_py.stop()


def test_9_sim_compact_preserves_last_2_failing_tools():
    b = MockBackend("b0")
    gw, port = start_gateway(
        [f"http://127.0.0.1:{b.port}"],
        [
            "--sim-compact",
            "--sim-threshold-bytes", "500",
            "--sim-keep-tail-turns", "2",
            "--sim-epoch-stride", "4",
            "--sim-max-tool-chars", "1200",
            "--sim-max-failure-tool-chars", "3600",
            "--sim-preserve-failures", "2",
        ],
    )
    try:
        def make_msgs(n_turns: int) -> list[dict]:
            msgs = [{"role": "system", "content": "You are a coding agent."}]
            for i in range(n_turns):
                msgs.append({"role": "user", "content": f"step {i}"})
                msgs.append({
                    "role": "assistant",
                    "reasoning_content": f"thinking {i} " * 10,
                    "content": f"run {i}",
                    "tool_calls": [{"id": f"c_{i}", "type": "function", "function": {"name": "exec", "arguments": "{}"}}],
                })
                if i in (0, 2, 3):
                    # Failing tool output (~5000 chars): turns 2 and 3 are the last 2 failing before watermark=4!
                    tool_txt = f"Traceback (most recent call last):\\nAssertionError: fail_{i}\\n" + ("F" * 4800) + f"\\nEND_{i}"
                else:
                    # Verbose passing tool output (~5000 chars)
                    tool_txt = f"exit_code=0 ok_{i} " + ("P" * 4800) + f" END_{i}"
                msgs.append({"role": "tool", "tool_call_id": f"c_{i}", "content": tool_txt})
            return msgs

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        b7 = json.dumps({"messages": make_msgs(7)}).encode()
        conn.request("POST", "/v1/chat/completions", body=b7, headers={"Content-Type": "application/json"})
        r7 = json.loads(conn.getresponse().read())["echo"]["messages"]

        b8 = json.dumps({"messages": make_msgs(8)}).encode()
        conn.request("POST", "/v1/chat/completions", body=b8, headers={"Content-Type": "application/json"})
        r8 = json.loads(conn.getresponse().read())["echo"]["messages"]

        # Turns 0..3 are before watermark=4:
        # Turn 0 (older failure, NOT in last 2) & Turn 1 (passing) -> compacted <= 1200 chars
        t0 = r7[1 + 0 * 3 + 2]["content"]
        t1 = r7[1 + 1 * 3 + 2]["content"]
        # Turns 2 & 3 (LAST 2 failing tool outputs before watermark) -> preserved up to 3600 chars!
        t2 = r7[1 + 2 * 3 + 2]["content"]
        t3 = r7[1 + 3 * 3 + 2]["content"]
        assert len(t0) <= 1250 and "compacted_tool_output" in t0, f"turn 0 len={len(t0)}"
        assert len(t1) <= 1250 and "compacted_tool_output" in t1, f"turn 1 len={len(t1)}"
        assert 2400 <= len(t2) <= 3650 and "failure_preserved=1" in t2, f"turn 2 len={len(t2)}"
        assert 2400 <= len(t3) <= 3650 and "failure_preserved=1" in t3, f"turn 3 len={len(t3)}"
        # Tail turn 4 preserved verbatim (> 4800 chars)
        t4 = r7[1 + 4 * 3 + 2]["content"]
        assert len(t4) > 4500, f"turn 4 should stay verbatim, got len={len(t4)}"
        # Sticky prefix through watermark MUST stay 100% byte-identical between turn 7 and turn 8!
        assert json.dumps(r7[:13]) == json.dumps(r8[:13]), "sticky failure-preserving prefix drifted!"
        conn.close()
        print(f"  [PASS] test_9_sim_compact_preserves_last_2_failing_tools (old={len(t1)}B, last2_fail={len(t2)}B/{len(t3)}B, sticky 100% identical)")
    finally:
        gw.terminate(); gw.wait(timeout=3); b.stop()


def main():
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    for want in (16384, 10240, 8192):
        target = min(want, hard) if hard != resource.RLIM_INFINITY else want
        if soft >= target:
            break
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
            break
        except ValueError:
            continue
    assert GATEWAY_BIN.exists(), f"missing binary: {GATEWAY_BIN}"
    print("Running Zero-GIL C++20 kqueue gateway tests (10/10)...")
    test_1_health_and_metrics()
    test_2_json_and_keepalive_reuse()
    test_3_streaming_sse()
    test_4_affinity_and_failover()
    test_5_sim_epoch_compaction()
    test_6_relax_strict_tools()
    asyncio.run(stress_256_sse())
    test_8_fallback_py_routing()
    test_9_sim_compact_preserves_last_2_failing_tools()
    asyncio.run(stress_640_sse())
    print("ALL 10/10 GATEWAY TESTS PASSED!")


if __name__ == "__main__":
    main()
