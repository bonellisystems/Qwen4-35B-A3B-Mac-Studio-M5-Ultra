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


async def stress_256_sse():
    chunks_per_stream = 200
    n_streams = 256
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
        p50 = ttfbs[len(ttfbs) // 2]
        p95 = ttfbs[int(len(ttfbs) * 0.95)]
        p99 = ttfbs[int(len(ttfbs) * 0.99)]
        print(
            f"  [PASS] test_7_256_concurrent_sse_stress: {n_streams}/256 OK, "
            f"{total_events:,} SSE chunks in {wall:.3f}s = {rate:,.1f} SSE/s, "
            f"TTFB p50={p50:.2f}ms p95={p95:.2f}ms p99={p99:.2f}ms, RSS={m['rss_mib']:.2f} MiB"
        )
    finally:
        gw.terminate(); gw.wait(timeout=3)
        for s in srvs:
            s.close()


def main():
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = min(8192, hard) if hard != resource.RLIM_INFINITY else 8192
    if soft < target:
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    assert GATEWAY_BIN.exists(), f"missing binary: {GATEWAY_BIN}"
    print("Running Zero-GIL C++20 kqueue gateway tests (7/7)...")
    test_1_health_and_metrics()
    test_2_json_and_keepalive_reuse()
    test_3_streaming_sse()
    test_4_affinity_and_failover()
    test_5_sim_epoch_compaction()
    test_6_relax_strict_tools()
    asyncio.run(stress_256_sse())
    print("ALL 7/7 GATEWAY TESTS PASSED!")


if __name__ == "__main__":
    main()
