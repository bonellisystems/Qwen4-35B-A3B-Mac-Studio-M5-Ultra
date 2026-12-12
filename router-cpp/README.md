# `qwen4_m5_gateway` — Zero-GIL C++20 macOS `kqueue` Inference Gateway

Ultra-lightweight (`~95 KiB`, `0` external dependencies, `~3.5 MiB` RSS under 256-stream load), single-process non-blocking C++20 HTTP/1.1 + SSE reverse proxy built natively for macOS `kqueue` and Apple Mac Studio M5 Ultra (`bonelli-splash-m5`).

## Features
- **Native macOS `kqueue` event loop:** Zero Python GIL, zero per-request threads, automatic `RLIMIT_NOFILE` lift to `16384`, `listen(fd, 4096)` + tight accept-drain (mitigates macOS default `kern.ipc.somaxconn=128`).
- **Upstream HTTP/1.1 keep-alive pool & multi-backend failover:** Reuses persistent backend sockets (`--max-pool 384`), automatically retries idempotent stale-socket errors, and fails over across healthy backends.
- **Prefix-affinity + least-inflight routing:** FNV-1a system-prompt hash sticks multi-turn agents to the warmest KV/state cache backend while balancing inflight load (`--no-affinity` disables).
- **Live telemetry endpoints:** `/health`, `/status`, and `/metrics` (real Mach `task_info` RSS MiB, upstream pool hit rate, TTFB p50/p95/p99, SSE chunks/s, failover counters).
- **Opt-in Agentic Compaction (`--sim-compact`):** Sticky Epoch-Watermark compaction strips stale intermediate `<think>` traces beyond `--sim-keep-tail-turns` while keeping the prefix epoch-aligned (`--sim-epoch-stride`) for near-100% KV cache reuse (OFF by default).
- **Opt-in Strict-Tool Relaxation (`--relax-strict-tools`):** Rewrites `"strict": true` -> `"strict": false` for permissive tool schemas (OFF by default — verbatim passthrough unless explicitly enabled).

## Build & Self-Test

```bash
make -C router-cpp
python3 router-cpp/test_gateway.py
```

Verified `7/7` self-tests PASS including **`256/256` concurrent SSE stress (`51,456` chunks in `0.087s` = `594,480 SSE/s`, `3.47 MiB` RSS)**.

## Usage

```bash
./router-cpp/qwen4_m5_gateway \
  --host 127.0.0.1 --port 18892 \
  --backends http://127.0.0.1:18891 \
  --max-pool 384
```
