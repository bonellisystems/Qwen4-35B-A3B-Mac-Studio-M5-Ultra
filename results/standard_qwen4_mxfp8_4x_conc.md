# Standard Benchmark Report: `qwen4-35b-a3b-mxfp8-4x-coresident` (qwen4-35b-a3b)

## 1. Run Configuration
- **Timestamp**: 2026-12-06T23:47:48
- **Device**: Apple M5 Ultra (80-core GPU, 512.0 GiB unified memory, macOS 27.2.1 (26B131))
- **Engine**: `` (branch `?` @ `?`)
- **Model**: `qwen4-35b-a3b` (``, max_pos=None, quant={})
- **KV Cache Quant**: BF16 | **Speculative / Flags**: default
- **Sampling**: `{"temperature": 0.0, "top_p": null, "top_k": null, "min_p": null}` | **Prefix Caching**: ON

## 2. Speed, Concurrency & Goodput
### Concurrency Sweep — Thinking OFF
- **Goodput (TTFT p95 < 2s & per-stream > 15 tok/s)**: **32 streams**, **2.107 req/s**, 1078.84 agg tok/s (38.31 tok/s/stream, TTFT p95 1353.26 ms)

| Streams | OK | Per-Stream tok/s (mean / min) | Agg tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | ITL p50 / p95 / p99 (ms) | Peak GPU VRAM (GiB) | SLO |
|---|---|---|---|---|---|---|---|---|
| 16 | 16/16 | 55.82 / 52.18 | **781.29** | 1.526 | 801.36 / 906.4 / 916.08 | 0.0 / 146.76 / 453.53 | 234.38 | PASS |
| 32 | 32/32 | 38.31 / 35.38 | **1078.84** | 2.107 | 1161.71 / 1353.26 / 1384.83 | 0.0 / 225.09 / 665.11 | 241.88 | PASS |
| 64 | 64/64 | 36.02 / 30.94 | **1041.27** | 2.034 | 7560.12 / 17585.13 / 18267.17 | 0.0 / 232.23 / 692.98 | 250.47 | FAIL |

### Concurrency Sweep — Thinking ON
- **Goodput (TTFT p95 < 2s & per-stream > 15 tok/s)**: **32 streams**, **0.932 req/s**, 954.57 agg tok/s (32.09 tok/s/stream, TTFT p95 1097.33 ms)

| Streams | OK | Per-Stream tok/s (mean / min) | Agg tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | ITL p50 / p95 / p99 (ms) | Peak GPU VRAM (GiB) | SLO |
|---|---|---|---|---|---|---|---|---|
| 16 | 16/16 | 48.12 / 45.63 | **710.98** | 0.694 | 655.59 / 713.71 / 714.16 | 0.0 / 219.44 / 473.22 | 251.84 | PASS |
| 32 | 32/32 | 32.09 / 30.17 | **954.57** | 0.932 | 929.42 / 1097.33 / 1190.94 | 0.0 / 351.93 / 683.86 | 257.45 | PASS |
| 64 | 64/64 | 31.88 / 27.29 | **959.31** | 0.937 | 14442.38 / 36556.46 / 38632.59 | 0.0 / 333.2 / 707.84 | 266.81 | FAIL |

### Prefill & Decode by Context Depth — Thinking OFF
| Depth | Prompt Tok | Cold Prefill (tok/s) | Cold TTFT (s) | Cached TTFT (s) | Cached Hit % | Decode at Depth (tok/s) | ITL p50 / p95 (ms) | Peak GPU VRAM (GiB) |
|---|---|---|---|---|---|---|---|---|
| 0 | 60 | 640.8 | 0.0936 | — | — | 267.74 | 0.0 / 21.77 | 266.81 |

### Prefill & Decode by Context Depth — Thinking ON
| Depth | Prompt Tok | Cold Prefill (tok/s) | Cold TTFT (s) | Cached TTFT (s) | Cached Hit % | Decode at Depth (tok/s) | ITL p50 / p95 (ms) | Peak GPU VRAM (GiB) |
|---|---|---|---|---|---|---|---|---|
| 0 | 59 | 549.2 | 0.1074 | — | — | 256.71 | 0.0 / 42.22 | 266.18 |
| 16384 | 16297 | 8191.4 | 1.9895 | 0.5793 | 75% | 246.82 | 0.0 / 44.2 | 266.27 |
| 32768 | 32588 | 7851.2 | 4.1507 | 0.5939 | 88% | 276.41 | 0.0 / 44.89 | 266.95 |
| 65536 | 65414 | 7613.0 | 8.5925 | 0.6401 | 94% | 259.27 | 0.0 / 36.05 | 268.42 |

