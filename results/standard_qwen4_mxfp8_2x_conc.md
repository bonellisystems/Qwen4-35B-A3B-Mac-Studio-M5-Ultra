# Standard Benchmark Report: `qwen4-35b-a3b-mxfp8-2x-coresident` (qwen4-35b-a3b)

## 1. Run Configuration
- **Timestamp**: 2026-12-06T17:46:51
- **Device**: Apple M5 Ultra (80-core GPU, 512.0 GiB unified memory, macOS 27.2.1 (26B131))
- **Engine**: `` (branch `?` @ `?`)
- **Model**: `qwen4-35b-a3b` (``, max_pos=None, quant={})
- **KV Cache Quant**: BF16 | **Speculative / Flags**: default
- **Sampling**: `{"temperature": 0.0, "top_p": null, "top_k": null, "min_p": null}` | **Prefix Caching**: ON

## 2. Speed, Concurrency & Goodput
### Concurrency Sweep — Thinking OFF
- **Goodput (TTFT p95 < 2s & per-stream > 15 tok/s)**: **16 streams**, **2.060 req/s**, 1054.79 agg tok/s (74.36 tok/s/stream, TTFT p95 670.59 ms)

| Streams | OK | Per-Stream tok/s (mean / min) | Agg tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | ITL p50 / p95 / p99 (ms) | Peak GPU VRAM (GiB) | SLO |
|---|---|---|---|---|---|---|---|---|
| 8 | 8/8 | 111.34 / 102.75 | **751.63** | 1.468 | 447.06 / 475.1 / 475.12 | 0.0 / 77.97 / 228.58 | 118.03 | PASS |
| 16 | 16/16 | 74.36 / 71.25 | **1054.79** | 2.060 | 583.89 / 670.59 / 680.94 | 0.0 / 114.46 / 335.27 | 121.8 | PASS |
| 32 | 32/32 | 72.6 / 63.6 | **1047.78** | 2.046 | 4015.96 / 8810.57 / 8935.26 | 0.0 / 114.39 / 336.41 | 126.11 | FAIL |

### Concurrency Sweep — Thinking ON
- **Goodput (TTFT p95 < 2s & per-stream > 15 tok/s)**: **16 streams**, **0.935 req/s**, 957.96 agg tok/s (64.93 tok/s/stream, TTFT p95 560.53 ms)

| Streams | OK | Per-Stream tok/s (mean / min) | Agg tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | ITL p50 / p95 / p99 (ms) | Peak GPU VRAM (GiB) | SLO |
|---|---|---|---|---|---|---|---|---|
| 8 | 8/8 | 102.27 / 91.77 | **711.93** | 0.695 | 357.26 / 358.13 / 358.13 | 0.0 / 105.7 / 230.58 | 126.83 | PASS |
| 16 | 16/16 | 64.93 / 61.85 | **957.96** | 0.935 | 473.09 / 560.53 / 564.55 | 0.0 / 161.58 / 334.03 | 129.67 | PASS |
| 32 | 32/32 | 63.1 / 55.84 | **947.25** | 0.925 | 7592.45 / 18516.28 / 18998.76 | 0.0 / 164.33 / 353.34 | 134.2 | FAIL |

### Prefill & Decode by Context Depth — Thinking OFF
| Depth | Prompt Tok | Cold Prefill (tok/s) | Cold TTFT (s) | Cached TTFT (s) | Cached Hit % | Decode at Depth (tok/s) | ITL p50 / p95 (ms) | Peak GPU VRAM (GiB) |
|---|---|---|---|---|---|---|---|---|
| 0 | 60 | 667.1 | 0.0899 | — | — | 252.64 | 0.0 / 29.6 | 134.2 |

### Prefill & Decode by Context Depth — Thinking ON
| Depth | Prompt Tok | Cold Prefill (tok/s) | Cold TTFT (s) | Cached TTFT (s) | Cached Hit % | Decode at Depth (tok/s) | ITL p50 / p95 (ms) | Peak GPU VRAM (GiB) |
|---|---|---|---|---|---|---|---|---|
| 0 | 59 | 640.1 | 0.0922 | — | — | 254.22 | 0.0 / 41.72 | 133.88 |
| 16384 | 16297 | 8112.8 | 2.0088 | 0.5824 | 75% | 251.84 | 0.0 / 44.07 | 134.35 |
| 32768 | 32588 | 7868.1 | 4.1418 | 0.5947 | 88% | 268.73 | 0.0 / 35.68 | 135.25 |
| 65536 | 65414 | 7600.6 | 8.6064 | 0.6406 | 94% | 282.72 | 0.0 / 34.44 | 136.87 |

