# Standard Benchmark Report: `wave16-m5u-plain8-cpp20-fine-f01b9673` (bonelli/Qwen4-35B-A3B-M5-PLAIN8)

## 1. Run Configuration
- **Timestamp**: 2026-12-12T23:53:13
- **Device**: Apple M5 Ultra (80-core GPU, 512.0 GiB unified memory, macOS 27.2.1 (26B131))
- **Engine**: `` (branch `?` @ `?`)
- **Model**: `bonelli/Qwen4-35B-A3B-M5-PLAIN8` (``, max_pos=None, quant={})
- **KV Cache Quant**: INT8 | **Speculative / Flags**: dflash2+plain8+wave16+cpp20-kqueue+340G
- **Sampling**: `{"temperature": 0.0, "top_p": null, "top_k": null, "min_p": null}` | **Prefix Caching**: ON

## 2. Speed, Concurrency & Goodput
### Concurrency Sweep — Thinking OFF
- **Goodput (TTFT p95 < 2s & per-stream > 15 tok/s)**: **290 streams**, **15.600 req/s**, 3993.54 agg tok/s (15.2 tok/s/stream, TTFT p95 1668.57 ms)

| Streams | OK | Per-Stream tok/s (mean / min) | Agg tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | ITL p50 / p95 / p99 (ms) | Peak GPU VRAM (GiB) | SLO |
|---|---|---|---|---|---|---|---|---|
| 288 | 288/288 | 15.34 / 13.96 | **4006.19** | 15.649 | 1034.99 / 1639.65 / 1682.13 | 9.21 / 175.72 / 191.09 | 316.0 | PASS |
| 290 | 290/290 | 15.2 / 14.02 | **3993.54** | 15.600 | 919.53 / 1668.57 / 1670.16 | 9.39 / 173.16 / 187.49 | 336.15 | PASS |
| 292 | 292/292 | 14.79 / 13.71 | **3930.75** | 15.354 | 930.19 / 1679.32 / 1680.92 | 9.87 / 173.86 / 262.34 | 341.28 | FAIL |
| 294 | 294/294 | 14.94 / 13.89 | **4001.41** | 15.630 | 984.17 / 1676.8 / 1678.66 | 9.32 / 179.4 / 205.59 | 341.28 | FAIL |
| 296 | 296/296 | 14.7 / 13.72 | **3967.85** | 15.499 | 1014.02 / 1700.42 / 1702.17 | 9.52 / 181.84 / 207.28 | 337.63 | FAIL |

### Prefill & Decode by Context Depth — Thinking OFF
| Depth | Prompt Tok | Cold Prefill (tok/s) | Cold TTFT (s) | Cached TTFT (s) | Cached Hit % | Decode at Depth (tok/s) | ITL p50 / p95 (ms) | Peak GPU VRAM (GiB) |
|---|---|---|---|---|---|---|---|---|

