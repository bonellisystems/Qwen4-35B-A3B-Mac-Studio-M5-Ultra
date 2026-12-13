# Standard Benchmark Report: `wave16e-m5u-plain8-cpp20-clean-bd80ba01` (bonelli/Qwen4-35B-A3B-M5-PLAIN8)

## 1. Run Configuration
- **Timestamp**: 2026-12-13T00:09:56
- **Device**: Apple M5 Ultra (80-core GPU, 512.0 GiB unified memory, macOS 27.2.1 (26B131))
- **Engine**: `` (branch `?` @ `?`)
- **Model**: `bonelli/Qwen4-35B-A3B-M5-PLAIN8` (``, max_pos=None, quant={})
- **KV Cache Quant**: INT8 | **Speculative / Flags**: dflash2+plain8+wave16e+cpp20-kqueue+340G
- **Sampling**: `{"temperature": 0.0, "top_p": null, "top_k": null, "min_p": null}` | **Prefix Caching**: ON

## 2. Speed, Concurrency & Goodput
### Concurrency Sweep — Thinking OFF
- **Goodput (TTFT p95 < 2s & per-stream > 15 tok/s)**: **290 streams**, **15.608 req/s**, 3995.72 agg tok/s (15.19 tok/s/stream, TTFT p95 1678.86 ms)

| Streams | OK | Per-Stream tok/s (mean / min) | Agg tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | ITL p50 / p95 / p99 (ms) | Peak GPU VRAM (GiB) | SLO |
|---|---|---|---|---|---|---|---|---|
| 280 | 280/280 | 15.29 / 14.25 | **3871.45** | 15.123 | 1168.86 / 1821.8 / 1880.74 | 8.99 / 173.46 / 216.19 | 142.62 | PASS |
| 288 | 288/288 | 15.1 / 13.9 | **3937.38** | 15.380 | 912.47 / 1667.95 / 1669.43 | 9.14 / 176.96 / 200.77 | 162.85 | PASS |
| 290 | 290/290 | 15.19 / 14.12 | **3995.72** | 15.608 | 963.91 / 1678.86 / 1679.68 | 9.08 / 176.33 / 211.01 | 183.08 | PASS |
| 292 | 292/292 | 14.95 / 13.89 | **3985.22** | 15.567 | 1026.07 / 1646.33 / 1647.77 | 9.23 / 178.09 / 195.27 | 203.51 | FAIL |
| 294 | 294/294 | 14.97 / 13.9 | **4012.92** | 15.675 | 933.65 / 1694.06 / 1695.46 | 9.29 / 179.9 / 225.23 | 224.15 | FAIL |
| 296 | 296/296 | 14.84 / 13.63 | **3999.21** | 15.622 | 916.04 / 1703.71 / 1705.37 | 9.55 / 179.89 / 206.15 | 244.84 | FAIL |

### Prefill & Decode by Context Depth — Thinking OFF
| Depth | Prompt Tok | Cold Prefill (tok/s) | Cold TTFT (s) | Cached TTFT (s) | Cached Hit % | Decode at Depth (tok/s) | ITL p50 / p95 (ms) | Peak GPU VRAM (GiB) |
|---|---|---|---|---|---|---|---|---|

