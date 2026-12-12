# Standard Benchmark Report: `wave11-m5u-af8g64-cpp20-340g-24bb41d3` (mlx-community/Qwen4-35B-A3B-8bit)

## 1. Run Configuration
- **Timestamp**: 2026-12-12T15:12:14
- **Device**: Apple M5 Ultra (80-core GPU, 512.0 GiB unified memory, macOS 27.2.1 (26B131))
- **Engine**: `` (branch `?` @ `?`)
- **Model**: `mlx-community/Qwen4-35B-A3B-8bit` (``, max_pos=None, quant={})
- **KV Cache Quant**: INT8 | **Speculative / Flags**: dflash2+wave11+cpp20-kqueue+340G
- **Sampling**: `{"temperature": 0.0, "top_p": null, "top_k": null, "min_p": null}` | **Prefix Caching**: ON

## 2. Speed, Concurrency & Goodput
### Concurrency Sweep — Thinking OFF
- **Goodput (TTFT p95 < 2s & per-stream > 15 tok/s)**: **288 streams**, **15.482 req/s**, 3963.29 agg tok/s (15.07 tok/s/stream, TTFT p95 1844.52 ms)

| Streams | OK | Per-Stream tok/s (mean / min) | Agg tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | ITL p50 / p95 / p99 (ms) | Peak GPU VRAM (GiB) | SLO |
|---|---|---|---|---|---|---|---|---|
| 256 | 256/256 | 16.52 / 15.23 | **3783.9** | 14.781 | 1326.21 / 2201.01 / 2305.5 | 8.57 / 157.15 / 194.83 | 131.81 | FAIL |
| 280 | 280/280 | 15.51 / 14.43 | **3965.17** | 15.489 | 957.35 / 1843.5 / 1845.29 | 9.67 / 161.98 / 185.7 | 153.78 | PASS |
| 288 | 288/288 | 15.07 / 14.01 | **3963.29** | 15.482 | 958.29 / 1844.52 / 1846.33 | 9.47 / 170.19 / 206.57 | 174.67 | PASS |
| 296 | 296/296 | 14.7 / 13.71 | **3988.81** | 15.581 | 1240.05 / 1819.6 / 1902.57 | 9.79 / 174.92 / 217.47 | 196.0 | FAIL |
| 304 | 304/304 | 14.32 / 13.37 | **3999.01** | 15.621 | 1241.21 / 1841.3 / 1970.57 | 10.05 / 178.15 / 231.53 | 217.9 | FAIL |
| 312 | 312/312 | 14.02 / 13.0 | **3989.37** | 15.584 | 1240.79 / 2012.34 / 2013.94 | 10.65 / 179.42 / 239.75 | 240.4 | FAIL |

### Prefill & Decode by Context Depth — Thinking OFF
| Depth | Prompt Tok | Cold Prefill (tok/s) | Cold TTFT (s) | Cached TTFT (s) | Cached Hit % | Decode at Depth (tok/s) | ITL p50 / p95 (ms) | Peak GPU VRAM (GiB) |
|---|---|---|---|---|---|---|---|---|

