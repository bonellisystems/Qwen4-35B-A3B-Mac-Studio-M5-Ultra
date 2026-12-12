# Standard Benchmark Report: `wave11-m5u-af8g64-cpp20-24bb41d3` (mlx-community/Qwen4-35B-A3B-8bit)

## 1. Run Configuration
- **Timestamp**: 2026-12-12T15:05:33
- **Device**: Apple M5 Ultra (80-core GPU, 512.0 GiB unified memory, macOS 27.2.1 (26B131))
- **Engine**: `` (branch `?` @ `?`)
- **Model**: `mlx-community/Qwen4-35B-A3B-8bit` (``, max_pos=None, quant={})
- **KV Cache Quant**: INT8 | **Speculative / Flags**: dflash2+wave11+cpp20-kqueue
- **Sampling**: `{"temperature": 0.0, "top_p": null, "top_k": null, "min_p": null}` | **Prefix Caching**: ON

## 2. Speed, Concurrency & Goodput
### Concurrency Sweep — Thinking OFF
- **Goodput (TTFT p95 < 2s & per-stream > 15 tok/s)**: **280 streams**, **15.657 req/s**, 4008.1 agg tok/s (15.66 tok/s/stream, TTFT p95 1839.37 ms)

| Streams | OK | Per-Stream tok/s (mean / min) | Agg tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | ITL p50 / p95 / p99 (ms) | Peak GPU VRAM (GiB) | SLO |
|---|---|---|---|---|---|---|---|---|
| 1 | 1/1 | 260.36 / 260.36 | **241.13** | 0.942 | 81.38 / 81.38 / 81.38 | 0.03 / 16.6 / 18.47 | 180.38 | PASS |
| 16 | 16/16 | 101.95 / 96.03 | **1445.15** | 5.645 | 177.0 / 177.93 / 178.02 | 0.4 / 31.23 / 37.05 | 180.38 | PASS |
| 64 | 64/64 | 48.36 / 44.74 | **2701.22** | 10.552 | 360.77 / 466.06 / 466.59 | 1.6 / 66.26 / 70.14 | 180.55 | PASS |
| 128 | 128/128 | 30.74 / 27.79 | **3547.41** | 13.857 | 665.64 / 869.63 / 871.86 | 3.51 / 93.03 / 101.11 | 191.07 | PASS |
| 192 | 192/192 | 21.75 / 20.15 | **3798.96** | 14.840 | 658.61 / 1267.59 / 1268.9 | 5.9 / 123.0 / 138.68 | 206.6 | PASS |
| 256 | 256/256 | 16.85 / 15.67 | **3917.43** | 15.303 | 947.5 / 1604.98 / 1691.08 | 8.79 / 146.49 / 201.93 | 226.51 | PASS |
| 280 | 280/280 | 15.66 / 14.63 | **4008.1** | 15.657 | 947.43 / 1839.37 / 1840.87 | 9.51 / 160.75 / 201.86 | 248.41 | PASS |
| 296 | 296/296 | 14.64 / 13.66 | **3963.93** | 15.484 | 1242.14 / 1870.79 / 1954.9 | 9.96 / 173.68 / 304.21 | 261.24 | FAIL |
| 304 | 304/304 | 14.21 / 13.16 | **3956.21** | 15.454 | 1245.69 / 1901.02 / 2042.46 | 10.04 / 176.46 / 210.95 | 261.28 | FAIL |
| 312 | 312/312 | 14.13 / 13.12 | **4029.99** | 15.742 | 1241.1 / 2008.76 / 2010.94 | 11.25 / 172.7 / 192.55 | 243.0 | FAIL |
| 320 | 320/320 | 13.57 / 12.45 | **3977.74** | 15.538 | 1243.93 / 2055.02 / 2060.0 | 11.01 / 180.42 / 298.43 | 261.24 | FAIL |

### Prefill & Decode by Context Depth — Thinking OFF
| Depth | Prompt Tok | Cold Prefill (tok/s) | Cold TTFT (s) | Cached TTFT (s) | Cached Hit % | Decode at Depth (tok/s) | ITL p50 / p95 (ms) | Peak GPU VRAM (GiB) |
|---|---|---|---|---|---|---|---|---|

