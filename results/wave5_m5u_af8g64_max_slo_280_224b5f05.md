# Standard Benchmark Report: `m5u-af8g64-1x-384lane-bf16-v8` (mlx-community/Qwen4-35B-A3B-8bit)

## 1. Run Configuration
- **Timestamp**: 2026-12-12T03:10:50
- **Device**: Apple M5 Ultra (80-core GPU, 512.0 GiB unified memory, macOS 27.2.1 (26B131))
- **Engine**: `` (branch `?` @ `?`)
- **Model**: `mlx-community/Qwen4-35B-A3B-8bit` (``, max_pos=None, quant={})
- **KV Cache Quant**: BF16 | **Speculative / Flags**: default
- **Sampling**: `{"temperature": 0.0, "top_p": null, "top_k": null, "min_p": null}` | **Prefix Caching**: ON

## 2. Speed, Concurrency & Goodput
### Concurrency Sweep — Thinking OFF
- **Goodput (TTFT p95 < 2s & per-stream > 15 tok/s)**: **280 streams**, **15.326 req/s**, 3923.53 agg tok/s (15.45 tok/s/stream, TTFT p95 1833.09 ms)

| Streams | OK | Per-Stream tok/s (mean / min) | Agg tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | ITL p50 / p95 / p99 (ms) | Peak GPU VRAM (GiB) | SLO |
|---|---|---|---|---|---|---|---|---|
| 1 | 1/1 | 237.71 / 237.71 | **221.99** | 0.867 | 79.63 / 79.63 / 79.63 | 0.04 / 15.91 / 17.51 | 85.79 | PASS |
| 64 | 64/64 | 48.04 / 42.98 | **2664.17** | 10.407 | 477.86 / 614.44 / 615.06 | 1.49 / 66.88 / 74.35 | 94.28 | PASS |
| 128 | 128/128 | 29.36 / 27.15 | **3352.24** | 13.095 | 737.65 / 1001.8 / 1002.68 | 3.31 / 95.04 / 104.41 | 105.58 | PASS |
| 192 | 192/192 | 21.53 / 20.01 | **3748.16** | 14.641 | 662.17 / 1380.72 / 1382.35 | 5.68 / 122.37 / 139.54 | 119.61 | PASS |
| 256 | 256/256 | 16.59 / 15.44 | **3873.1** | 15.129 | 948.17 / 1700.78 / 1804.25 | 8.05 / 149.79 / 177.63 | 136.27 | PASS |
| 280 | 280/280 | 15.45 / 14.26 | **3923.53** | 15.326 | 950.37 / 1833.09 / 1834.83 | 8.66 / 160.44 / 190.78 | 150.23 | PASS |
| 288 | 288/288 | 14.76 / 13.68 | **3878.61** | 15.151 | 950.02 / 1837.71 / 1839.59 | 9.81 / 164.59 / 182.06 | 163.09 | FAIL |
| 296 | 296/296 | 14.2 / 13.18 | **3834.06** | 14.977 | 1248.45 / 1881.85 / 1966.74 | 9.13 / 180.52 / 197.25 | 176.18 | FAIL |

### Prefill & Decode by Context Depth — Thinking OFF
| Depth | Prompt Tok | Cold Prefill (tok/s) | Cold TTFT (s) | Cached TTFT (s) | Cached Hit % | Decode at Depth (tok/s) | ITL p50 / p95 (ms) | Peak GPU VRAM (GiB) |
|---|---|---|---|---|---|---|---|---|

