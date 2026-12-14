# Standard Benchmark Report: `wave18_m5u_plain8_cpp20_max_slo_clean_8fd077bc` (bonelli/Qwen4-35B-A3B-M5-PLAIN8)

## 1. Run Configuration
- **Timestamp**: 2026-12-13T19:17:08
- **Device**: Apple M5 Ultra (80-core GPU, 512.0 GiB unified memory, macOS 27.2.1 (26B131))
- **Engine**: `/Users/michaeldeblok/bonelli-splash-m5/build/splash` (branch `m5-ultra-max` @ `8fd077bc`)
- **Model**: `bonelli/Qwen4-35B-A3B-M5-PLAIN8` (`/Users/michaeldeblok/models/qwen4/bonelli--Qwen4-35B-A3B-M5-PLAIN8`, max_pos=1048576, quant={"bits": 8, "group_size": 64, "mode": "affine", "per_tensor_variants": [{"mode": "affine", "bits": 8, "group_size": 64}]})
- **KV Cache Quant**: INT8 | **Speculative / Flags**: DFlash2-4row-causal + PLAIN8-NAX-W18 + sg_m16 + M32-fused-sparse
- **Sampling**: `{"temperature": 0.0, "top_p": null, "top_k": null, "min_p": null}` | **Prefix Caching**: ON

## 2. Speed, Concurrency & Goodput
### Concurrency Sweep — Thinking OFF
- **Goodput (TTFT p95 < 2s & per-stream > 15 tok/s)**: **324 streams**, **17.395 req/s**, 4453.03 agg tok/s (15.13 tok/s/stream, TTFT p95 1717.39 ms)

| Streams | OK | Per-Stream tok/s (mean / min) | Agg tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | ITL p50 / p95 / p99 (ms) | Peak GPU VRAM (GiB) | SLO |
|---|---|---|---|---|---|---|---|---|
| 320 | 320/320 | 14.89 / 13.6 | **4218.14** | 16.477 | 1344.12 / 2522.84 / 2524.16 | 10.29 / 177.95 / 210.55 | 149.03 | FAIL |
| 324 | 324/324 | 15.13 / 14.06 | **4453.03** | 17.395 | 917.62 / 1717.39 / 1718.92 | 11.38 / 171.56 / 207.08 | 171.94 | PASS |
| 328 | 328/328 | 14.85 / 13.73 | **4426.59** | 17.291 | 1360.12 / 1738.37 / 1740.33 | 10.63 / 178.76 / 230.95 | 195.09 | FAIL |
| 332 | 332/332 | 14.76 / 13.56 | **4442.91** | 17.355 | 1236.16 / 1730.74 / 1732.73 | 10.94 / 181.57 / 199.33 | 218.57 | FAIL |

### Prefill & Decode by Context Depth — Thinking OFF
| Depth | Prompt Tok | Cold Prefill (tok/s) | Cold TTFT (s) | Cached TTFT (s) | Cached Hit % | Decode at Depth (tok/s) | ITL p50 / p95 (ms) | Peak GPU VRAM (GiB) |
|---|---|---|---|---|---|---|---|---|

