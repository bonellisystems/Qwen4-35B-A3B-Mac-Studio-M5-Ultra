# Standard Benchmark Report: `wave19_m5u_plain8_cpp20_max_slo_clean_56f96d3d` (bonelli/Qwen4-35B-A3B-M5-PLAIN8)

## 1. Run Configuration
- **Timestamp**: 2026-12-14T00:38:57
- **Device**: Apple M5 Ultra (80-core GPU, 512.0 GiB unified memory, macOS 27.2.1 (26B131))
- **Engine**: `~/bonelli-splash-m5/build/splash` (branch `m5-ultra-max` @ `56f96d3d`)
- **Model**: `bonelli/Qwen4-35B-A3B-M5-PLAIN8` (`~/models/qwen4/bonelli--Qwen4-35B-A3B-M5-PLAIN8`, max_pos=1048576, quant={"bits": 8, "group_size": 64, "mode": "affine", "per_tensor_variants": [{"mode": "affine", "bits": 8, "group_size": 64}]})
- **KV Cache Quant**: INT8 | **Speculative / Flags**: DFlash2-4row-causal-tiered + PLAIN8-NAX-W19 + q8only-HC + g4_m64-MoE + M32-fused-sparse + GDN-r4 + laneCap4-lock
- **Sampling**: `{"temperature": 0.0, "top_p": null, "top_k": null, "min_p": null}` | **Prefix Caching**: ON

## 2. Speed, Concurrency & Goodput
### Concurrency Sweep — Thinking OFF
- **Goodput (TTFT p95 < 2s & per-stream > 15 tok/s)**: **368 streams**, **19.265 req/s**, 4931.7 agg tok/s (15.0 tok/s/stream, TTFT p95 1921.1 ms)

| Streams | OK | Per-Stream tok/s (mean / min) | Agg tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | ITL p50 / p95 / p99 (ms) | Peak GPU VRAM (GiB) | SLO |
|---|---|---|---|---|---|---|---|---|
| 352 | 352/352 | 15.11 / 13.44 | **4601.38** | 17.974 | 1483.73 / 2770.54 / 2774.97 | 11.87 / 165.4 / 183.99 | 159.67 | FAIL |
| 356 | 356/356 | 15.27 / 14.12 | **4923.11** | 19.231 | 1379.24 / 1846.07 / 1848.09 | 11.94 / 169.12 / 190.46 | 184.82 | PASS |
| 360 | 360/360 | 15.26 / 13.93 | **4928.84** | 19.253 | 1356.07 / 1856.76 / 1859.36 | 12.5 / 167.26 / 200.14 | 210.2 | PASS |
| 364 | 364/364 | 14.98 / 13.79 | **4917.16** | 19.208 | 1325.74 / 1821.35 / 1901.36 | 12.38 / 169.07 / 206.33 | 235.93 | FAIL |
| 368 | 368/368 | 15.0 / 13.65 | **4931.7** | 19.265 | 1295.53 / 1921.1 / 1923.26 | 12.67 / 170.68 / 195.71 | 261.8 | PASS |

### Prefill & Decode by Context Depth — Thinking OFF
| Depth | Prompt Tok | Cold Prefill (tok/s) | Cold TTFT (s) | Cached TTFT (s) | Cached Hit % | Decode at Depth (tok/s) | ITL p50 / p95 (ms) | Peak GPU VRAM (GiB) |
|---|---|---|---|---|---|---|---|---|

