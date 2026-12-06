# Standard Benchmark Report: `qwen4-splash177-mxfp8-d1-full` (qwen4-35b-a3b)

## 1. Run Configuration
- **Timestamp**: 2026-12-06T12:10:26
- **Device**: Apple M5 Ultra (80-core GPU, 512.0 GiB unified memory, macOS 27.2.1 (26B131))
- **Engine**: `` (branch `?` @ `?`)
- **Model**: `qwen4-35b-a3b` (``, max_pos=None, quant={})
- **KV Cache Quant**: BF16 | **Speculative / Flags**: default
- **Sampling**: `{"temperature": 0.0, "top_p": null, "top_k": null, "min_p": null}` | **Prefix Caching**: ON

## 2. Speed, Concurrency & Goodput
### Concurrency Sweep — Thinking OFF
- **Goodput (TTFT p95 < 2s & per-stream > 15 tok/s)**: **8 streams**, **1.670 req/s**, 855.21 agg tok/s (116.18 tok/s/stream, TTFT p95 225.74 ms)

| Streams | OK | Per-Stream tok/s (mean / min) | Agg tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | ITL p50 / p95 / p99 (ms) | Peak GPU VRAM (GiB) | SLO |
|---|---|---|---|---|---|---|---|---|
| 1 | 1/1 | 277.36 / 277.36 | **267.76** | 0.523 | 68.91 / 68.91 / 68.91 | 0.03 / 14.3 / 14.69 | 62.86 | PASS |
| 2 | 2/2 | 213.45 / 213.16 | **398.99** | 0.779 | 115.84 / 163.32 / 167.54 | 0.04 / 17.79 / 18.53 | 63.3 | PASS |
| 4 | 4/4 | 174.04 / 167.65 | **657.89** | 1.285 | 188.35 / 188.74 / 188.79 | 0.08 / 23.35 / 24.12 | 64.29 | PASS |
| 8 | 8/8 | 116.18 / 111.99 | **855.21** | 1.670 | 225.28 / 225.74 / 225.81 | 0.15 / 34.49 / 35.61 | 66.06 | PASS |

### Concurrency Sweep — Thinking ON
- **Goodput (TTFT p95 < 2s & per-stream > 15 tok/s)**: **8 streams**, **0.770 req/s**, 789.03 agg tok/s (105.04 tok/s/stream, TTFT p95 214.07 ms)

| Streams | OK | Per-Stream tok/s (mean / min) | Agg tok/s | Req/s | TTFT p50 / p95 / p99 (ms) | ITL p50 / p95 / p99 (ms) | Peak GPU VRAM (GiB) | SLO |
|---|---|---|---|---|---|---|---|---|
| 1 | 1/1 | 242.13 / 242.13 | **238.72** | 0.233 | 63.7 / 63.7 / 63.7 | 0.04 / 14.14 / 14.57 | 66.16 | PASS |
| 2 | 2/2 | 205.82 / 205.36 | **399.44** | 0.390 | 115.4 / 162.15 / 166.31 | 0.04 / 17.19 / 17.81 | 66.17 | PASS |
| 4 | 4/4 | 154.58 / 143.27 | **568.48** | 0.555 | 185.04 / 185.47 / 185.52 | 0.08 / 22.65 / 23.43 | 66.88 | PASS |
| 8 | 8/8 | 105.04 / 100.36 | **789.03** | 0.770 | 213.6 / 214.07 / 214.07 | 0.18 / 34.04 / 35.0 | 68.34 | PASS |

### Prefill & Decode by Context Depth — Thinking OFF
| Depth | Prompt Tok | Cold Prefill (tok/s) | Cold TTFT (s) | Cached TTFT (s) | Cached Hit % | Decode at Depth (tok/s) | ITL p50 / p95 (ms) | Peak GPU VRAM (GiB) |
|---|---|---|---|---|---|---|---|---|
| 0 | 60 | 1689.5 | 0.0355 | — | — | 281.18 | 0.04 / 14.12 | 68.34 |
| 16384 | 16298 | 8344.4 | 1.9532 | 0.5192 | 75% | 265.8 | 0.03 / 15.01 | 68.64 |
| 32768 | 32589 | 7967.8 | 4.0901 | 0.5513 | 88% | 259.25 | 0.03 / 15.21 | 69.42 |
| 65536 | 65415 | 7621.1 | 8.5834 | 0.5993 | 94% | 233.26 | 0.04 / 15.46 | 71.04 |
| 131072 | 130811 | 7233.6 | 18.0837 | 0.096 | 100% | 231.24 | 0.03 / 15.94 | 73.97 |
| 262144 | 261662 | 6733.7 | 38.8586 | 0.1735 | 100% | 227.98 | 0.03 / 16.4 | 79.35 |
| 524288 | 523702 | 6033.8 | 86.7952 | 1.0177 | 99% | 228.86 | 0.03 / 17.64 | 89.87 |

### Prefill & Decode by Context Depth — Thinking ON
| Depth | Prompt Tok | Cold Prefill (tok/s) | Cold TTFT (s) | Cached TTFT (s) | Cached Hit % | Decode at Depth (tok/s) | ITL p50 / p95 (ms) | Peak GPU VRAM (GiB) |
|---|---|---|---|---|---|---|---|---|
| 0 | 59 | 1681.6 | 0.0351 | — | — | 247.04 | 0.04 / 14.06 | 90.22 |
| 16384 | 16297 | 8322.5 | 1.9582 | 0.5203 | 75% | 246.67 | 0.03 / 15.29 | 90.73 |
| 32768 | 32588 | 7980.8 | 4.0833 | 0.548 | 88% | 255.91 | 0.03 / 15.28 | 91.63 |
| 65536 | 65414 | 7621.8 | 8.5825 | 0.5966 | 94% | 241.41 | 0.03 / 15.5 | 93.25 |

## 4. Hardware & Memory Limits
- **Peak GPU VRAM (In Use)**: 93.37 GiB (Alloc: 93.44 GiB)
- **Peak Server RSS**: None GiB
- **Max Swap Delta**: 0.0 MiB (0 MiB = zero swap spill)
- **OOM / Context Limit Hit**: `[]`

## 5. Accuracy & Quality
### RULER Long-Context Recall
| Depth | Multi-Needle (4) | Aggregation (3) | Multi-Hop QA | Overall |
|---|---|---|---|---|
| 16384 | 4/4 (100.0%) | 3/3 (near 3/3) | PASS | **100.0%** |
| 32768 | 4/4 (100.0%) | 3/3 (near 3/3) | PASS | **100.0%** |
| 65536 | 4/4 (100.0%) | 3/3 (near 3/3) | PASS | **100.0%** |
| 131072 | 4/4 (100.0%) | 2/3 (near 3/3) | PASS | **88.9%** |

### Perplexity & KL-Divergence: supported=False, PPL=None, mean_NLL=None, KL_vs_base=None, top1_agree=None

### Structured Output & Tool Calling (native grammar: True)
| Mode & Context | JSON Schema Adherence | Tool Calling Adherence |
|---|---|---|
| off_short | 3/3 (100.0%) | 2/2 (100.0%) |
| off_long | 3/3 (100.0%) | 2/2 (100.0%) |
| on_short | 3/3 (100.0%) | 2/2 (100.0%) |
| on_long | 3/3 (100.0%) | 2/2 (100.0%) |

### Spot Checks & Long-Output (4K-8K+) Degeneration Check
- **Spot Checks (Thinking OFF)**: 6/6 passed
- **Spot Checks (Thinking ON)**: 6/6 passed
- **Long Output (Thinking OFF, cap 4096)**: 4096 tok (306.02 tok/s, finish=length), 16-gram repeat=0.0, max_consec_line=1 -> **PASS**
- **Long Output (Thinking ON, cap 4096)**: 4096 tok (216.32 tok/s, finish=length), 16-gram repeat=0.0, max_consec_line=1 -> **PASS**

