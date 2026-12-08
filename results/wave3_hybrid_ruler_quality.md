# Standard Benchmark Report: `qwen4-hybrid-bf16-mxfp8-ruler-quality` (qwen4-35b-a3b)

## 1. Run Configuration
- **Timestamp**: 2026-12-07T16:31:19
- **Device**: Apple M5 Ultra (80-core GPU, 512.0 GiB unified memory, macOS 27.2.1 (26B131))
- **Engine**: `` (branch `?` @ `?`)
- **Model**: `qwen4-35b-a3b` (``, max_pos=None, quant={})
- **KV Cache Quant**: BF16 | **Speculative / Flags**: default
- **Sampling**: `{"temperature": 0.0, "top_p": null, "top_k": null, "min_p": null}` | **Prefix Caching**: ON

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
- **Long Output (Thinking OFF, cap 4096)**: 4096 tok (251.27 tok/s, finish=length), 16-gram repeat=0.0, max_consec_line=1 -> **PASS**
- **Long Output (Thinking ON, cap 4096)**: 4096 tok (154.76 tok/s, finish=length), 16-gram repeat=0.0, max_consec_line=1 -> **PASS**

