# Qwen4-35B-A3B on Apple Mac Studio M5 Ultra (512 GiB)

**Zero-loss precision (`BF16` KV cache & activations, `FP32` Gated DeltaNet states, exact cached states, full-row DFlash2 verification), Opt-In Neural Recurrent Looping (`T=2` 56 layers & `T=3` 72 layers, `0` LoRAs), True `1.00M`-Token Context (`1,004,650` prompt tokens, `3/3` needles, `162 ms` warm TTFT, `0.0 MiB` swap delta), `1,054.8 tok/s` 2× Co-Resident Concurrency, and Live-Verified Nighttime Dreaming (Tiers 1 + 2 + 3).**

Every benchmark on this page was run natively on a single **Apple Mac Studio M5 Ultra (`Mac17,15`, 80-core GPU, 512 GiB Unified Memory, macOS 27.2.1 `26B131`)** using **`Splash 1.7.7` (Metal 4.1)** + **`Duckets/Qwen4-35B-A3B-Splash-8bit`** (native M5 hardware `MXFP8` `gs=32` MoE/PLE + `8-bit affine` `gs=64` attention + unquantized `BF16` Vision) + **`RadixArk/Qwen4-35B-A3B-Dflash2`** block-diffusion speculative drafter + **`sliderforthewin/Looped-Qwen4-35B-A3B` (`v1.0`)**.

All open benchmark harnesses and Apple Silicon IOReport/SMC thermal tooling are published separately at **[bonellisystems/openllms-bench](https://github.com/bonellisystems/openllms-bench)**.

---

## Executive Highlights

| Dimension | Measured Result (Apple Mac Studio M5 Ultra, 512 GiB) |
|---|---|
| **51-Check Programmatic Intelligence Gate** | **`51 / 51 (100.0%)`** on **`d=1`**, **`Looped T=2`**, AND **`Looped T=3`** (`0` LLM judges) |
| **OpenLLMs Intelligence Index v1 (`1,108` items)** | **`82.03 / 100`** (`d=1`, `high`, `tb=28K`) · **`82.15 / 100`** (**`Looped T=3`**, `high`, `tb=28K`) |
| **AIME 2025 / AIME 2026** | **`96.67%`** (`29/30`) AIME 25 · **`86.67%`** (`26/30`) AIME 26 (**`91.67%` combined `55/60`**) |
| **HumanEval-164 Rush (`c=8`)** | **`96.34%`** (`158/164`) in **`112.0s`** at **`775.9 comp tok/s`** (`0` leaks, `0` empty) |
| **APPS-Competition Loop Gain** | **`43.33%`** (`d=1`) → **`50.00%`** (**`+6.67 pp`** with `Looped T=3`, using fewer tokens) |
| **Tool-Calling & Grammar Conformance** | **`5/5` (`7/7`) `tool_audit` PASS** (OpenAI + Anthropic, `0` leaks) · **`12/12` JSON** · **`8/8` Tools** |
| **Single-Stream Peak Decode (`c=1`)** | **`361.6 tok/s`** Code · **`362.7 tok/s`** JSON · **`320.3 tok/s`** Agentic · **`266.4 tok/s`** Thinking |
| **Peak Cold Prefill** | **`8,344.4 tok/s`** at `16K` · **`7,233.6 tok/s`** at `131K` · **`6,033.8 tok/s`** at `524K` |
| **True `1.00M` Context (`1,004,650` tok)** | **`5,178.2 tok/s`** cold (`194.0s`) · **`162 ms`** warm (`99.993%` hit) · **`280.5 tok/s`** decode · **`3/3 (100%)`** needles · **`78.4 GiB`** VRAM · **`0.0 MiB`** swap delta |
| **RULER Long-Context Recall** | **`100.0%`** at `16K`, `32K`, `65K` · **`88.9%`** at `131K` (`4/4` needles, `3/3` near AGG, QA PASS) |
| **Peak Aggregate Concurrency (2× Co-Resident)** | **`1,054.8 tok/s`** OFF (`16/16` **SLO PASS**, `671 ms` p95 TTFT) · **`958.0 tok/s`** ON (`16/16` **SLO PASS**, `561 ms` p95 TTFT) · `122–134 GiB` VRAM |
| **Sustained Thermal Efficiency** | **`71.7–73.2 W`** mean GPU across `90–156 min` continuous 100%-busy runs · **`75.2–76.0 °C`** peak HID die · **`0.0%` throttled (`NOT CAPPED`)** |
| **Nighttime Dreaming (Tiers 1 + 2 + 3)** | Tier 1 (`0.0s` downtime) + Tier 2 (`0.0s` downtime, `436.9 tok/s` live canary) + Tier 3 (`3/3` live verification: refusal, `51/51` promotion, forced-regression rollback) |

---

## 1. Zero-Loss Quant Shootout & Critical Runtime Configuration

To guarantee **zero intelligence degradation**, we evaluated four top lossless/near-lossless builds on the exact same 51-check programmatic intelligence suite (`8` live-executed Python tasks, `10` exact multi-step math tasks, `12` hard STEM/CS MCQs, `8` strict format/IF checks, `6` tool calling + abstention checks, `1` synthetic vision check, `6` multi-needle checks across `27K` and `80K`) plus `tool_audit.py`:

| Model Pack & Format | Engine | `d=1` Non-Think | `d=1` Think (`high`) | `Looped T=2` Think | `Looped T=3` Think | Code (`tok/s`) | JSON (`tok/s`) | Think (`tok/s`) | `27K` Prefill (`tok/s`) | `tool_audit` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`Duckets/Qwen4-35B-A3B-Splash-8bit`** *(M5 hardware `MXFP8 gs=32` MoE/PLE + `8-bit gs=64` attn + `BF16` Vision + DFlash2)* | **Splash 1.7.7** (`--verify-rows all`) | **`48/51`** (`94.1%`) | **`51/51 (100.0%)`** | **`51/51 (100.0%)`** | **`51/51 (100.0%)`** | **`361.6`** | **`362.7`** | **`266.4`** | **`7,697`** | **`5/5` PASS** |
| `mlx-community/Qwen4-35B-A3B-8bit` *(`8-bit affine gs=64` + `BF16` Vision + DFlash2)* | Splash 1.7.7 (`--verify-rows all`) | `46/51` (`90.2%`) | `51/51 (100.0%)` | `50/51` (`98.0%`) | — | `344.0` | `364.9` | `236.8` | `7,807` | `5/5` PASS |
| `ian139/Qwen4-35B-A3B-MLX-8bit-gs32` *(`8-bit affine gs=32` + DFlash2)* | Splash 1.7.7 (`--verify-rows all`) | `45/51` (`88.2%`) | `51/51 (100.0%)` | `50/51` (`98.0%`) | — | `252.0` | `278.4` | `193.6` | `7,822` | `5/5` PASS |
| `Qwen/Qwen4-35B-A3B` *(Official unquantized `BF16` + native MTP)* | Sushi `v1.9.2` (`mlx 0.32.3`, `nax on`) | `49/51` (`96.1%`) | — | `47/51` (`92.2%`, non-think) | `49/51` (`96.1%`, non-think) | `72.5` | `76.1` | `55.9` | `2,421` | `5/5` PASS |

*Notes on additional MLX community builds evaluated:*
- `NovaeonStudio/Qwen4-35B-A3B-oQ8-fp16-mtp` (stores `q_norm.weight` in `fp16` with `auto_map` custom tokenizer code) and `AutomatosX/AX-Qwen4-35B-A3B-MLX-AXQ-MXFP8-MTP` (stores unquantized `BF16` PLE shards) target oMLX rather than Splash's Metal 4.1 loader.
- `ian139/Qwen4-35B-A3B-MLX-8bit-gs32` required patching `model_type: qwen4_exp` → `qwen4_moe` and adding Splash tokenizer metadata, and ran ~30% slower on decode while scoring lower in both non-thinking (`45/51`) and `Looped T=2` (`50/51`).
- **`Duckets/Qwen4-35B-A3B-Splash-8bit`** (converted cleanly with `mlx_vlm 0.8.1` + Unsloth `patch_qwen4_moe()`) is the **only** quant to score **`51/51 (100.0%)`** across **`d=1`**, **`Looped T=2`**, and **`Looped T=3`**, achieves the highest non-thinking score of any MLX quant (`48/51`), and runs **`5.0×` faster on decode** and **`3.2×` faster on prefill** than unquantized `BF16` on Sushi.

### Mandatory Zero-Loss Splash 1.7.7 Runtime Flags

Default Splash optimizes for low-RAM Macs (`--kv-format int8`, `--cached-states int8`, `--activations auto`, `--verify-rows auto`, no `--thinking-token-budget`). On a 512 GiB Mac Studio M5 Ultra, **always** pass:

```bash
--weights original \
--kv-format bf16 \
--state-format fp32 \
--cached-states exact \
--activations bf16 \
--ple-memory off \
--expert-memory off \
--max-context 1048576 \
--verify-rows all \
--thinking-token-budget 28672 \
--sampling-default temperature=1.0 \
--sampling-default top_p=0.95 \
--sampling-default top_k=20
```

Why each flag matters empirically:
1. **`--verify-rows all` + `--activations bf16` + `--kv-format bf16` + `--state-format fp32` + `--cached-states exact`**: Running `--verify-rows auto` dipped `d=1` (`50/51`) and `Looped T=3` (`50/51`); full-row verification + `BF16`/`FP32` exact state locked **`51/51 (100.0%)`** across **`d=1`**, **`T=2`**, and **`T=3`**.
2. **`--thinking-token-budget 28672` (with `max_tokens=32768`)**: Without a native thinking reserve, `81 / 1,108` hard OpenLLMs IQ v1 items (`22/30` APPS-Competition, `14/60` AIME, `32/198` GPQA) hit `16,384` tokens mid-`<think>` and returned empty answers (`78` empty replies → `75.00 / 100`). Enabling `--thinking-token-budget 28672` gracefully closes `</think>` with a guaranteed `4,096`-token final-answer reserve — dropping empty replies from **`78 → 0`** and lifting the Composite Index by **`+7.03` to `+7.15` points** (`75.00 → 82.03` on `d=1`, **`82.15`** on `Looped T=3`)!

---

## 2. Full 1,108-Item OpenLLMs Intelligence Index v1 & Quality Audits

All three full 1,108-item Tier 1 runs used the exact open harness (`openllms-bench/benchmarks/iq_standard.py`, `seed=42`, `c=8`, official Qwen4 thinking card `temperature=1.0, top_p=0.95, top_k=20`, `effort=high`) with continuous Apple Silicon IOReport/SMC telemetry:

| Benchmark Pillar (Items) | `d=1` (`high`, `16K`, no budget) | `d=1` (`high`, `32K / tb=28K`) | **`Looped T=3`** (`high`, `32K / tb=28K`) | Delta (`T=3` vs `d=1` `tb=28K`) |
|---|---:|---:|---:|---:|
| **Composite Intelligence Index (7 Pillars)** | `75.00 / 100` | **`82.03 / 100`** | **`82.15 / 100`** | **`+0.12`** (`+7.15` vs `16K`) |
| **HumanEval-164 Rush** (`164`, solo `c=8`) | `94.51%` (`178s`, `665 tok/s`) | **`96.34%`** (`112s`, **`775.9 tok/s`**) | **`96.34%`** (`298s`, `349.3 tok/s`) | `0.00 pp` |
| **APPS-Competition** (`30`, hard coding) | `26.67%` (`22` cut) | `43.33%` (`13/30`) | **`50.00%`** (`15/30`, `-3.0%` tokens) | **`+6.67 pp`** |
| **AIME 2025 + 2026** (`60`, competition math) | `73.33%` (`14` cut) | **`91.67%`** (`96.67%` / `86.67%`) | `90.00%` (`93.33%` / `86.67%`) | `-1.67 pp` |
| **GPQA Diamond** (`198`, graduate STEM) | `77.27%` (`32` cut) | **`86.87%`** (`172/198`) | **`86.87%`** (`172/198`) | `0.00 pp` |
| **MMLU-Pro** (`200` stratified) | `86.00%` (`4` cut) | **`87.00%`** | `85.50%` | `-1.50 pp` |
| **BFCL v3** (`256` stratified tool calling) | `83.14%` | `82.35%` | `82.35%` | `0.00 pp` |
| **IFEval** (`200`, strict + loose IF) | `84.10%` (`9` cut) | **`86.65%`** | `83.98%` | `-2.67 pp` |
| **Empty Replies / DSML Leaks** | `78` empty / `0` leaks | **`0` empty / `0` leaks** | **`0` empty / `0` leaks** | **`0` leaks** |
| **Wall Time & Sustained Throughput** | `69.6 min` (`664.2 comp tok/s`) | **`90.0 min`** (**`659.9 comp tok/s`**) | `156.0 min` (`391.5 comp tok/s`) | — |
| **Thermal (Mean GPU / Peak Die / % Cap)** | `74.0 W` / `75.2 °C` / `0.0%` | **`73.2 W` / `75.2 °C` / `0.0%`** | **`71.7 W` / `76.0 °C` / `0.0%`** | **`NOT CAPPED`** |

*Artifact files:* [`iq_v1_qwen4-35b-a3b-mxfp8-d1-high-tb28k.json`](results/iq_v1_qwen4-35b-a3b-mxfp8-d1-high-tb28k.json), [`iq_v1_qwen4-35b-a3b-mxfp8-loop_t3-high-tb28k.json`](results/iq_v1_qwen4-35b-a3b-mxfp8-loop_t3-high-tb28k.json), [`iq_v1_qwen4-35b-a3b-mxfp8-d1-high.json`](results/iq_v1_qwen4-35b-a3b-mxfp8-d1-high.json).

### RULER Long-Context Recall, Structured Output & 4K Degeneration Check

From [`standard_qwen4_mxfp8_d1_full.json`](results/standard_qwen4_mxfp8_d1_full.json):
- **RULER (`16K – 131K`):**
  - `16K`: **`100.0%`** (`4/4` Multi-Needle, `3/3` Exact Aggregation, Multi-Hop QA PASS)
  - `32K`: **`100.0%`** (`4/4` Multi-Needle, `3/3` Exact Aggregation, Multi-Hop QA PASS)
  - `65K`: **`100.0%`** (`4/4` Multi-Needle, `3/3` Exact Aggregation, Multi-Hop QA PASS)
  - `131K`: **`88.9%`** (`4/4` Multi-Needle, `2/3` Exact / `3/3` Near Aggregation, Multi-Hop QA PASS)
- **Structured Output & Tool Calling (`standard_bench`):** **`12 / 12 (100.0%)` JSON Schema**, **`8 / 8 (100.0%)` Tool Calling** (short & long, Thinking OFF & ON).
- **Spot Checks & 4,096-Token Long-Output Degeneration:** **`12 / 12` Spot Checks PASS**; **`2 / 2` 4K Long-Output PASS** with **`0.0000` 16-gram repeat rate** (`max_consec_line=1`) at **`306.0 tok/s`** (OFF) and **`216.3 tok/s`** (ON).

---

## 3. Single-User Interactive Speed (`c=1` 5-Workloads, 3-Rep Median)

Measured via `openllms-bench/benchmarks/c1_five_workloads.py` (`0` leaks across all runs; [`c1_qwen4_mxfp8_d1_5workloads.json`](results/c1_qwen4_mxfp8_d1_5workloads.json) & [`c1_qwen4_mxfp8_loop_t2_5workloads.json`](results/c1_qwen4_mxfp8_loop_t2_5workloads.json)):

| Workload (`c=1`, 3-rep median) | `d=1` OFF (`tok/s` / TTFT) | `d=1` Low (`tok/s` / TTFT) | `d=1` Max (`tok/s` / TTFT) | `Looped T=2` OFF (`tok/s`) | `Looped T=2` Low (`tok/s`) | `Looped T=2` Max (`tok/s`) |
|---|---:|---:|---:|---:|---:|---:|
| **Prose** | `164.1` (`21.2 ms`) | `164.6` (`21.2 ms`) | `201.4` (`21.6 ms`) | `125.9` | `127.6` | `146.5` |
| **Code** | **`341.7`** (`21.5 ms`) | **`271.5`** (`32.5 ms`) | `194.4` (`21.6 ms`) | **`260.5`** | `213.4` | `150.0` |
| **Chat** | `227.9` (`16.8 ms`) | `177.6` (`16.3 ms`) | `193.6` (`17.0 ms`) | `169.8` | `139.6` | `157.1` |
| **JSON** | `190.1` (`36.6 ms`) | `185.3` (`39.2 ms`) | `185.0` (`39.2 ms`) | `144.2` | `149.3` | `126.7` |
| **Agentic (Tool Use)** | **`320.3`** (`62.0 ms`) | `198.1` (`45.5 ms`) | **`259.6`** (`43.8 ms`) | *single-burst* | **`238.4`** | `188.7` |

*In `bench_qwen4_51.py` 512–768 token snapshots, `d=1` peaks at **`361.6 tok/s`** Code, **`362.7 tok/s`** JSON, and **`266.4 tok/s`** Thinking; `Looped T=2` delivers **`254.1 / 274.5 / 201.6 tok/s`**; `Looped T=3` delivers **`197.9 / 208.6 / 168.2 tok/s`**.*

---

## 4. Concurrency Scaling, True `1.00M` Context & Thermal Telemetry

### 4A. Concurrency & Goodput SLO (`TTFT p95 < 2s` & `per-stream > 15 tok/s`)

1× Splash (`--max-concurrent-requests 8`, ~`63–68 GiB` VRAM) and 2× Co-Resident Splash (`:8896` + `:8897` behind [`router/qwen4_m5_router.py`](router/qwen4_m5_router.py) with load-aware spillover, ~`115–134 GiB / 512 GiB` VRAM, `0.0 MiB` swap delta):

| Topology & Mode | Users | OK | Agg `tok/s` | Per-Stream (`mean / min`) | TTFT `p50 / p95` | Peak VRAM | Goodput SLO |
|---|---:|---:|---:|---:|---:|---:|---|
| 1× Splash — **OFF** | `1u` | `1/1` | `267.8` | `277.4 / 277.4` | `68.9 / 68.9 ms` | `62.9 GiB` | **PASS** |
| 1× Splash — **OFF** | `4u` | `4/4` | `657.9` | `174.0 / 167.7` | `188.4 / 188.7 ms` | `64.3 GiB` | **PASS** |
| 1× Splash — **OFF** | `8u` | `8/8` | **`855.2`** | `116.2 / 112.0` | `225.3 / 225.7 ms` | `66.1 GiB` | **PASS** |
| 1× Splash — **ON** | `8u` | `8/8` | **`789.0`** | `105.0 / 100.4` | `213.6 / 214.1 ms` | `68.3 GiB` | **PASS** |
| **2× Co-Resident — OFF** | **`16u`** | **`16/16`** | **`1,054.8`** | **`74.4 / 71.2`** | `583.9 / 670.6 ms` | `121.8 GiB` | **PASS** |
| **2× Co-Resident — OFF** | `32u` | `32/32` | `1,047.8` | `72.6 / 63.6` | `4.02 / 8.81 s` | `126.1 GiB` | Queue-bound |
| **2× Co-Resident — ON** | **`16u`** | **`16/16`** | **`958.0`** | **`64.9 / 61.9`** | `473.1 / 560.5 ms` | `129.7 GiB` | **PASS** |
| **2× Co-Resident — ON** | `32u` | `32/32` | `947.2` | `63.1 / 55.8` | `7.59 / 18.52 s` | `134.2 GiB` | Queue-bound |

### 4B. Cold Prefill, Warm KV Cache TTFT & Decode From `0K` to True `1.00M` (`1,004,650` Tokens)

Measured on 1× Splash 1.7.7 (`BF16` KV + `FP32` GDN + `exact` states, `--max-context 1048576`, **`0.0 MiB` swap delta across every depth!**):

| Context Depth | Prompt Tokens | Cold Prefill (`tok/s`) | Cold TTFT | Warm Cached TTFT (`Hit %`) | Decode at Depth (`tok/s`) | Peak VRAM | Needles / Status |
|---|---:|---:|---:|---:|---:|---:|---|
| `0K` | `60` | `1,689.5` | `35.5 ms` | — | `281.2` | `68.3 GiB` | Baseline |
| `16K` | `16,298` | **`8,344.4`** | `1.95 s` | `519 ms` (`75%`) | `265.8` | `68.6 GiB` | RULER `100.0%` |
| `32K` | `32,589` | `7,967.8` | `4.09 s` | `551 ms` (`88%`) | `259.3` | `69.4 GiB` | RULER `100.0%` |
| `65K` | `65,415` | `7,621.1` | `8.58 s` | `599 ms` (`94%`) | `233.3` | `71.0 GiB` | RULER `100.0%` |
| `131K` | `130,811` | `7,233.6` | `18.08 s` | **`96 ms`** (`100%`) | `231.2` | `74.0 GiB` | RULER `88.9%` |
| `262K` | `261,662` | `6,733.7` | `38.86 s` | **`174 ms`** (`100%`) | `228.0` | `79.4 GiB` | `0.0 MiB` swap |
| `524K` | `523,702` | **`6,033.8`** | `86.80 s` | **`1.02 s`** (`99%`) | `228.9` | `89.9 GiB` | `0.0 MiB` swap |
| **`1.00M` (Native)** | **`1,004,650`** | **`5,178.2`** | **`194.02 s`** | **`162 ms`** (**`99.993%`**) | **`280.5`** *(cold)* / **`200.5`** *(warm)* | **`78.4 GiB`** | **`3 / 3 (100.0%)` Exact** |

*Artifact files:* [`standard_qwen4_mxfp8_d1_full.json`](results/standard_qwen4_mxfp8_d1_full.json), [`standard_qwen4_mxfp8_2x_conc.json`](results/standard_qwen4_mxfp8_2x_conc.json), [`qwen4_mxfp8_1m_context.json`](results/qwen4_mxfp8_1m_context.json).

### 4C. Continuous Apple Silicon Thermal Telemetry (`IOReport` + `SMC` + `HID`)

| Benchmark Workload | Load Duration | GPU Mean / p90 Power | GPU Busy | Peak HID Die / TVDG | Peak Fan (`F0Mx 3625`) | Thermal Cap % | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| **OpenLLMs IQ v1 (`d=1`, `tb=28K`)** | `89.0 min` (`5,338s`) | **`73.2 W` / `73.8 W`** | `100.0%` | `75.2 °C` / `81.5 °C` | `2,134 rpm` (`58.9%`) | **`0.0%`** | **`NOT CAPPED`** |
| **OpenLLMs IQ v1 (`Looped T=3`, `tb=28K`)** | **`154.5 min`** (`9,271s`) | **`71.7 W` / `72.6 W`** | `100.0%` | `76.0 °C` / `82.0 °C` | `2,102 rpm` (`58.0%`) | **`0.0%`** | **`NOT CAPPED`** |
| **Standard Bench (`1u..8u` + `0K..524K`)** | `6.4 min` (`387s`) | `120.2 W` / `148.0 W` | `99.5%` | `77.0 °C` / `88.7 °C` | `2,504 rpm` (`69.1%`) | `1.0%` (`P11` brief) | `CAPPED` (524K burst) |
| **2× Co-Resident (`8u/16u/32u`)** | `1.9 min` (`114s`) | `85.3 W` / `144.4 W` | `99.4%` | `78.2 °C` / `87.9 °C` | `2,080 rpm` (`57.4%`) | **`0.0%`** | `P13` (`225/225`) |
| **Native `1.00M` Cold Prefill (`1,004,650` tok)** | `3.2 min` (`193s`) | `133.8 W` / `142.4 W` | `99.9%` | `77.2 °C` / `87.1 °C` | `2,471 rpm` (`68.2%`) | **`0.0%`** | `P13` (`380/380`) |

---

## 5. Opt-In Neural Recurrent Looping & Unified Co-Resident Router

Because the 512 GiB Mac Studio M5 Ultra holds a full lossless `d=1` instance in ~`60 GiB` and a co-resident `Looped-Qwen4` instance in another ~`62 GiB` (`~122 GiB` combined, leaving **`389+ GiB` free**), [`launch/start_qwen4_m5.sh`](launch/start_qwen4_m5.sh) and [`router/qwen4_m5_router.py`](router/qwen4_m5_router.py) serve **all depths simultaneously on one endpoint (`http://127.0.0.1:8895/v1`) with `0 ms` switching downtime**:

| Model Alias / Trigger | Backend Architecture | Effective Layers | Base Weights | Use Case |
|---|---|---:|---|---|
| **`qwen4-35b-a3b`** *(default)* | Splash 1.7.7 `d=1` + DFlash2 | `40` | 100% untouched | Default maximum-speed coding, chat, agents (`361.6 tok/s`, `51/51`, `82.03` IQ v1) |
| **`qwen4-35b-a3b-loop`** *(or `loop_depth: 2` / `X-Qwen4-Loop-Depth: 2`)* | Co-resident `mlx/default_t2` (`22.8 MB`, `0` LoRAs) | **`56`** | 100% untouched | Fast recurrent depth (`254.1 tok/s` code, `51/51`) |
| **`qwen4-35b-a3b-loop-t3`** *(or `loop_depth: 3` / `X-Qwen4-Loop-Depth: 3`)* | Optional co-resident `mlx/default_t3` (`23.4 MB`, `0` LoRAs) | **`72`** | 100% untouched | Peak competition coding & reasoning (`50.0%` APPS `+6.67 pp`, `82.15` IQ v1, `51/51`) |
| **`qwen4-35b-a3b-verify`** *(or `loop_verify: true` / `X-Qwen4-Loop-Verify: 1`)* | KV-cache-hot Pass 2 Self-Verification | `2×` pass | 100% untouched | Strict formatting / edge-case verification (auto-bypassed on tools, vision, and >24K context) |

```bash
# Default d=1 (maximum speed + 100% untouched base)
curl -s http://127.0.0.1:8895/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Implement Tarjan SCC in Python."}]}'

# Opt-In Neural Loop T=2 (56 layers, zero switching downtime)
curl -s http://127.0.0.1:8895/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-loop","messages":[{"role":"user","content":"Prove the chromatic polynomial of C_n."}]}'

# Opt-In Neural Loop T=3 (72 layers — start with QWEN4_ENABLE_LOOP_T3=1)
curl -s http://127.0.0.1:8895/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-loop-t3","messages":[{"role":"user","content":"Solve this dynamic programming graph problem..."}]}'
```

---

## 6. Nighttime Dreaming (Tiers 1 + 2 + 3)

[`dreaming/qwen4_dream.py`](dreaming/qwen4_dream.py) implements three strict safety tiers tailored for 24/7 Mac Studio M5 Ultra serving:

| Tier | Default? | Downtime | What It Does | Live Verification Result |
|---|---:|---:|---|---|
| **Tier 1 (`tier1_memory.py`)** | **ON** | **`0.0 s`** | Redacts secrets from live router traces, consolidates episodic memory (`episodes.jsonl` + `MEMORY.md`), ranks hot system prefixes, and pre-warms KV caches via `/v1/chat/completions` (`max_tokens=1`). | **PASS** — Consolidated `46` live episodes & pre-warmed `4` hot prefixes (`0.0s` downtime). |
| **Tier 2 (`tier2_drafter.py`)** | **ON (Default)** | **`0.0 s`** | Pins hot prefixes across base replicas (`router_hints.json`), atomically hot-reloads the router via `POST /v1/dream/reload`, audits Apple Silicon unified VRAM + swap (`ioreg` + `sysctl`), and runs a live speed canary. | **PASS** — Pinned `5` hot prefixes, hot-reloaded router (`0.0s` downtime), **`436.9 tok/s`** live canary, `0.2 MiB` swap. |
| **Tier 3 (`tier3_lora.py`)** | **OFF (Strictly Opt-In)** | Canary window | Requires **both** `tier3_opt_in = true` in `dreaming.toml` **and** `--accept-downtime-window`. Runs the full live **`51/51 (100.0%)`** programmatic intelligence gate before atomic symlink promotion; any score `< 51/51` archives the candidate to `rejected_<ts>`, keeps active symlink intact, and never touches base weights. | **PASS (`3/3`)** — Verified live in [`dreaming_tier3_verification.json`](results/dreaming_tier3_verification.json): **(1)** Refused without opt-in (`rc=2`), **(2)** Promoted on live `51/51 (100.0%)` pass, **(3)** Automatically rejected & archived forced-regression candidate while preserving active symlink. |

```bash
# Check status
python3 dreaming/qwen4_dream.py status

# Run default Tier 2 Dreaming (Tier 1 + Tier 2, zero downtime)
python3 dreaming/qwen4_dream.py run --tier 2

# Generate a macOS launchd plist (nightly 02:30 AM)
python3 dreaming/qwen4_dream.py schedule-plist --tier 2 --hour 2 --minute 30

# Instant rollback of router hints / Tier 3 symlink
python3 dreaming/qwen4_dream.py rollback
```

---

## 7. Quickstart & Full Reproducibility

### Prerequisites
- Apple Mac Studio M5 Ultra (512 GiB Unified Memory, macOS 26+/27+)
- `splash` (`1.7.7+`, `brew install splash`) and Hugging Face CLI (`hf`)
- Optional benchmark harness: `git clone https://github.com/bonellisystems/openllms-bench ~/openllms-bench`

### Download Models & Adapters
```bash
mkdir -p ~/models/qwen4
hf download Duckets/Qwen4-35B-A3B-Splash-8bit --local-dir ~/models/qwen4/Duckets--Qwen4-35B-A3B-Splash-8bit
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/models/qwen4/RadixArk--Qwen4-35B-A3B-Dflash2
hf download sliderforthewin/Looped-Qwen4-35B-A3B --local-dir ~/models/qwen4/Looped-Qwen4-35B-A3B
```

### Launch Unified Co-Resident Stack (`d=1` + `Looped T=2` + optional `T=3`)
```bash
# Default: d=1 (:8896) + Looped T=2 (:8897) + Router (:8895)
./launch/start_qwen4_m5.sh

# Optional: also co-host Looped T=3 (72 layers) on :8898 (~184 GiB / 512 GiB total)
QWEN4_ENABLE_LOOP_T3=1 ./launch/start_qwen4_m5.sh

# Check health & exposed aliases
./launch/status_qwen4_m5.sh

# Stop cleanly
./launch/stop_qwen4_m5.sh
```

### Reproduce Benchmarks
```bash
# 51-check programmatic intelligence gate (expects 51/51 = 100.0%)
python3 bench/bench_qwen4_51.py --name qwen4-check --url http://127.0.0.1:8895 --model qwen4-35b-a3b --thinking --effort high --out results/check_51.json

# Full 1,108-item OpenLLMs Intelligence Index v1 (d=1 or loop_t3) + Apple Silicon thermal telemetry
python3 bench/run_qwen4_iq_v1.py --mode d1 --effort high --max-tokens 32768 --thinking-budget 28672 --apps-token-limit 65536 --concurrency 8 --tag tb28k
python3 bench/run_qwen4_iq_v1.py --mode loop_t3 --effort high --max-tokens 32768 --thinking-budget 28672 --apps-token-limit 65536 --concurrency 8 --tag tb28k

# 2x Co-Resident Concurrency (8u/16u/32u) + Native 1.00M Context 3-Needle Recall
python3 bench/run_qwen4_scale_and_1m.py

# Live Tier 3 Nighttime Dreaming verification (refusal, 51/51 promotion, forced-regression rollback)
python3 bench/verify_tier3_dreaming.py
```

---

## Credits

- **Qwen Team (Alibaba Cloud):** `Qwen/Qwen4-35B-A3B` base model & architecture.
- **Duckets:** `Duckets/Qwen4-35B-A3B-Splash-8bit` clean MXFP8 + 8-bit attention + BF16 Vision conversion.
- **RadixArk:** `RadixArk/Qwen4-35B-A3B-Dflash2` block-diffusion speculative drafter.
- **Jason Titus (`sliderforthewin`):** `sliderforthewin/Looped-Qwen4-35B-A3B` (`v1.0`) zero-LoRA pure-recurrence adapter.
- **Splash & Sushi Maintainers:** Native Apple Silicon Metal 4.1 Qwen4-35B-A3B, DFlash2, `--thinking-token-budget`, and `--loop-adapter` runtimes.
- **Benchmarking Harness & Thermal Tooling:** [bonellisystems/openllms-bench](https://github.com/bonellisystems/openllms-bench).
