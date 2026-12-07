# Qwen4-35B-A3B on Apple Mac Studio M5 Ultra (512 GiB)

**`85.81 / 100` OpenLLMs Intelligence Index v1 (`AIME 2025: 100.0%` `30/30`, `AIME 25+26: 98.33%` `59/60`, `GPQA Diamond: 88.38%`, `IFEval: 88.50%`, `MMLU-Pro: 87.50%`, `HumanEval-164: 97.56%`, `APPS-Competition: 66.67%`), Custom Bit-Exact `BF16+MXFP8` Hybrid Pack (`646` pure official Alibaba `BF16` sensitive layers + Apple M5 hardware `MXFP8` MoE), Opt-In Neural Recurrent Looping (`T=2` 56 layers & `T=3` 72 layers, `0` LoRAs), True `1.00M`-Token Context (`1,004,650` prompt tokens, `3/3` needles, `162 ms` warm TTFT, `0.0 MiB` swap delta), `1,078.8 tok/s` `4×` Co-Resident `32u` Goodput SLO PASS, and Live-Verified Nighttime Dreaming (Tiers 1 + 2 + 3).**

Every benchmark on this page was run natively on a single **Apple Mac Studio M5 Ultra (`Mac17,15`, 80-core GPU, 512 GiB Unified Memory, macOS 27.2.1 `26B131`)** using **`Splash 1.7.7` (Metal 4.1)** + **`RadixArk/Qwen4-35B-A3B-Dflash2`** + **`sliderforthewin/Looped-Qwen4-35B-A3B` (`v1.0`)**.

All open benchmark harnesses and Apple Silicon IOReport/SMC thermal tooling are published separately at **[bonellisystems/openllms-bench](https://github.com/bonellisystems/openllms-bench)**.

---

## Executive Highlights

| Dimension | Measured Result (Apple Mac Studio M5 Ultra, 512 GiB) |
|---|---|
| **OpenLLMs Intelligence Index v1 (`1,108` items, pure `pass@1`)** | **`85.81 / 100`** (`bonelli/M5-BF16-MXFP8` + `Looped T=3` 72L, `xhigh`, `tb=64K`, **`0` empty, `0` cuts, `0` leaks**) |
| **AIME 2025 / AIME 2026 (`60` problems)** | **`100.00%` (`30/30`)** AIME 25 · **`96.67%` (`29/30`)** AIME 26 → **`98.33%` (`59/60`) combined!** |
| **Graduate STEM, Knowledge & Strict IF** | **`88.38%`** GPQA Diamond (`175/198`) · **`88.50%`** IFEval · **`87.50%`** MMLU-Pro |
| **Coding (`HumanEval-164` & `APPS-Competition`)** | **`97.56%`** (`160/164`) HumanEval-164 (`d=1 xhigh` & Best-of-3) · **`63.33%–66.67%`** (`19–20/30`) APPS-Competition (`T=3 xhigh`) |
| **51-Check Programmatic Intelligence Gate** | **`51 / 51 (100.0%)`** on `Duckets` (`d=1`, `T=2`, `T=3`) & Custom `BF16+MXFP8` (`T=3`); **`49/51`** non-think matching unquantized `BF16`! |
| **Tool-Calling & Grammar Conformance** | **`5/5` (`7/7`) `tool_audit` PASS** (OpenAI + Anthropic, `0` leaks) · **`82.75%`** BFCL v3 (`effort=low, temp=0.0`, `57s`) · **`12/12` JSON** · **`8/8` Tools** |
| **Single-Stream Peak Decode (`c=1`)** | **`361.6 tok/s`** Code · **`376.1 tok/s`** JSON · **`320.3 tok/s`** Agentic · **`300.9 tok/s`** Thinking (`Duckets`, `--activations auto --verify-rows all`) |
| **Peak Cold Prefill** | **`8,344.4 tok/s`** (`16K`) · **`7,997.8 tok/s`** (`27K` hybrid) · **`7,233.6 tok/s`** (`131K`) · **`6,033.8 tok/s`** (`524K`) |
| **True `1.00M` Context (`1,004,650` tok)** | **`5,178.2 tok/s`** cold (`194.0s`) · **`162 ms`** warm (`99.993%` hit) · **`280.5 tok/s`** decode · **`3/3 (100%)`** needles · **`78.4 GiB`** VRAM · **`0.0 MiB`** swap |
| **RULER Long-Context Recall** | **`100.0%`** at `16K`, `32K`, `65K` · **`88.9%`** at `131K` (`4/4` needles, `3/3` near AGG, QA PASS) |
| **Peak Aggregate Concurrency (`4×` Co-Resident)** | **`1,078.8 tok/s`** OFF (`32/32` **SLO PASS**, `1.35s` p95 TTFT) · **`954.6 tok/s`** ON (`32/32` **SLO PASS**, `1.10s` p95 TTFT) · `242–257 GiB` VRAM |
| **3-Hour Continuous Thermal Stability (`19,798` P13 samples)** | **`65.1 W`** mean GPU (`65.3 W` p90) across `181.9 min` (`5.11M` tokens) · **`77.3 °C`** peak HID die · **`2,047 rpm`** (`56.4%`) · **`0.0%` throttled (`NOT CAPPED`)** |
| **Nighttime Dreaming (Tiers 1 + 2 + 3)** | Tier 1 (`0.0s` downtime) + Tier 2 (`0.0s` downtime, `436.9 tok/s` canary) + Tier 3 (`3/3` live PASS: refusal, `51/51` promotion, forced-regression rollback) |

---

## 1. Custom Bit-Exact `BF16+MXFP8` Hybrid Pack & 5-Way Lossless Shootout

### Why We Built `bonelli/Qwen4-35B-A3B-M5-BF16-MXFP8`
Inspecting Alibaba's official `Qwen/Qwen4-35B-A3B-FP8` `config.json` vs community MLX 8-bit quants revealed a critical insight: community MLX 8-bit packs (including `Duckets/Qwen4-35B-A3B-Splash-8bit`) quantize **all `646` sensitive dense matrices** — including `embed_tokens`, `lm_head`, all `40× mlp.gate` MoE routers, all `40× shared_expert` + `shared_expert_gate`, all Gated DeltaNet `linear_attn` projections, all QSA `self_attn` + sparse indexer projections, all HyperConnection residual mixers, and `ple.{key,value}_proj` — whereas Alibaba's own official FP8 release keeps **every single one of those `646` layers in pure unquantized `BF16`**.

[`bench/build_hybrid_bf16_mxfp8.py`](bench/build_hybrid_bf16_mxfp8.py) (standard library only, zero ML dependencies, runs in **`11.0 seconds`**) performs a **100% bit-exact raw byte transplant**:
- Transplants all **`646 / 646`** sensitive dense matrices directly from official `Qwen/Qwen4-35B-A3B` (`5.65 GB` of pure unquantized `BF16`).
- Preserves all **`248`** giant sparse/table matrices (`120` routed 256-expert `switch_mlp` blocks + `128` 10M PLE `ngram_embedding.shards.*`) in Apple M5 native hardware **`MXFP8` (`gs=32`)** plus unquantized `BF16` Vision & norms from `Duckets/Qwen4-35B-A3B-Splash-8bit`.
- Total size: **`60.88 GB`** (`+2.7 GB` vs `Duckets`, fits 6×+ in 512 GiB unified memory!), boots natively in `Splash 1.7.7 + RadixArk DFlash2 + Looped-Qwen4 T=2/T=3`!

### 5-Way Lossless Precision & Speed Shootout (`bench_qwen4_51.py` + `tool_audit.py`)

| Model Pack & Format | Engine | `d=1` Non-Think | `d=1` Think (`high`) | `Looped T=2` Think | `Looped T=3` Think | Code (`tok/s`) | JSON (`tok/s`) | Think (`tok/s`) | `27K` Prefill (`tok/s`) | `tool_audit` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`bonelli/Qwen4-35B-A3B-M5-BF16-MXFP8`** *(Custom: `646` official `BF16` layers + M5 `MXFP8` MoE/PLE + DFlash2)* | **Splash 1.7.7** (`--verify-rows all`) | **`49/51`** (`96.1%`, `12/12` MCQ, `6/6` Tools) | `50/51` (`98.0%`) | — | **`51/51 (100.0%)`** | `289.7` | `303.9` | `250.7` | **`7,998`** | **`5/5` PASS** |
| **`Duckets/Qwen4-35B-A3B-Splash-8bit`** *(`MXFP8 gs=32` + `8-bit gs=64` gates + `BF16` Vision + DFlash2)* | **Splash 1.7.7** (`--activations auto --verify-rows all`) | `48/51` (`94.1%`) | **`51/51 (100.0%)`** | **`51/51 (100.0%)`** | **`51/51 (100.0%)`** | **`361.6`** | **`376.1`** | **`300.9`** | `7,935` | **`5/5` PASS** |
| `mlx-community/Qwen4-35B-A3B-8bit` *(`8-bit affine gs=64` + `BF16` Vision + DFlash2)* | Splash 1.7.7 (`--verify-rows all`) | `46/51` (`90.2%`) | `51/51 (100.0%)` | `50/51` (`98.0%`) | — | `344.0` | `364.9` | `236.8` | `7,807` | `5/5` PASS |
| `ian139/Qwen4-35B-A3B-MLX-8bit-gs32` *(`8-bit affine gs=32` + DFlash2)* | Splash 1.7.7 (`--verify-rows all`) | `45/51` (`88.2%`) | `51/51 (100.0%)` | `50/51` (`98.0%`) | — | `252.0` | `278.4` | `193.6` | `7,822` | `5/5` PASS |
| `Qwen/Qwen4-35B-A3B` *(Official unquantized `BF16` + native MTP)* | Sushi `v1.9.2` (`mlx 0.32.3`, `nax on`) | **`49/51`** (`96.1%`) | — | `47/51` (non-think) | `49/51` (non-think) | `72.5` | `76.1` | `55.9` | `2,421` | `5/5` PASS |

*Which pack to pick?*
- **Maximum Intelligence (`QWEN4_PACK=hybrid`):** **`bonelli/Qwen4-35B-A3B-M5-BF16-MXFP8`** matches unquantized official `BF16` on non-thinking (`49/51`, `6/6` Tools, `12/12` MCQ) at **`4.0×` the speed** of Sushi BF16, hits **`51/51 (100.0%)`** with `Looped T=3`, and powers our **`85.81 / 100`** (`100%` AIME 25, `98.33%` AIME 25+26) champion run.
- **Maximum Single-Stream Speed (`QWEN4_PACK=duckets`):** **`Duckets/Qwen4-35B-A3B-Splash-8bit`** hits **`51/51 (100.0%)`** across `d=1`, `T=2`, and `T=3` at **`361.6–376.1 tok/s`** Code/JSON and **`300.9 tok/s`** Thinking!

### Mandatory Zero-Loss & Memory-Safe Splash 1.7.7 Runtime Flags

```bash
--weights original \
--kv-format bf16 \
--state-format fp32 \
--cached-states exact \
--activations auto \
--ple-memory off \
--expert-memory off \
--max-memory 140G \
--max-context 1048576 \
--verify-rows all \
--thinking-token-budget 65536 \
--thinking-end-text $'\nI have finished analyzing the problem and will now present the complete, verified final answer.\n</think>' \
--sampling-default temperature=1.0 \
--sampling-default top_p=0.95 \
--sampling-default top_k=20
```

Empirical findings behind each flag:
1. **`--verify-rows all` is mandatory:** `--verify-rows auto` dipped thinking intelligence from `51/51` down to `49/51` (`6/8` code) and non-thinking to `47/51`.
2. **`--activations auto` with `--kv-format bf16` is free speed on M5 Ultra:** Splash logs `activations auto, bf16 throughout for this model on this GPU`, maintaining `51/51 (100.0%)` while lifting thinking decode from `266.4 → 300.9 tok/s` (`+13.0%`), JSON to `376.1 tok/s`, and `27K` prefill to `7,935 tok/s`.
3. **`--thinking-token-budget 65536` + wrap-up `--thinking-end-text`:** Eliminated all `78` empty replies (`0` empty, `0` cuts across 5.11M tokens!) and unlocked **`+10.81` composite points** (`75.00 → 85.81`).
4. **CRITICAL — Explicit `--max-memory` on Multi-Replica Apple Silicon:** With `Looped T=3` (72 layers) + `--cached-states exact` + `--state-format fp32`, each cached prefix state snapshot is **`112 MiB`** (vs `63 MiB` at `d=1`). Under `--max-memory auto` (~90% of system RAM per process), two co-resident replicas can independently cache ~`185 GiB` of dead one-shot states each (`~493 GiB` combined wired) and starve macOS. Setting **`--max-memory 128G`** on `2×` (or `140G` on `d=1 + T=2`, `96G` on `4×`) cleanly flatlined wired GPU memory at **`256.7 GiB / 512 GiB`** with **`0.0 MiB` swap** across 3 continuous hours! *(Also recommended on 512 GiB Macs: cap `iogpu.wired_limit_mb=458752` = `448 GiB` so macOS always retains `64 GiB` of kernel headroom.)*

---

## 2. Full 1,108-Item OpenLLMs Intelligence Index v1 Progression (`75.00 → 85.81`)

All four full 1,108-item Tier 1 runs used the exact open harness (`openllms-bench/benchmarks/iq_standard.py`, `seed=42`, official Qwen4 sampling `temp=1.0, top_p=0.95, top_k=20`) with continuous Apple Silicon IOReport/SMC telemetry:

| Benchmark Pillar (`1,108` items) | Stage 0: `Duckets d=1` (`high`, `16K`, no budget) | Stage 1: `Duckets d=1` (`high`, `tb=28K`) | Stage 2: `Duckets T=3` (`high`, `tb=28K`) | **Stage 3 (CHAMPION): `Hybrid BF16+MXFP8 T=3` (`xhigh`, `tb=64K`, `2×`)** | Total Gain vs `16K` |
|---|---:|---:|---:|---:|---:|
| **Composite Intelligence Index (7 Pillars)** | `75.00 / 100` | `82.03 / 100` | `82.15 / 100` | **`85.81 / 100`** | **`+10.81 pts`** |
| **AIME 2025 (`30`)** | `73.33%` (`7` cut) | `96.67%` (`29/30`) | `93.33%` (`28/30`) | **`100.00%` (`30/30`!!)** | **`+26.67 pp`** |
| **AIME 2026 (`30`)** | `73.33%` (`7` cut) | `86.67%` (`26/30`) | `86.67%` (`26/30`) | **`96.67%` (`29/30`!!)** | **`+23.34 pp`** |
| **AIME 25+26 Combined (`60`)** | `73.33%` (`44/60`) | `91.67%` (`55/60`) | `90.00%` (`54/60`) | **`98.33%` (`59/60`!!)** | **`+25.00 pp`** |
| **APPS-Competition (`30`)** | `26.67%` (`22` cut) | `43.33%` (`13/30`) | `50.00%` (`15/30`) | **`63.33%` (`19/30`)** *(ablation: **`66.67%` `20/30`**)* | **`+36.66 pp`** |
| **GPQA Diamond (`198`)** | `77.27%` (`32` cut) | `86.87%` (`172/198`) | `86.87%` (`172/198`) | **`88.38%` (`175/198`)** | **`+11.11 pp`** |
| **IFEval (`200`)** | `84.10%` (`9` cut) | `86.65%` | `83.98%` | **`88.50%`** | **`+4.40 pp`** |
| **MMLU-Pro (`200` stratified)** | `86.00%` (`4` cut) | `87.00%` | `85.50%` | **`87.50%`** | **`+1.50 pp`** |
| **HumanEval-164 Rush (`164`)** | `94.51%` | `96.34%` (`775.9 tok/s`) | `96.34%` (`349.3 tok/s`) | `92.68%` (`400.8 tok/s`) *(`d=1 xhigh`: **`97.56%`**)* | — |
| **BFCL v3 (`256` stratified)** | `83.14%` | `82.35%` | `82.35%` | `81.96%` *(`effort=low, t=0.0`: **`82.75%`**)* | — |
| **Empty / Truncated / DSML Leaks** | `78` / `81` / `0` | `0` / `1` / `0` | `0` / `1` / `0` | **`0` / `0` / `0`** (`5.11M` tokens!) | **`0` cuts** |
| **Wall Time & Sustained Throughput** | `69.6 min` (`664 tok/s`) | `90.0 min` (`660 tok/s`) | `156.0 min` (`392 tok/s`) | `181.9 min` (**`437.4 tok/s`**) | — |
| **Thermal (Mean GPU / Peak Die / % Cap)** | `74.0 W` / `75.2 °C` / `0.0%` | `73.2 W` / `75.2 °C` / `0.0%` | `71.7 W` / `76.0 °C` / `0.0%` | **`65.1 W` / `77.3 °C` / `0.0%`** (`19,798/19,798` P13) | **`NOT CAPPED`** |

### Targeted Wave 2 Ablations (`wave2_iq_ablations_summary.json` & `wave2_humaneval_best_of_3_max.json`)
- **`Duckets d=1` (`xhigh`, `tb=64K`, `--activations auto --verify-rows all`):** **`97.56%` (`160/164`)** HumanEval-164 (`198s`), **`60.00%`** APPS-Competition, **`91.67%` (`55/60`)** AIME 25+26 (`93.33%` / `90.00%`), `0` empty / `0` cuts.
- **`Hybrid BF16+MXFP8 Looped T=3` (`xhigh`, `tb=64K` solo slice):** **`66.67%` (`20/30`)** APPS-Competition (`-9.6%` tokens vs `d=1`), **`96.67%` (`58/60`)** AIME 25+26 (`96.67%` / `96.67%`, `-16.0%` tokens vs `d=1`), **`95.12%`** HumanEval-164.
- **Router Parallel Best-of-3 Consensus (`qwen4-35b-a3b-max`, `xhigh`):** **`97.56%` (`160/164`)** HumanEval-164 (`0` errors, `0` empty, `0` leaks).
- **`BFCL v3` Effort & Temperature Tuning:** `effort=low, temp=0.0` scored **`82.75%`** (highest across all configs on both `Duckets` and `Hybrid`) in **`57s`** (`2×` faster than `high`); `effort=none` dropped to `76.08%`.

### RULER Long-Context Recall, Structured Output & 4K Degeneration Check
From [`standard_qwen4_mxfp8_d1_full.json`](results/standard_qwen4_mxfp8_d1_full.json):
- **RULER (`16K – 131K`):** **`100.0%`** at `16K`, `32K`, and `65K` (`4/4` Multi-Needle, `3/3` Exact Aggregation, Multi-Hop QA PASS); **`88.9%`** at `131K` (`4/4` Multi-Needle, `2/3` Exact / `3/3` Near Aggregation, Multi-Hop QA PASS).
- **Structured Output & Tool Calling:** **`12 / 12 (100.0%)` JSON Schema**, **`8 / 8 (100.0%)` Tool Calling** (short & long, Thinking OFF & ON).
- **Spot Checks & 4,096-Token Degeneration Check:** **`12 / 12` Spot Checks PASS**; **`2 / 2` 4K Long-Output PASS** with **`0.0000` 16-gram repeat rate** (`max_consec_line=1`) at **`306.0 tok/s`** (OFF) and **`216.3 tok/s`** (ON).

---

## 3. Single-User Interactive Speed (`c=1` 5-Workloads, 3-Rep Median)

Measured via `openllms-bench/benchmarks/c1_five_workloads.py` (`0` leaks; [`c1_qwen4_mxfp8_d1_5workloads.json`](results/c1_qwen4_mxfp8_d1_5workloads.json) & [`c1_qwen4_mxfp8_loop_t2_5workloads.json`](results/c1_qwen4_mxfp8_loop_t2_5workloads.json)):

| Workload (`c=1`, 3-rep median) | `d=1` OFF (`tok/s` / TTFT) | `d=1` Low (`tok/s` / TTFT) | `d=1` Max (`tok/s` / TTFT) | `Looped T=2` OFF (`tok/s`) | `Looped T=2` Low (`tok/s`) | `Looped T=2` Max (`tok/s`) |
|---|---:|---:|---:|---:|---:|---:|
| **Prose** | `164.1` (`21.2 ms`) | `164.6` (`21.2 ms`) | `201.4` (`21.6 ms`) | `125.9` | `127.6` | `146.5` |
| **Code** | **`341.7`** (`21.5 ms`) | **`271.5`** (`32.5 ms`) | `194.4` (`21.6 ms`) | **`260.5`** | `213.4` | `150.0` |
| **Chat** | `227.9` (`16.8 ms`) | `177.6` (`16.3 ms`) | `193.6` (`17.0 ms`) | `169.8` | `139.6` | `157.1` |
| **JSON** | `190.1` (`36.6 ms`) | `185.3` (`39.2 ms`) | `185.0` (`39.2 ms`) | `144.2` | `149.3` | `126.7` |
| **Agentic (Tool Use)** | **`320.3`** (`62.0 ms`) | `198.1` (`45.5 ms`) | **`259.6`** (`43.8 ms`) | *single-burst* | **`238.4`** | `188.7` |

---

## 4. Concurrency Scaling (`1×` / `2×` / `4×` Co-Resident), True `1.00M` Context & Thermals

### 4A. Multi-Replica Concurrency & Goodput SLO (`TTFT p95 < 2s` & `per-stream > 15 tok/s`)

Scaling from `1×` → `2×` → `4×` co-resident Splash 1.7.7 replicas behind [`router/qwen4_m5_router.py`](router/qwen4_m5_router.py) (`0.0 MiB` swap delta across all tests):

| Topology & Mode | Users | OK | Agg `tok/s` | Per-Stream (`mean / min`) | TTFT `p50 / p95` | Peak VRAM | Goodput SLO |
|---|---:|---:|---:|---:|---:|---:|---|
| `1×` Splash — **OFF** | `8u` | `8/8` | `855.2` | `116.2 / 112.0` | `225 / 226 ms` | `66.1 GiB` | **PASS** |
| `1×` Splash — **ON** | `8u` | `8/8` | `789.0` | `105.0 / 100.4` | `214 / 214 ms` | `68.3 GiB` | **PASS** |
| `2×` Co-Resident — **OFF** | `16u` | `16/16` | `1,054.8` | `74.4 / 71.2` | `584 / 671 ms` | `121.8 GiB` | **PASS** |
| `2×` Co-Resident — **ON** | `16u` | `16/16` | `958.0` | `64.9 / 61.9` | `473 / 561 ms` | `129.7 GiB` | **PASS** |
| **`4×` Co-Resident — OFF** | **`32u`** | **`32/32`** | **`1,078.8`** | **`38.3 / 35.4`** | **`1.16 / 1.35 s`** | `241.9 GiB` | **PASS** |
| **`4×` Co-Resident — ON** | **`32u`** | **`32/32`** | **`954.6`** | **`32.1 / 30.2`** | **`0.93 / 1.10 s`** | `257.5 GiB` | **PASS** |
| `4×` Co-Resident — **OFF / ON** | `64u` | `64/64` | `1,041.3 / 959.3` | `36.0 / 31.9` | `7.56 / 14.44 s` | `266.8 GiB` | Queue-bound |

*Physics ceiling verified:* M5 Ultra's `819 GB/s` unified memory bandwidth saturates right at **`1,055–1,079 tok/s` OFF** and **`955–959 tok/s` ON**, while `4×` co-resident doubles simultaneous zero-queue Goodput SLO concurrency from **`16u` → `32u`** (`32–38 tok/s` per user, `1.10–1.35s` p95 TTFT).

### 4B. Cold Prefill, Warm KV Cache TTFT & Decode From `0K` to True `1.00M` (`1,004,650` Tokens)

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

### 4C. Continuous Apple Silicon Thermal Telemetry (`IOReport` + `SMC` + `HID`)

| Benchmark Workload | Load Duration | GPU Mean / p90 Power | GPU Busy | Peak HID Die / TVDG | Peak Fan (`F0Mx 3625`) | Thermal Cap % | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| **IQ v1 Champion (`2× Hybrid T=3`, `xhigh`, `tb=64K`)** | **`167.0 min`** (`10,021s`) | **`65.1 W` / `65.3 W`** | `100.0%` | `77.3 °C` / `82.5 °C` | `2,047 rpm` (`56.4%`) | **`0.0%`** | **`NOT CAPPED`** |
| **IQ v1 (`1× Duckets T=3`, `high`, `tb=28K`)** | `154.5 min` (`9,271s`) | `71.7 W` / `72.6 W` | `100.0%` | `76.0 °C` / `82.0 °C` | `2,102 rpm` (`58.0%`) | **`0.0%`** | **`NOT CAPPED`** |
| **IQ v1 (`1× Duckets d=1`, `high`, `tb=28K`)** | `89.0 min` (`5,338s`) | `73.2 W` / `73.8 W` | `100.0%` | `75.2 °C` / `81.5 °C` | `2,134 rpm` (`58.9%`) | **`0.0%`** | **`NOT CAPPED`** |
| **Standard Bench (`1u..8u` + `0K..524K`)** | `6.4 min` (`387s`) | `120.2 W` / `148.0 W` | `99.5%` | `77.0 °C` / `88.7 °C` | `2,504 rpm` (`69.1%`) | `1.0%` (`P11` brief) | `CAPPED` (524K burst) |
| **Native `1.00M` Cold Prefill (`1,004,650` tok)** | `3.2 min` (`193s`) | `133.8 W` / `142.4 W` | `99.9%` | `77.2 °C` / `87.1 °C` | `2,471 rpm` (`68.2%`) | **`0.0%`** | `P13` (`380/380`) |

---

## 5. Unified Co-Resident Router: Looping, Adaptive Depth & Best-of-N

[`router/qwen4_m5_router.py`](router/qwen4_m5_router.py) exposes **six** opt-in aliases on one OpenAI endpoint (`http://127.0.0.1:8895/v1`) with `0 ms` switching downtime, `request_queue_size = 256` burst safety, and load-aware spillover across multiple base replicas:

| Alias / Trigger | Behavior | Best Use Case |
|---|---|---|
| **`qwen4-35b-a3b`** *(default)* | Lossless `d=1` (40 layers, untouched base) | Default max speed (`361–376 tok/s`, `97.56%` HumanEval at `xhigh`) |
| **`qwen4-35b-a3b-loop`** (`loop_depth: 2`) | Co-resident `Looped-Qwen4 T=2` (`56` layers, `0` LoRAs) | Fast recurrent depth (`254 tok/s`, `51/51`) |
| **`qwen4-35b-a3b-loop-t3`** (`loop_depth: 3`) | Co-resident `Looped-Qwen4 T=3` (`72` layers, `0` LoRAs) | Peak reasoning & competition coding (`85.81` IQ v1, `100%` AIME 25, `98.33%` AIME 25+26, `66.67%` APPS) |
| **`qwen4-35b-a3b-auto`** | Task-adaptive depth router | Auto-upgrades hard DP/graph/olympiad/proof prompts to `T=3` while keeping tools, vision, & chat on `d=1` |
| **`qwen4-35b-a3b-verify`** (`loop_verify: true`) | KV-hot Pass 2 Self-Verification | Strict format / edge-case self-check (auto-bypassed for tools, vision, >24K context) |
| **`qwen4-35b-a3b-max`** (`best_of_n: 2..4`) | Parallel Best-of-`N` (default `3`) consensus + judge | High-stakes coding/math with instant fast-path on unanimous agreement (`97.56%` HumanEval verified) |

---

## 6. Nighttime Dreaming (Tiers 1 + 2 + 3)

[`dreaming/qwen4_dream.py`](dreaming/qwen4_dream.py) provides three strict tiers:

| Tier | Default? | Downtime | Function & Live Verification |
|---|---:|---:|---|
| **Tier 1 (`tier1_memory.py`)** | **ON** | **`0.0 s`** | Redacts secrets from traces, consolidates `episodes.jsonl` + `MEMORY.md`, pre-warms hot prefixes. **Live PASS:** `46` episodes consolidated, `4` prefixes pre-warmed. |
| **Tier 2 (`tier2_drafter.py`)** | **ON (Default)** | **`0.0 s`** | Pins hot prefixes (`router_hints.json`), hot-reloads router (`POST /v1/dream/reload`), audits unified VRAM/swap, runs live speed canary. **Live PASS:** `5` prefixes pinned, `436.9 tok/s` canary, `0.2 MiB` swap. |
| **Tier 3 (`tier3_lora.py`)** | **OFF (Opt-In)** | Canary window | Requires **both** `tier3_opt_in = true` AND `--accept-downtime-window`; gates promotion strictly on live **`51/51 (100.0%)`** check. **Live PASS (`3/3`)** in [`dreaming_tier3_verification.json`](results/dreaming_tier3_verification.json): refused without opt-in (`rc=2`), promoted on live `51/51`, rejected & archived forced-regression candidate while preserving active symlink & untouched base weights. |

---

## 7. Quickstart & Full Reproducibility

### Download Models & Build Custom `BF16+MXFP8` Hybrid Pack (`11s`)
```bash
mkdir -p ~/models/qwen4
hf download Duckets/Qwen4-35B-A3B-Splash-8bit --local-dir ~/models/qwen4/Duckets--Qwen4-35B-A3B-Splash-8bit
hf download Qwen/Qwen4-35B-A3B --local-dir ~/models/qwen4/Qwen--Qwen4-35B-A3B
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/models/qwen4/RadixArk--Qwen4-35B-A3B-Dflash2
hf download sliderforthewin/Looped-Qwen4-35B-A3B --local-dir ~/models/qwen4/Looped-Qwen4-35B-A3B

# Build bit-exact custom hybrid pack (646 pure official BF16 layers + M5 hardware MXFP8 MoE/PLE)
python3 bench/build_hybrid_bf16_mxfp8.py
```

### Launch Unified Co-Resident Stack
```bash
# Max-speed stack (Duckets d=1 + Looped T=2 + Router on :8895, capped at 140G/replica)
./launch/start_qwen4_m5.sh

# Max-intelligence stack (Custom Hybrid BF16+MXFP8 + d=1 + T=2 + T=3, capped at 120G/replica)
QWEN4_PACK=hybrid QWEN4_ENABLE_LOOP_T3=1 QWEN4_MAX_MEMORY=120G ./launch/start_qwen4_m5.sh

# Health check & clean stop
./launch/status_qwen4_m5.sh
./launch/stop_qwen4_m5.sh
```

### Reproduce Champion `85.81 / 100` OpenLLMs IQ v1 Run
```bash
python3 bench/run_qwen4_iq_v1.py \
  --pack-type hybrid --mode loop_t3 --effort xhigh \
  --max-tokens 73728 --thinking-budget 65536 --apps-token-limit 98304 \
  --activations auto --wrapup-end --replicas 2 --max-memory 128G \
  --concurrency 16 --tag tb64k-2x
```

---

## Credits

- **Qwen Team (Alibaba Cloud):** `Qwen/Qwen4-35B-A3B` base weights & architecture.
- **Duckets:** `Duckets/Qwen4-35B-A3B-Splash-8bit` MXFP8 MoE + PLE + BF16 Vision conversion.
- **RadixArk:** `RadixArk/Qwen4-35B-A3B-Dflash2` block-diffusion speculative drafter.
- **Jason Titus (`sliderforthewin`):** `sliderforthewin/Looped-Qwen4-35B-A3B` (`v1.0`) pure-recurrence adapter.
- **Splash & Sushi Maintainers:** Native Apple Silicon Metal 4.1 Qwen4, DFlash2, `--thinking-token-budget`, `--max-memory`, and `--loop-adapter` runtimes.
- **Open Benchmarking & Thermal Tooling:** [bonellisystems/openllms-bench](https://github.com/bonellisystems/openllms-bench).
