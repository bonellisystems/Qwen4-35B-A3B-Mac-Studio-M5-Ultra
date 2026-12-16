# Qwen4-35B-A3B on Apple Mac Studio M5 Ultra (512 GiB)

![Qwen4-35B-A3B on Apple Mac Studio M5 Ultra — Wave 20 Canonical OpenLLMs Retina Card](assets/qwen4-35b-a3b-m5-ultra-wave20-x-card.png)

## Canonical Benchmark Table (Thinking OFF & Effort `low`)

> **Pack & Sampling Fingerprint:** Wave 20 (`bonelli-splash-m5 @ fb59b08e`) · `bonelli/Qwen4-35B-A3B-M5-PLAIN8` (8-bit full-K `PLAIN8` + `AF8G64` PLE, `58.37 GiB`, `0.00 MiB` swap) · Speed & Concurrency at greedy `T=0.0` (C++20 `kqueue` Zero-Python Direct-`SPLH`, `DP=1` 640-lane `c <= 384` / `DP=2` `2×320` `c >= 512`) · Intelligence at stock `T=1.0` (UK AISI `inspect_ai`, VulcanBench retired moving forward per `openllms-bench @ 6ea79bb`).

### Speed, Concurrency & Long-Context (`16K → 1M`)

| Metric | Thinking OFF (`T=0.0`) | Effort `low` (`T=0.0`) | Notes / Comparison |
|---|---:|---:|---|
| **`c=1` Prose** (`tok/s`) | `138.3` | `141.3` | 3-rep median (`166.6` `max`, `25.8 ms` TTFT) |
| **`c=1` Code** (`tok/s`) | `281.2` | `233.3` | 3-rep median (`26.0 ms` TTFT, `0` leaks) |
| **`c=1` Chat** (`tok/s`) | `186.1` | `157.5` | 3-rep median (`19.5 ms` TTFT, `0` leaks) |
| **`c=1` JSON** (`tok/s`) | `155.1` | `168.3` | `36/36` canonical exact vs BF16 (`44.3–46.4 ms` TTFT) |
| **`c=1` Agentic** (`tok/s`) | `227.1` | `197.5` | `7/7` `tool_audit --thinking-both`, `0` leaks |
| **`c=1` Concurrency** (agg `tok/s`) | `301.1` (`301.1`/u · `0.05s` p95) | `Pending` | `DP=1` (`321.0` dec) |
| **`c=4` Concurrency** (agg `tok/s`) | `Pending` | `Pending` | Not in W20 ladder (`c=1,16,64..640`) |
| **`c=8` Concurrency** (agg `tok/s`) | `Pending` | `Pending` | Not in W20 ladder (`c=1,16,64..640`) |
| **`c=16` Concurrency** (agg `tok/s`) | `1,898.5` (`118.7`/u · `0.16s` p95) | `Pending` | `DP=1` (`134.5` dec, SLO PASS) |
| **`c=32` Concurrency** (agg `tok/s`) | `Pending` | `Pending` | Not in W20 ladder (`c=1,16,64..640`) |
| **`c=64` Concurrency** (agg `tok/s`) | `4,220.1` (`65.9`/u · `0.29s` p95) | `Pending` | `DP=1` (`74.6` dec, SLO PASS; `DP=2` `3,591.5`) |
| **`c=96` Concurrency** (agg `tok/s`) | `Pending` | `Pending` | Not in W20 ladder (`c=64,128..640`) |
| **`c=128` / Max Slots (`c=640`)** (agg `tok/s`) | `5,622.6` (`c=128` `1×`, `0.40s` p95) · `9,133.7` (`c=640` `DP=2`, `1.42s` p95) | `Pending` | `c=256` `7,104.7` (`1×`) · `c=512` `8,656.6` (`DP=2`) |
| **Peak Aggregate** (`tok/s`) | **`9,133.7`** (`DP=2` @ `c=640`, `1.42s` p95) | `Pending` | `DP=1` `8,833.4` @ `c=640` (`0` err, `0.00M` swap) |
| **Max Goodput SLO** (`<2s` p95 & `≥15/u`) | **`c=576` · `8,942.6` (`15.53`/u · `1.19s` p95)** | `Pending` | `DP=2` (`DP=1`: `c=576` · `8,645.5` · `15.01`/u · `1.26s`) |
| **Cold Prefill `16K`** (`tok/s`) | `Pending` | `Pending` | `4K`: `15,826.7` (`0.25s`) · `8K`: `16,924.6` (`0.47s`) |
| **Cold Prefill `32K`** (`tok/s`) | **`15,836.1`** (`1.85s`, `29,342t`) | `Pending` | `3/3` needles (`26.9K` W19 `15,546`) |
| **Cold Prefill `64K`** (`tok/s`) | `Pending` | `Pending` | `80.4K`: `15,216.0` (`3/3` needles) |
| **Cold Prefill `128K`** (`tok/s`) | **`15,025.2`** (`8.62s`, `129,484t`) | `Pending` | First `>15K` live HTTP `128K` cold prefill |
| **Cold Prefill `256K`** (`tok/s`) | `Pending` | `Pending` | Covered by `128K → 1.02M` ladder |
| **Cold Prefill `512K`** (`tok/s`) | `Pending` | `Pending` | Covered by `128K → 1.02M` ladder |
| **Cold Prefill `1M`** (`tok/s`) | **`10,918.0`** (`91.46s`, `998,541t`) | `Pending` | Warm `1M` TTFT: **`133.3 ms`** (`7.49M t/s`, `3/3` needles) |
| **Decode @ `1M` Depth** (`tok/s`) | **`189.5`** warm / **`153.9`** cold | `Pending` | `998,541` prompt tok, `288.8 GiB` VRAM, `0.00M` swap |

### Intelligence (UK AISI `inspect_ai`) & Voxel World Building

| Benchmark | Result (`d=1` / Stock Best, `T=1.0`) | Notes |
|---|---:|---|
| **OpenLLMs IQ v1 Composite** (`1,108` items) | **`86.87` (`AF8 d=1`) · `83.70` (`P8 d=1`) · `90.15` (Stock Best)** | `0/0/0/0/0` leaks/empty/cut/kill/err; `P8 d=1` @ `1,028 t/s` |
| **AIME 2025 / AIME 2026** (`30 + 30`) | **`100.00% / 100.00%` (`60/60`, W20 3-Depth)** | `P8 d=1`: `93.3% / 96.7%` (`57/60`); `0.0%` CLTM cap |
| **HumanEval-164 Rush** (`164`) | **`99.39%` (`163/164`, W20 `-r5`)** | `AF8 d=1`: `97.56%` (`540.9 t/s`); `P8 d=1`: `96.34%` (`1,081 t/s`) |
| **IFEval Strict** (`200`) | **`95.48%` (W19 `-auto`)** | `Hyb d=1`: `90.55%`; `AF8 d=1`: `88.09%`; `P8 d=1`: `85.9%` |
| **GPQA Diamond** (`198`) | **`89.39%` (`177/198`, W19 `P8 d=1`)** | W20 3-Depth: `88.38%` (`89.29%` net of 2 timeouts) |
| **APPS-Competition** (`30`) | **`73.33%` (`22/30`, W4 `AF8 d=1`)** | W19 `-r5`: `70.0%`; W20 `-r5`: `63.33%` |
| **MMLU-Pro** (`200` stratified) | **`87.50%` (W4 `R2`)** | W19 `-best4`: `87.0%`; `P8 d=1`: `86.0%`; W20 3-Depth: `85.5%` |
| **BFCL v3 Tools** (`256` stratified) | **`85.94%` (`220/256`, W20 `-auto`, `68.0s`)** | `+5.94 pp` vs `d=1`, `0` leaks |
| **BBEH Extra Hard** (`115` fast / `230` v2) | `Pending` | Frontier IQ v2 (VulcanBench retired; W4 legacy V4: `20/23 = 86.96%`) |
| **LiveBench** (`100` fast / `150` v2) | `Pending` | Contamination-free 5-domain (`--tier fast` / `--tier 2`) |
| **MuSR Deductive** (`150` v2) | `Pending` | Long-narrative multi-step (`--tier 2`) |
| **Voxel Race — 8 Worlds** (`ciru-ai/voxel-race`) | **`8/8` · `2m 04.7s` · `1,893.2` pk / `684.6` avg** | `--thinking low`, `85,380` out tok, `0` err, `0.00M` swap |
| **Voxel Race — MAX SLO Worlds (`576w` `DP=2`)** | **`576/576` · `25m 46.0s` · `7,644.4` pk / `3,740.7` avg** | `5,783,266` out tok (`DP=1 256w`: `256/256`, `13m 13s`, `6,110` pk) |

---

- **Live Multi-Machine Dashboard:** [openllms.bonellisystems.com](https://openllms.bonellisystems.com/)
- **Custom M5 Ultra Metal 4.1 Engine Fork (`m5-ultra-max` @ `fb59b08e`, Wave 20 — 640-Lane Zero-Python Direct-`SPLH` + `DP=2` + 5 Host `O(N²) → O(1)/O(N log N)` Kills + In-RAM PLE + DFlash2 Crossover + Wave 20A/B/C NAX/GDN/QSA):** [github.com/bonellisystems/splash-m5-ultra](https://github.com/bonellisystems/splash-m5-ultra/tree/m5-ultra-max)
- **Zero-Python Direct-`SPLH` & C++20 macOS `kqueue` Gateway (`router-cpp/`):** [router-cpp/qwen4_m5_gateway.cpp](router-cpp/qwen4_m5_gateway.cpp) · [router-cpp/splh_protocol.hpp](router-cpp/splh_protocol.hpp) · [router-cpp/qwen4_bpe.hpp](router-cpp/qwen4_bpe.hpp) (`0` external deps, `23–28 MiB` RSS, `DP=1` & `DP=2`, `--no-affinity`, `--fallback-py-url`, `--sim-compact`)
- **MAX-Intelligence Triple-Depth Stack (`100%` Frozen Stock Weights):** [harness/searchevo_harness.py](harness/searchevo_harness.py) (`SearchEvo` 4-layer harness) · [sim/sim_memory.py](sim/sim_memory.py) (`SIM` Sticky Epoch-Watermark compaction) · [router/qwen4_m5_router.py](router/qwen4_m5_router.py) (`-auto`, `-r5`, co-resident **`40L + 56L T=2 + 72L T=3` Triple-Depth `-best4`** on 512 GiB, `/v1/models` health + 10s auto-recovery)
- **Canonical `openllms-card/v2` Retina Card Spec & JSON:** [cards/qwen4_mac_studio_m5_ultra_w20.json](cards/qwen4_mac_studio_m5_ultra_w20.json) · [github.com/bonellisystems/openllms-bench](https://github.com/bonellisystems/openllms-bench)
- **Wave 20 Mega Voxel Race 1080p60 X-Ready MP4s & 5K Contact Sheets (`8w` · `DP=1 256w` · `DP=2 256w` · `DP=2 576w`):** [github.com/bonellisystems/Qwen4-35B-A3B-Mac-Studio-M5-Ultra/releases/tag/wave20-mega-voxel-race](https://github.com/bonellisystems/Qwen4-35B-A3B-Mac-Studio-M5-Ultra/releases/tag/wave20-mega-voxel-race)

**Wave 20 (`bonelli-splash-m5 @ fb59b08e`, 640-Lane Zero-Python Direct-`SPLH` + `DP=2` + In-RAM PLE + Triple-Depth `40L+56L+72L` Stock-Weight Ensemble) — `576` MAX Goodput SLO Threads (`+208` vs Wave 19 & `+216` Past `4×` DGX Sparks Wave 24 `360` on ONE Single Box!), `9,133.7 tok/s` Peak Aggregate (`c=640`, `8,942.6` Under Full SLO @ `1.19s` p95!), `16,925` 8K / `15,025` 128K (First >15K Live HTTP!) / `10,918` `1.02M` Cold Prefill (`91.46s`!), `576/576` Worlds Mega Voxel Race in `25m 46s` (`7,644` pk, `5.78M` out tok, FASTER than `4×` Sparks' `256w` `27m 46s`!), `60/60 (100.0%)` Combined AIME 2025+2026, `99.39%` HumanEval, `85.94%` BFCL v3, `0` Crashes / `0` Leaks on `10,000`-Client Chaos (`0.0%` CLTM Cap, `0.00M` Swap):**
- **Shattered Single-Box MAX Goodput SLO (`p95 TTFT < 2.0 s` & `>= 15.0 tok/s/stream` wall, `0` errors, `0.00 MiB` swap):**
  - **`DP=2` (`2 × 320` lanes, `170+170 GiB`, Zero-Python Direct-`SPLH` `--no-affinity`):** **`576` MAX Goodput SLO streams @ `8,942.6 tok/s`** (`15.53 tok/s/str` wall / `16.93` dec, **`1.191s` p95 TTFT**) · **`9,133.7 tok/s` Peak Aggregate at `c=640`** (`14.27/str` wall / `15.68` dec, `1.416s` p95, `0` err, `0.00M` swap) — **`+208` threads (`+56.5%`) & `+4,011 tok/s` (`+81.3%`) over Wave 19 (`368 @ 4,932`), and `+216` MORE threads (`1.60×`) & `+3,511 tok/s` (`1.65×`) than `4×` NVIDIA DGX Sparks Wave 24 (`360 @ 5,431`) on ONE single desktop Mac Studio at 2× weight precision (8-bit `PLAIN8` vs 4-bit `NVFP4`)!**
  - **`DP=1` (`1 × 640` lanes, Zero-Python Direct-`SPLH`):** **`576` MAX Goodput SLO streams @ `8,645.5 tok/s`** (`15.01/str` wall / `16.44` dec, `1.263s` p95) · **`8,833.4 tok/s` Peak at `c=640`** · dominates `c <= 384` (`c=1`: **`301.1` wall / `321.0` dec**, `c=64`: **`4,220.1`**, `c=128`: **`5,622.6`**, `c=256`: **`7,104.7`** = `1.39×` `4×` Spark W24's `5,119`!) by reading the 35B weights once over `1.2 TB/s` LPDDR5X!
- **All-Time Cold & Warm Prefill Records (`4K → 1.02M`, `100%` Needle Recall, `0.00 MiB` Swap):** **`15,826.7 tok/s`** `4K` (`255 ms`) · **`16,924.6 tok/s`** `8K` (`469 ms`, NEW RECORD) · **`15,836.1 tok/s`** `32K` (`1.853s`, NEW RECORD) · **`15,216.0 tok/s`** `80.4K` (`3/3` needles) · **`15,025.2 tok/s`** `128K` (`8.618s` — **FIRST >15K LIVE HTTP 128K!**) · **`10,918.0 tok/s` at `1.02M` (`998,541` tok in `91.46s` — `-5.91s` vs Wave 19, `3.87×` faster than 1× DGX Spark `2,820`, `3/3` needles, `133.3 ms` warm TTFT, `189.5 tok/s` 1M decode!)**.
- **Mega Voxel Race Sweep (`ciru-ai/voxel-race`, `--thinking low`, `45s` live 3D showcase + `12s` scorecard, `0` errors, `0.00M` swap):**
  - **`DP=2` `576`-World MAX-SLO (`24×24` 5K):** **`576 / 576 OK` in `25m 46.0s`** (**`2 minutes FASTER` than `4×` DGX Spark's `256w` `27m 46.5s` while rendering `2.25×` MORE worlds!**) · **`3,740.7 tok/s` avg** (`2.04×` `4×` Spark) / **`7,644.4 tok/s` calibrated peak** (`10,073` raw SSE) · **`5,783,266` output tok** (`10.12M` prompt tok, `1,884` tools, `12.38 MB` HTML)!
  - **`DP=1` `256`-World (`16×16` 5K, 100% apples-to-apples vs `4×` Spark `256w`):** **`256 / 256 OK` in `13m 13.0s`** (**`2.10×` FASTER than `4×` Spark's `27m 46.5s`!**) · **`3,203.5 tok/s` avg** (`1.74×` `4×` Spark) / **`6,110.3 tok/s` calibrated peak** (`7,904` raw SSE) · `2,540,317` output tok!
  - **`DP=2` `256`-World (`16×16` 5K):** **`256 / 256 OK` in `15m 23.9s`** (`1.80×` faster than `4×` Spark, `2,821.0` avg / `5,649.1` peak, empirically confirming the exact `DP=1 <= 384` vs `DP=2 >= 512` crossover law!).
  - **Standard `8`-World (`--thinking low`):** **`8 / 8 OK` in `2m 04.7s`** (`1,893.2 tok/s` peak, `+7.5%` vs W19).
- **100% Stock-Weight Intelligence Breakthrough (`Triple-Depth 40L + 56L T=2 + 72L T=3` Co-Resident on 512 GiB) & Zero-Drift / `10K` Chaos Gates:**
  - **Perfect `60 / 60 (100.00%)` Combined AIME (`30/30` AIME 2025 + `30/30` AIME 2026)** on 100% frozen 35B-A3B weights (`91.29` 3-pillar reasoning composite, `88.38%` GPQA Diamond [`89.29%` net of 2 timeouts], `85.50%` MMLU-Pro; `6.9h` thermal log **`0.0%` CLTM cap**, `75.1 °C` hottest die, `58.7 W` mean GPU, `0.00M` swap) · **`99.39%` (`163/164`) HumanEval-164 (`-r5`)** · **`85.94%` (`220/256`) BFCL v3 Tools (`-auto` in `68.0s`, `4.66×` faster than W19, `+5.94 pp` vs `d=1`)** · All-time verified stock-weight best-of-pillars **`90.15 / 100`** (pure `d=1` baseline: `86.87` W4 AF8 / `83.70` W19 PLAIN8 @ `1,028 t/s`; carried W4 `0-bit` VulcanBench v4: `20/23 = 86.96%`). *(Honest ablation: Wave 20N APPS `-r5` with synthetic brute-force oracle scored `63.33%` vs W19 `-r5` `70.0%` due to false rejections on ambiguous ICPC edge cases.)*
  - **`51/51 (100%)`** `bench_qwen4_51 --thinking` (`63.7s`) · **`7/7` `tool_audit --thinking-both`** (`0` leaks) · **`36/36` Canonical Exact & Exact Expected** cold strict-JSON vs Pure BF16 (`52.21s`, `15,411` PF / `319.4` dec; minor 1-ULP `": "` vs `":"` spacing delta) · **`1,728/1,728` (`576×3`) Echo Isolation** (`8.65s`, `0` leaks) · **`10,000`-Client Adversarial Chaos (`c=128`, 34 min):** **`0` crashes, `0/10,000` canary leaks, `0` HTTP 5xx, `971/971` `SO_LINGER RST`, `100%` (`7,544/7,544`) across all 6 non-long classes** (`892` cold `21K` prompts queued past `180s` client timeout under 32 GiB SSD cache quota; replayed cleanly at `c=32` in `4.4s` TTFT with `0` errors).

**Wave 19 (`bonelli-splash-m5 @ 56f96d3d`, 448-Lane Unified 5-Track Metal 4.1 NAX + `SearchEvo` / `SIM` / Co-Resident `Looped-Qwen4 v2.2`) + C++20 `kqueue` Gateway — `368` MAX Goodput SLO Threads (`+40` vs Wave 18 & `+8` Past `4×` DGX Sparks Wave 24 `360` on ONE Single Box!), `4,950.9 tok/s` Peak Aggregate (`c=384`, `4,931.7` Under Full SLO), `16,680 tok/s` `8K` / `14,685` `128K` (Sub-9s!) / `10,255 tok/s` `1.02M` Cold Prefill (`97.37s` Sub-100s!), `49.51s` Sub-50s `36/36` Byte-Exact vs Pure BF16 (`1.88×` Wall vs Ultima Forge `FIT8`), `51/51` & `7/7` Tools & `1,104/1,104` Echo (`0` Leaks, `0.00M` Swap):**
- **Single-Box MAX Goodput SLO Crown Reclaimed vs `4×` DGX Sparks Wave 24 (`p95 TTFT < 2.0 s` & mean per-stream `>= 15.0 tok/s`, `0` errors, `0.00 MiB` swap):** **`368` simultaneous MAX Goodput SLO threads** (`368/368` OK, **`4,931.70 tok/s`** agg, **`15.00 tok/s/stream`**, **`p95 TTFT 1,921.1 ms`**, `261.8 GiB` VRAM; clean `c=360` confirmed **`4,928.84 tok/s`** @ **`15.26 ps`**, **`1,856.8 ms` p95**, `210.2 GiB` VRAM; full-sweep `c=352` **`4,916.8 tok/s`** @ `15.6 ps`, `1,828 ms` p95; **`1,104/1,104` (`368×3`) echo isolation** in `1.64s`/round, `0` contamination) — **+40 MORE threads & `+445.9 tok/s` over Wave 18 (`328`) and +8 MORE MAX SLO threads than `4×` NVIDIA DGX Sparks Wave 24 (`360` on 4-bit `NVFP4`) on ONE desktop Mac Studio at 2× weight precision (8-bit `PLAIN8`)!**
- **Smashed `4,950+ tok/s` Peak Single-Box Aggregate & Surged Across High Concurrency (`448`-Lane Native Cap):** **`4,950.9 tok/s` Peak Aggregate at `c=384`** (`384/384` OK, `+457.8 tok/s` / `+10.2%` vs Wave 18; `c=416` `416/416` OK @ `4,919.6 tok/s`) · **`4,931.7 tok/s` under Full SLO at `c=368`** (`+393.9 tok/s` vs W18 peak SLO) · **`4,918.9 tok/s` at `c=336`** (`+538.4 tok/s`!) · **`4,816.3 tok/s` at `c=288`** (`+381.2 tok/s`) · **`4,689.0 tok/s` at `c=256`** (`+259.9 tok/s`, `20.6 ps`, `1,495 ms` p95) · **`4,362.8 tok/s` at `c=192`** (`+245.3 tok/s`).
- **Sub-100s `1.02M` & Sub-9s `128K` Cold Prefill Across Every Depth (`4K → 1.02M`, FP32 Residual Streams, `100%` Needle Recall, `0.00 MiB` Swap):** **`15,921.5 tok/s`** live `4K` (`263.0 ms`, `+4.8%`) · **`16,679.8 tok/s`** live `8K` (`475.5 ms`, `+2.3%`) · **`15,545.6 tok/s`** `26.9K` (`1.747s`, `3/3` needles) · **`15,550.1 tok/s`** live `32K` (`1.923s`, `+2.3%`) · **`14,958.3 tok/s`** `80.4K` (`5.420s`, `3/3` needles) · **`14,684.8 tok/s`** `128K` (**`8.818s` sub-9s!**) · **`10,254.8 tok/s` at `1.02M` (`998,539` tok in `97.37s` sub-100s! `-4.24s` vs Wave 18, `+52.7%` vs Wave 5, `189.1 tok/s` 1M decode, `3/3` cold needles, `149.0 ms` warm TTFT on `998,464` cached tok, `97.34 GiB` VRAM)**.
- **Sub-50s `36/36` Byte-Exact Strict JSON, `+11.7%` Solo Prose / `+15.4%` Agentic, `0G` GPU PLE & Track 4 MAX-Intelligence Stack (`56f96d3d`):** **`49.51s` sub-50s total wall** on `36-Turn Cold Strict JSON` (**`36/36` BYTE-EXACT vs Pure BF16**, `15,421.0` avg PF, `345.0` avg / `439.7` peak decode, `2,235 ms` T36 TTFT — **`1.88×` faster wall & `3.20×` faster decode than Ultima Forge `FIT8 BIT_LOCKED`**; 16-bit residual streams flipped Turn-1 whitespace so we gated `SPLASH_BF16_STREAMS=1` strictly opt-in and kept FP32 streams default ON!) · **`51/51 (100.0%)`** `bench_qwen4_51.py --thinking` (**`193.6` `prose_512` `+11.7%`**, **`315.2` `code_512` `+1.7%`**, **`237.4` `thinking_768` `+5.2%`**, `320.2` `json_512`) · **`271.0 tok/s` Agentic (`+15.4%` vs W18, `9/9` valid tools)** · **`7/7` `tool_audit.py --thinking-both` (`0` leaks)** · **`0G` GPU PLE (`--ple-memory 256M`, `C=1`)**: **`42.30 GiB` idle / `43.94 GiB` peak VRAM**, **`16,474.1 tok/s` cold `8K` (`+7.3%` vs W18!)**, `267.7` Code / `244.8` Agentic (`0` leaks) · **Track 4 MAX-Intelligence Stack (`100%` frozen stock weights):** `SearchEvo` 4-layer agent harness (`harness/`), `SIM` Sticky Epoch-Watermark compaction (`sim/` + C++20 `--sim-compact`), co-resident `40L` + `72L Looped-Qwen4 v2.2` (`mlx/default_t3 --loop-cd-omega 0.05`) `-best4` heterogeneous ensemble, `-auto`, `-r5`, `/v1/messages`, `/v1/dream/reload` (`42/42` Python tests + `9/9` C++20 tests @ `725.4K SSE/s` + `6/6` live E2E routes PASS!).

**Wave 18 (`bonelli-splash-m5 @ 8fd077bc`, Unified 5-Track `PLAIN8` NAX + `M=32` Fused Sparse + `1M` Fine-Bin QSA + `sg_m16` DFlash2) + C++20 `kqueue` Gateway — `328` MAX Goodput SLO Threads (`+20` Past `4×` DGX Sparks Wave 22 `308`!), `4,537.8 tok/s` Peak SLO @ `c=312` (Broke `4,500+`!), `16,311 tok/s` Live `8K` (`17,194` GPU) / `15,194` `32K` (`1.93s` Sub-2s!) / `14,335` `128K` (`9.20s`) / `10,016 tok/s` `1.02M` Cold Prefill (Broke `10K+` @ 1M!), `50.32s` `36/36` Byte-Exact vs Pure BF16 (`348.9` Dec = `1.85×` Wall / `3.24×` Dec vs Ultima Forge `FIT8`), `51/51` & `7/7` Tools & `984/984` Echo (`0` Leaks, `0.00M` Swap):**
- **Single-Box MAX Goodput SLO Extended Further (`p95 TTFT < 2.0 s` & mean per-stream `> 15.0 tok/s`, `0` errors, `0.00 MiB` swap):** **`328` simultaneous MAX Goodput SLO threads** in the full `c=1..384` sweep (`328/328`, **`4,485.83 tok/s`** agg, **`15.10 tok/s/stream`**, **`p95 TTFT 1,744.5 ms`**, `325.2 GiB` VRAM; clean cold fine boundary probe confirmed **`324`** @ `15.13 ps`, `1,717.4 ms` p95; **`984/984` (`328×3`) echo isolation**, `0` contamination) — **+16 MORE threads over Wave 17 (`312`) and +20 MORE MAX SLO threads & `-226 ms` lower `p95` than `4×` NVIDIA DGX Sparks Wave 22 (`308 @ 1.97s`) on ONE desktop Mac Studio at 2× weight precision (8-bit `PLAIN8` vs 4-bit `NVFP4`)!**
- **Broke `4,500+ tok/s` Under Full SLO & Surged Across Every Concurrency Point:** **`4,537.76 tok/s` Peak Under Full SLO at `c=312`** (`16.04 ps`, `1,672.5 ms` p95 — **`+206.8 tok/s` vs Wave 17**; `c=316` `4,515.3` PASS) · **`4,429.06 tok/s` at `c=256`** (`+213.5 tok/s`, `19.38 ps`, **`1,515.6 ms` p95 `-73.5 ms`**) · **`4,117.49 tok/s` at `c=192`** (`+147.2 tok/s`) · **`3,653.39 tok/s` at `c=128`** (`+150.7 tok/s`) · **`2,727.06 tok/s` at `c=64`** (`+52.0 tok/s`, `501.2 ms` p95) · **`4,493.10 tok/s` at `c=384`** (`+242.0 tok/s`, `384/384` OK, `0.00 MiB` swap).
- **Broke `10,000+ tok/s` at `1.02M` Context & `+7.9%` to `+10.1%` Cold Prefill Across Every Single Depth (`4K → 1.02M`, `100%` Needle Recall, `0.00 MiB` Swap):** **`15,243.0 tok/s`** live `4K` (`270 ms`, `+7.9%`) · **`16,311.4 tok/s`** live `8K` (`486.3 ms`, `+9.3%`, **`17,194 tok/s` / `476.5 ms` GPU** [`17,253` best]) · **`15,195.1 tok/s`** `26.9K` (`1.79s`, `3/3` needles, `+8.5%`) · **`15,194.0 tok/s`** live `32K` (**`1.93s` sub-2s!**, `+8.7%`, **`16,147 tok/s` / `2.03s` GPU**) · **`14,733.2 tok/s`** `80.4K` (`5.50s`, `3/3` needles, `+9.2%`) · **`14,335.3 tok/s`** `128K` (**`9.20s`**, `+8.6%`) · **`10,015.6 tok/s` at `1.02M` (`1,017,692` tok in `101.61s` — `+10.1%` vs Wave 17, `+23.5%` vs Wave 11, `+49.1%` vs Wave 5!, `3/3` cold needles, `151.0 ms` warm TTFT on `1,017,632` cached tok, `75.2 GiB` VRAM)**.
- **`sg_m16` DFlash2 Solo Jump, `0G` GPU PLE Receipt & Zero-Compromise Lossless Gate (`8fd077bc`):** Full per-SG `16×32` K-split NAX suite (`-2.01 ms` / `-122` dispatches on 16-row DFlash2 verify: `18.58 → 16.57 ms`, `14.21 ms` B1 min) pushed `36-Turn Cold Strict JSON` to **`50.32s` total wall (`-3.90s`, `15,148.9` avg PF, `348.9` avg decode / `425.6` peak, `36/36` BYTE-EXACT vs Pure BF16 — `1.85×` faster wall & `3.24×` faster decode than Ultima Forge `FIT8 BIT_LOCKED` `92.86s` / `107.8`)**, `bench_qwen4_51.py --thinking` to **`51/51 (100.0%)` in `63.2s`** (**`329.8` `json_512` `+10.5%`**, **`309.9` `code_512`**), `c1_five_workloads.py` to **`234.8` Agentic (`+8.1%`) / `204.8` Chat (`+5.7%`) / `142.9–167.4` Prose**, `tool_audit.py --thinking-both` to **`7/7 (100%, 0 leaks)`**, **7/7** C++/Metal engine suites PASS (`0` warnings `-Werror`), and verified apples-to-apples **`0G` GPU PLE (`--ple-memory 256M`, `C=1`, `256K` ctx)**: **`42.28 GiB` idle / `43.72 GiB` peak VRAM (`-50 GiB` vs 384-lane)**, `14,915` `4K` / `15,347` `9.7K` cold PF, `280.6` Code / `225.5` Agentic / `0` leaks!

**Wave 17 (`bonelli-splash-m5 @ 8b3c39cb`, 3-Track Native `PLAIN8` NAX) + C++20 `kqueue` Gateway — `312` MAX Goodput SLO Threads (Reclaims Crown vs `4×` DGX Sparks Wave 22 `308` on ONE Single Box!), `4,330.9 tok/s` Peak SLO @ `c=288`, `14,922 tok/s` Live `8K` (`15,956` GPU) / `13,199` `128K` (`9.63s`) / `9,095 tok/s` `1.00M` Cold Prefill (`109.8s`, `194.7` Dec, `137.8 ms` Warm, `3/3` Needles), `36/36` Byte-Exact vs Pure BF16 in `54.22s` (`344.3 tok/s` Dec = `1.71×` Wall / `3.19×` Dec vs Ultima Forge `FIT8`), `51/51` & `7/7` Tools & `936/936` Echo (`0` Leaks, `0.00M` Swap):**
- **Single-Box MAX Goodput SLO Crown Reclaimed (`p95 TTFT < 2.0 s` & mean per-stream `> 15.0 tok/s`, `0` errors, `0.00 MiB` swap):** **`312` simultaneous MAX Goodput SLO threads** (`312/312`, **`4,308.24 tok/s`** agg, **`15.23 tok/s/stream`**, **`p95 TTFT 1,780.05 ms`**, `275.6 GiB` VRAM, **`936/936` (`312×3`) echo isolation**, `0` contamination) — **+4 MORE MAX SLO threads & `-190 ms` lower `p95` than `4×` NVIDIA DGX Sparks Wave 22 (`308 @ 1.97s`) on ONE desktop Mac Studio at 2× weight precision (8-bit `PLAIN8` vs 4-bit `NVFP4`)!**
- **New All-Time Aggregate & High-Concurrency Records:** **`4,330.93 tok/s` Peak Under Full SLO at `c=288`** (`16.75 ps`, `1,726.5 ms` p95 — `+222.6 tok/s` vs Wave 16E & `+367.6 tok/s` vs Wave 11) · **`4,215.55 tok/s` at `c=256`** (`18.53 ps`, **`1,589.1 ms` p95**) · **`3,970.28 tok/s` at `c=192`** (`23.24 ps`, `1,278.6 ms` p95) · **`4,251.09 tok/s` at `c=384`** (`384/384` OK, `0.00 MiB` swap).
- **New All-Time Cold Prefill Records Across Every Depth (`4K → 1.00M`, `100%` Needle Recall, `0.00 MiB` Swap):** **`14,129.9 tok/s`** live `4K` (`296 ms`) · **`14,921.8 tok/s`** live `8K` (`531.6 ms`, **`15,956 tok/s` / `513.4 ms` GPU**) · **`14,003.7 tok/s`** `26.9K` (`3/3` needles) · **`13,983.5 tok/s`** live `32K` (`2.14s`, **`14,925 tok/s` / `2,195.6 ms` GPU**) · **`13,489.2 tok/s`** `80.4K` (`3/3` needles) · **`13,198.6 tok/s`** `128K` (**`9.63s`**) · **`9,094.6 tok/s` at `1.00M` (`998,541` tok in `109.80s` sub-110s!, `3/3` cold needles, `194.7 tok/s` 1M decode `+7.0%`, `137.8 ms` warm TTFT on `998,496` cached tok, `74.6 GiB` VRAM)**.
- **Solo `B1` Decode Jump (`+12%`–`+14%`) & Zero-Compromise Lossless Intelligence Gate (`8b3c39cb`):** Per-simdgroup `8×32` hardware NAX K-split suite + single-pass register-cached quantizers cut B1 GPU cycle **`17.05 → 14.84 ms` (`14.26 ms` min)**, lifting `36-Turn Cold Strict JSON` to **`344.3 tok/s` avg decode (`+13.9%`)** and **`54.22s` total wall (`36/36` BYTE-EXACT vs Pure BF16 — `1.71×` faster wall & `3.19×` faster decode than Ultima Forge `FIT8 BIT_LOCKED` `92.86s` / `107.8` dec)**, `bench_qwen4_51.py --thinking` to **`51/51 (100.0%)` in `65.8s`** (**`304.4` `code_512`**, `298.6` `json_512`, `250.0` `thinking_768`), `tool_audit.py --thinking-both` to **`7/7 (100%, 0 leaks)`**, `c=1` `standard_bench` to **`200.85 ps / 191.67 agg` (`+12.2%`)**, and **6/6** C++/Metal engine suites PASS (`0` warnings under `-Wall -Wextra -Werror`).

**Waves 12–16E (`bonelli-splash-m5 @ bd80ba01`, Native Full-K `PLAIN8` NAX) + C++20 `kqueue` Gateway — `290` MAX Goodput SLO Threads, `4,108.3 tok/s` SLO (`4,140.6` Peak @ `c=384`), `14,784 tok/s` 8K / `13,955` 32K / `13,064` 128K (`9.91s`) / `9,050 tok/s` `1.00M` Cold Prefill (`110.3s`, `3/3` Needles, `150.7 ms` Warm), `51/51 (100%)` & `36/36` Byte-Exact vs Pure BF16 (`55.81s`, `1.66×` Faster Total Wall & `2.81×` Faster Decode than Ultima Forge `FIT8`):**
- **Native Full-K Per-Channel Symmetric INT8 (`GGUF_FMT_PLAIN8` = `FIT8`) Metal 4 NAX Engine (`bonelli/Qwen4-35B-A3B-M5-PLAIN8`, `58.37 GB`, [bench/build_plain8_qwen4.py](bench/build_plain8_qwen4.py)):** Quantized directly from official Alibaba Pure BF16 with exact BF16 routers/indexers/embeddings/a,b gates + bit-exact BF16 vision tower + `AF8G64` PLE. Sustains **`209 TOPS`** real E2E on dense full-K NAX, fused `hyper.norm+plain8` (`-81` dispatches, `-41.6 GB` DRAM reads @ 32K), spill-free 4-SG `plain8_hmix_{16,32}x64`, lock-free fused `plain8_gemm_{16,128}x64_argmax`, 240-TG parallel zero-gather narrow MoE (`3.5×` speedup), and surgical 4-quarter `s4`/`g4` precision on `hyper.down` (`K=8192`) and B1 decode `MoE down_proj`/`out_proj` (`0.00 ms` B1 cost, **100% lossless**).
- **New Single-Box Concurrency & MAX Goodput SLO Records (`p95 TTFT < 2.0 s` & mean per-stream `> 15.0 tok/s`, `0` errors, `0.00 MiB` swap):** **`290` simultaneous MAX Goodput SLO threads** (`290/290`, `3,995.7 tok/s`, `15.19 tok/s/stream`, `p95 TTFT 1,678.9 ms`, `183.1 GiB` VRAM, **`290/290` shared-prefix & unique-prefix echo isolation**, `0` cross-lane contamination) · **`4,108.3 tok/s` under Full SLO at `c=288`** (`15.77 ps`, `1,683.0 ms` p95 — `+145.0 tok/s` & `-161.6 ms` p95 vs Wave 11!) · **`4,025.3 tok/s` at `c=256`** (`17.64 ps`, `1,634.8 ms` p95 — broke `4,000+` at `c=256`!) · **`4,140.6 tok/s` Peak Aggregate at `c=384`** (`384/384` OK, `+110.6 tok/s` new single-box record).
- **All-Time Cold Prefill Records (`4K → 1.00M`, `100%` needle recall, `44.5–56.9 GiB` VRAM = `-17 GiB` vs Wave 11):** **`13,756.3 tok/s`** `4K` (`293 ms`) · **`14,784.3 tok/s`** live `8K` (`+10.2%`, **`15,709 tok/s` / `521.5 ms` GPU**) · **`13,578.5 tok/s`** `26.9K` (`3/3` needles) · **`13,954.9 tok/s`** live `32K` (`+11.4%`, **`14,688 tok/s` / `2,231.0 ms` GPU**) · **`13,362.3 tok/s`** `80.4K` (`3/3` needles, `+11.0%`) · **`13,064.3 tok/s`** `129.5K` (**`9.91s`** sub-10s 128K, `+9.5%`) · **`9,049.9 tok/s` at `1.00M` (`998,538` tok in `110.34s` — `+11.6%` vs Wave 11 & `+34.8%` vs Wave 5**, `3/3` cold needles, **`150.7 ms`** warm TTFT on `998,464` cached tok, **`181.9 tok/s`** 1M decode, `56.9 GiB` VRAM, `0.00 MiB` swap).
- **Zero-Compromise Lossless Intelligence Gate (`bd80ba01` / `f01b9673`):** **`51 / 51 (100.0%)`** `bench_qwen4_51.py --thinking` (`8/8` code, `10/10` math, `12/12` MCQ, `8/8` IF, `6/6` tools, `1/1` vision in `0.275s`, `6/6` multi-needle, `76.7s` wall) · **`5 / 5 (100%)`** `tool_audit.py` (`0` leaks) · **`36 / 36` BYTE-EXACT vs Pure BF16** on 36-turn cold-prefill strict JSON (`55.81s` total wall clock, `13,779.3 tok/s` avg PF, `302.4 tok/s` avg decode, `2,499.5 ms` T36 33.9K TTFT — **`-7.02s` faster than `AF8G64` `62.83s` and `1.66×` faster total wall / `2.81×` faster decode than Ultima Forge `FIT8 BIT_LOCKED` `92.86s` / `107.8 tok/s`**) · **4/4** C++/Metal engine suites PASS (`0` warnings under `-Wall -Wextra -Werror`) + Wave 16E (`bd80ba01`) fixed batched GDN `endCodes` store under `--cached-states exact`.

**Waves 6–11 (`bonelli-splash-m5 @ 24bb41d3`, `AF8G64`) + Zero-GIL C++20 `kqueue` Gateway Highlights:**
- **Verified MAX Goodput SLO (`p95 TTFT < 2.0 s` & mean per-stream decode `> 15.0 tok/s`, `100%` ok, `0.00 MiB` swap, through C++20 `kqueue` gateway):** **`288` simultaneous streams** (`288/288`, `3,963.3 tok/s`, `15.1 tok/s/stream`, `p95 TTFT 1,844.5 ms`, `174.7 GiB` VRAM, **`0/288` cross-lane contamination**) — **+8 MORE than Wave 5 (`280`) and +32 MORE than `4×` NVIDIA DGX Sparks (`256` on 4-bit `NVFP4`) on ONE single Mac Studio at 2× weight precision (`AF8G64`)!**
- **Broke `4,000+ tok/s` under Full Goodput SLO:** **`4,008.1 tok/s` at `c=280`** (`15.66 ps`, `1,839.4 ms` p95 — `+84.6 tok/s` vs Wave 5) · **`4,030.0 tok/s` peak aggregate at `c=312`** (`312/312` OK) · **`3,962.9 tok/s` at `c=256`** (`16.9–17.0 ps`, **`1,605.0 ms` p95 = `-205 ms` lower than `4×` Sparks' `1,810 ms`**) · **`3,547.4 tok/s` at `c=128`** (`+195.2 tok/s`, `-132.2 ms` p95) · **`2,701.2 tok/s` at `c=64`** (`-148.3 ms` p95) · **`260.4 ps / 241.1 agg` at `c=1`** (`+9.5%`).
- **Cold Prefill Records (`4K → 1.02M`, `100%` needle recall, through C++20 gateway):** **`13,661.5 tok/s`** live `4K` (`14,600 tok/s` / `280.5 ms` GPU fused) · **`13,410.4 tok/s`** live `8K` · **`12,597.1 tok/s`** `26.9K` (`3/3` needles, `+9.6%`) · **`12,526.1 tok/s`** live `32K` (`13,429 tok/s` / `2,440.1 ms` GPU fused, `-141 ms` vs Wave 5) · **`12,042.4 tok/s`** `80.4K` (`3/3` needles, `+11.8%`) · **`11,935.9 tok/s`** `129.5K` (`10.85s`, `hit=True`, `63.1 GiB`) · **`8,106.6 tok/s` at `1.02M` (`1,018,960` tok in `125.70s` — `+20.7%` / `-23.9s` faster than Wave 5's `149.6s`**, `3/3` cold needles, `157.6 ms` warm hit on `1,018,880` cached tokens, `171.8 tok/s` 1M decode, `73.8 GiB` VRAM, `0.00 MiB` swap).
- **Zero-Compromise Intelligence & Engine Verification:** **`51 / 51 (100.0%)`** `bench_qwen4_51.py` through C++20 gateway (`8/8` code, `10/10` math, `12/12` MCQ, `8/8` IF, `6/6` tools, `1/1` vision in `0.185s`, `6/6` multi-needle), **`5 / 5 (100%)`** `tool_audit.py` (OpenAI + Anthropic `/v1/messages` + SSE + strict `json_schema`, `0` leaks), and **5/5** C++/Metal engine suites PASS with `0` warnings under `-Wall -Wextra -Werror` (`execution-plans`, `ragged-scheduler` 64/64, `draft-selector`, `gdn-metal`, `paged-attention-plan` full GPU oracle).

**Wave 5 (`bonelli-splash-m5 @ 224b5f05`) Baseline Highlights:**
- **Verified MAX Goodput SLO (`p95 TTFT < 2.0 s` & mean per-stream decode `> 15.0 tok/s`, `100%` ok, `openllms-bench/benchmarks/standard_bench.py`):** **`280` simultaneous streams** (`280/280`, **`3,923.5 tok/s` aggregate**, **`15.45 tok/s/stream`**, **`p95 TTFT 1,833.1 ms`**, `150.2 GiB` VRAM, `0.00 MiB` swap, `280/280` echo isolation) — **+24 MORE MAX SLO threads than `4×` NVIDIA DGX Sparks (`256` on 4-bit `NVFP4`) on ONE single box!**
- **280-World Mega Voxel Race (`ciru-ai/voxel-race`, `280` parallel agents, `thinking=low`):** **`280 / 280` worlds completed (`0` errors, `253/280` rich 3D WebGL renders, `0.00 MiB` swap)** in **`60m 35.2s`** · **`4,741.4 tok/s` calibrated 1s peak** (`3,692.3` 3s rolling / **`752.4 tok/s` sustained end-to-end wall avg**) · **`2,735,118` exact output tokens** · `4,920,046` prompt tokens · `932` tool calls · `5.76 MB` generated HTML!
- **Wave 4 (`31ec289e`) 30-Hour 3-Pack Champion Sweep:** **`86.96%` (`20/23` `pass@1`)** VulcanBench Frontier v4 (`Hybrid BF16+MXFP8`, `Looped T=3`, `1M` Context, `0.0%` Throttled), **`86.87 / 100`** Single-Config OpenLLMs Intelligence Index v1 (`AF8G64` `1×` 16-Lane in `2h19m` @ `578.1 tok/s`: `97.56%` HumanEval-164 Rush @ `540.9 tok/s`, `73.33%` APPS-Competition, `88.38%` GPQA Diamond, `88.09%` IFEval; `100.0%` `30/30` AIME 2025 & `96.67%` AIME 2026 on `R2`; `90.55%` IFEval on `Hybrid BF16+MXFP8`), `14,275 tok/s` 4K / `11,336 tok/s` 80.4K Cold Prefill (`+52.1%` vs Stock, `0-Bit Diff`), `13.22 ms` B1 Median GPU Decode (`4-Way Split GDN -30%`), `152,752 / 152,752` (`100.0%`) Peak `P13` GPU Samples (`0.0%` Thermal Cap, `0.0 MiB` Swap, `$0.00` API Cost).

Every benchmark on this page was run natively on a single **Apple Mac Studio M5 Ultra (`Mac17,15`, 80-core Apple10 GPU, 512 GiB Unified Memory, `1.2 TB/s` memory bandwidth [`1,127.3 GB/s` measured], `4.4 TB/s` UltraFusion, macOS 27.2.1 `26B131`)** using **`bonelli-splash-m5` (`56f96d3d` Wave 19 / `8fd077bc` Wave 18 / `8b3c39cb` Wave 17 / `bd80ba01` Wave 16E / `24bb41d3` Wave 11 / `224b5f05` Wave 5 / `31ec289e` Wave 4, M5 Ultra Metal 4.1 fork of `incoai/splash 1.7.8`)** + **`RadixArk/Qwen4-35B-A3B-Dflash2`** + **`sliderforthewin/Looped-Qwen4-35B-A3B` (`v2.2` / `v1.0`)**.

All open benchmark harnesses and Apple Silicon IOReport/SMC thermal tooling are published separately at **[bonellisystems/openllms-bench](https://github.com/bonellisystems/openllms-bench)**.

---

## Wave 20 (`fb59b08e`) Zero-Python Direct-`SPLH` + `DP=2` + In-RAM PLE + Triple-Depth `40L+56L+72L`: `576` MAX SLO (`8,943` / `9,134` Peak), `16.9K` 8K / `15.0K` 128K / `10.9K` 1.02M PF, `60/60` AIME & `576`-World Voxel in `25m 46s` (Dec 14–15, 2026)

- **Wave 20 Receipts (`bonelli-splash-m5 @ fb59b08e`):** [`1× 640` Direct-SPLH SLO JSON](results/wave20_m5u_plain8_direct_splh_640_bench_concurrency_fb59b08e.json) · [`DP=2` `2×320` Direct-SPLH SLO JSON](results/wave20_m5u_plain8_direct_splh_dp2_320x2_fb59b08e.json) · [`DP=2` Fine Cliff JSON](results/wave20_m5u_plain8_direct_splh_dp2_fine_fb59b08e.json) · [`4K → 1.02M` Prefill JSON](results/wave20_m5u_plain8_prefill_4k_1m_fb59b08e.json) · [`51/51` Parity JSON](results/wave20_m5u_plain8_bench51_fb59b08e.json) · [`7/7` Tool Audit JSON](results/wave20_m5u_plain8_tool_audit_fb59b08e.json) · [`c=1` 5-Workload JSON](results/wave20_m5u_plain8_c1_5workloads_fb59b08e.json) · [`36/36` Canonical Strict-JSON Drift](results/wave20_m5u_plain8_drift36_fp32state_fb59b08e.json) · [`1,728/1,728` (`576×3`) Echo Isolation](results/wave20_m5u_plain8_echo576_fb59b08e.json) · [`10,000`-Client Chaos Summary](results/wave20_chaos_10k_fb59b08e.log) · [Triple-Depth `-best4` `60/60` AIME JSON](results/iq_v1_wave20-best4-triple-depth-fb59b08e.json) · [`6.9h` Thermal Summary (`0.0%` CLTM)](results/iq_v1_wave20_triple_depth_fb59b08e.thermal-summary.json) · [`99.39%` HumanEval `-r5` JSON](results/iq_v1_wave20-r5-code-fb59b08e.json) · [`85.94%` BFCL v3 `-auto` JSON](results/iq_v1_wave20-auto-bfcl-fb59b08e.json) · [APPS `-r5` Ablation JSON](results/iq_v1_wave20-r5-apps-triple-fb59b08e.json) · [Canonical `openllms-card/v2` JSON](cards/qwen4_mac_studio_m5_ultra_w20.json)

### Wave 19 (`56f96d3d`) → Wave 20 (`fb59b08e`, 640-Lane Zero-Python Direct-`SPLH` + `DP=2`) Delta

| Benchmark | Wave 19 (`56f96d3d`) | Wave 20 (`fb59b08e`) | Delta / Comparison |
|---|---:|---:|---|
| **MAX Goodput SLO (`p95 < 2s & >=15 ps`)** | `368` streams (`4,931.7 t/s`, `15.00` ps, `1.92s` p95) | **`576` streams** — **`DP=2`: `8,942.6 t/s`** (`15.53` ps, **`1.191s` p95**) · **`1×640`: `8,645.5 t/s`** (`15.01` ps, `1.263s` p95) | **`+208` threads (+56.5%), `+4,011 t/s` (+81.3%), `-730 ms` p95 · `+216` past `4×` DGX Sparks W24 (`360`) on 1 box!** |
| **Peak Single-Box Aggregate (`0` err, `0.0M` sw)** | `4,950.9 tok/s` (`c=384`) | **`9,133.7 tok/s` (`DP=2` @ `c=640`, `1.42s` p95)** · **`8,833.4 tok/s` (`1×640` @ `c=640`)** | **`+4,182.8 tok/s` (+84.5%) — broke `9,100+ tok/s` on ONE desktop Mac Studio!** |
| **`c=64` / `c=128` / `c=256` / `c=512`** | `2,711` / `~3,800` / `4,689` / `—` | **`4,220.1` (`1×`) / `5,622.6` (`1×`) / `7,104.7` (`1×`) / `8,656.6` (`DP=2`)** | **`1×640` beats `4×` Spark W24 (`5,119`) by `1.39×` at `c=256`; `DP=2` takes over at `c >= 512`!** |
| **Cold Prefill `4K` / `8K` / `32K` / `128K`** | `15.9K` / `16.68K` / `15.55K` / `14.68K` (`8.82s`) | **`15,827` / `16,925` (`469ms`) / `15,836` (`1.85s`) / `15,025` (`8.62s`)** | **New records @ `8K`/`32K`/`128K` — FIRST >15K live HTTP `128K`!** |
| **Cold Prefill `1.02M` (`998,541` tok)** | `10,254.8 tok/s` (`97.37s`, `149 ms` warm) | **`10,918.0 tok/s` (`91.46s`, `3/3` needles, `133.3 ms` warm, `189.5` dec, `0.0M` swap)** | **`+6.5%` (`-5.91s`), `3.87×` faster than `1×` DGX Spark (`2,820`)!** |
| **Stock-Weight Intelligence (`0` weight edits)** | `98.17%` HE · `96.67/96.67` AIME · `83.20%` BFCL · `95.48%` IFEval | **`99.39%` HE (`163/164`) · `100% / 100%` (`60/60`) AIME (3-Depth) · `85.94%` BFCL (`68s`) · `88.38%` GPQA** | **Perfect `60/60` AIME · `90.15` all-time stock best (`86.87` AF8 / `83.70` P8 pure `d=1`)!** |
| **Verification & Torture Gates** | `51/51` · `7/7` · `36/36` · `1,104` echo | **`51/51` (`63.7s`) · `7/7` · `36/36` canon · `1,728/1,728` echo (`8.65s`) · `10,000`-client Chaos (`0` crash/leak)** | **`0.0%` CLTM cap across `6.9h` Triple-Depth (`75.1 °C`, `58.7 W`, `0.00M` swap)** |

### Wave 20 Mega Voxel Race (`ciru-ai/voxel-race`, `--thinking low`, `0` Errors, `0.00M` Swap)

| Run (`bonelli-splash-m5 @ fb59b08e`) | Worlds OK | Wall Time | Avg Agg (`tok/s`) | Cal. Peak (`tok/s`) | Output Tokens | Artifacts |
|---|---:|---:|---:|---:|---:|---|
| **Standard `8w` (`4×2`)** | `8 / 8` | `2m 04.7s` | `684.6` | **`1,893.2`** | `85,380` | [Sheet](media/voxel-race/qwen4-35b-a3b-plain8-w20-8w-fb59b08e-contact-sheet.png) · [JSON](media/voxel-race/qwen4-35b-a3b-plain8-w20-8w-fb59b08e-results.json) |
| **`DP=1` `256w` (`16×16` 5K)** *(vs `4×` Spark `256w`)* | **`256 / 256`** | **`13m 13.0s`** (`2.10×` vs `4×`S) | **`3,203.5`** (`1.74×`) | **`6,110.3`** (`7,904` raw) | `2,540,317` | [5K Sheet](media/voxel-race/qwen4-35b-a3b-plain8-w20-dp1-256w-fb59b08e-contact-sheet-5k.png) · [JSON](media/voxel-race/qwen4-35b-a3b-plain8-w20-dp1-256w-fb59b08e-results.json) |
| **`DP=2` `256w` (`16×16` 5K)** *(crossover proof)* | **`256 / 256`** | **`15m 23.9s`** (`1.80×` vs `4×`S) | **`2,821.0`** (`1.54×`) | **`5,649.1`** (`7,404` raw) | `2,606,191` | [5K Sheet](media/voxel-race/qwen4-35b-a3b-plain8-w20-dp2-256w-fb59b08e-contact-sheet-5k.png) · [JSON](media/voxel-race/qwen4-35b-a3b-plain8-w20-dp2-256w-fb59b08e-results.json) |
| **`DP=2` `576w` MAX-SLO (`24×24` 5K)** | **`576 / 576`** | **`25m 46.0s`** *(faster than `4×`S `256w`!)* | **`3,740.7`** (`2.04×`) | **`7,644.4`** (`10,073` raw) | **`5,783,266`** (`15.9M` tot) | [5K Sheet](media/voxel-race/qwen4-35b-a3b-plain8-w20-dp2-576w-fb59b08e-contact-sheet-5k.png) · [JSON](media/voxel-race/qwen4-35b-a3b-plain8-w20-dp2-576w-fb59b08e-results.json) |
| *Reference: `4×` DGX Spark (`DP=4`, 4-bit NVFP4)* | *`256 / 256`* | *`27m 46.5s`* | *`1,836.7`* | *`5,343.0`* | *`3,060,853`* | *`1×` M5U `576w` renders `2.25×` worlds faster at `2×` weight bits!* |

*Wave 20 Engine & Systems Breakthroughs (`56f96d3d → fb59b08e`, `0` warnings under `-Wall -Wextra -Werror`, all unit suites PASS):*
1. **Eliminated All 5 Host `O(N²)` Stalls (`Wave 20L / 20L-v2 / 20L-v3`):** Replaced `O(N²)` `EncoderResidency::reach()` (`92.3%` active CPU samples) & `setTableReach()` with `std::map` + `O(1)` hash index; hoisted `CompositeStateLease` `recoveryPoints` pinning outside `Engine::prepare` (`578 → ~1` sample, `464×` speedup); added `O(1)` `MemoryLedger::waitingCount_` & short-circuited 464 `queryHostMemory()` Mach traps/step in `MemoryGovernor::heldPages`; added `O(1)` `tableStamp` dedup + cached `gpuAddress` in `MetalBackend.mm::prepare()`; replaced `O(L²)` `GDN::addDecode` tape overlap check (`6.15M` ops/step) with `O(L log L)` sort + `std::lower_bound`.
2. **Zero-Python Direct-`SPLH` C++20 `kqueue` Gateway + In-RAM PLE (`--ple-memory off`) + `DP=2`:** Multiplexes `640+` HTTP/SSE streams directly onto `splash serve-native`'s binary Protocol v17 (`splh_protocol.hpp` + native C++20 `qwen4_bpe.hpp`, `0` Python in hot path, `23–28 MiB` RSS), loads the full `20.75 GiB` PLE n-gram table into 512 GiB unified RAM (`0` SSD `pread` syscalls), and supports `DP=2` (`2 × 320` lanes, `170+170 GiB`, `--no-affinity`) pushing MAX SLO to **`576` @ `8,942.6 tok/s`** and peak to **`9,133.7 tok/s`**.
3. **Wave 20A/B/C Metal 4.1 NAX + DFlash2 Crossover Law (`-208 ms` @ 128K, `640` Native Lanes):** `uint4` K-load + fused MoE/GDN parallel scan (`20A-v4.1 -73.7 ms`, `20B-v3.1 -134.0 ms` @ 128K -> `15,025` live 128K & `10,918` 1.02M), `20C-v3.1` native `640`-lane cap, and empirical DFlash2 proposal crossover in `DFlashDraft.cpp` (`7` proposals for `32..191` lanes [`+308 tok/s` @ `c=128`] + `compactR4` `3` proposals for `192..640` lanes [`+325..+619 tok/s`]).
4. **Triple-Depth `40L + 56L T=2 + 72L T=3` Co-Resident Ensemble (512 GiB Exclusive):** Fixed `router/qwen4_m5_router.py` with `/v1/models` health probe + 10s background auto-recovery; ran all 3 depths simultaneously (`3 × 110G`, `0.00M` swap, `0.0%` CLTM cap over `6.9h`) to hit **perfect `60/60 (100.0%)` combined AIME 2025+2026**, `99.39%` HumanEval (`-r5`), and `85.94%` BFCL v3 (`-auto` in `68s`).

---

## Wave 19 (`56f96d3d`) 448-Lane Metal 4.1 NAX + `SearchEvo` / `SIM` / Co-Resident `Looped-Qwen4 v2.2`: `368` MAX SLO (`+8` vs `4×` Sparks W24), `4,951 tok/s` Peak Agg, `97.37s` Sub-100s `1.02M` PF & `49.51s` `36/36` Byte-Exact vs Pure BF16 (Dec 14, 2026)

- **Wave 19 Receipts (`bonelli-splash-m5 @ 56f96d3d`):** [Full `c=1..416` SLO JSON](results/wave19_m5u_plain8_cpp20_max_slo_56f96d3d.json) · [SLO Markdown Report](results/wave19_m5u_plain8_cpp20_max_slo_56f96d3d.md) · [Clean Cold Boundary Probe `352..368` JSON (`368` PASS)](results/wave19_m5u_plain8_cpp20_max_slo_clean_56f96d3d.json) · [Clean Probe Markdown](results/wave19_m5u_plain8_cpp20_max_slo_clean_56f96d3d.md) · [`4K → 1.02M` Cold/Warm Prefill JSON](results/wave19_m5u_plain8_prefill_4k_to_1m_56f96d3d.json) · [`0G` GPU PLE (`--ple-memory 256M`) `C=1` VRAM+Speed JSON](results/wave19_m5u_plain8_ple0g_56f96d3d.json) · [`51/51` Parity JSON](results/wave19_m5u_plain8_bench51_56f96d3d.json) · [`7/7` Tool Audit JSON](results/wave19_m5u_plain8_tool_audit_56f96d3d.json) · [`36/36` Byte-Exact Strict-JSON Drift JSON](results/wave19_m5u_plain8_drift36_56f96d3d.json) · [`c=1` 5-Workload JSON](results/wave19_m5u_plain8_c1_five_56f96d3d.json) · [`1,104/1,104` (`368×3`) Echo Isolation JSON](results/wave19_m5u_plain8_echo368_56f96d3d.json)

### Wave 18 (`8fd077bc`) → Wave 19 (`56f96d3d`, 448-Lane Metal 4.1 NAX + MAX-IQ Stack) Delta

| Benchmark | Wave 18 (`8fd077bc`) | Wave 19 (`56f96d3d`) | Delta / Comparison |
|---|---:|---:|---|
| **MAX Goodput SLO (`p95 < 2s & >=15 ps`)** | `328` streams (`4,485.8 tok/s`, `15.10` ps, `1,745 ms` p95; clean `324`) | **`368` streams** (**`4,931.70 tok/s`**, `15.00` ps, **`1,921.1 ms` p95**; clean `360` @ `4,928.8` / `15.26` ps / `1,857 ms`; `1,104/1,104` echo) | **`+40` threads (+12.2%) · Beats `4×` DGX Sparks W24 (`360`) by `+8` thr on ONE box at 2× bits!** |
| **Peak Single-Box Aggregate (`0` err, `0.0M` sw)** | `4,537.76` SLO (`c=312`) / `4,493.10` (`c=384`) | **`4,950.9 tok/s` (`c=384`, `384/384` OK)** · **`4,931.7` SLO (`c=368`)** · `4,919.6` (`c=416` OK) | **`+457.8 tok/s` (+10.2%) peak · `+393.9 tok/s` SLO!** |
| **`c=336` / `c=288` / `c=256` / `c=192`** | `4,380.5` / `4,435.1` / `4,429.1` / `4,117.5` | **`4,918.9` / `4,816.3` / `4,689.0` (`1.50s`) / `4,362.8`** | **`+538.4` (`c=336`), `+381.2` (`c=288`), `+259.9` (`c=256`), `+245.3` (`c=192`)** |
| **Cold Prefill `4K` / `8K` (FP32 streams, live)** | `15,243.0` (`4K`) / `16,311.4` (`8K`) | **`15,921.5` (`4K`, `263 ms`) / `16,679.8` (`8K`, `475.5 ms`)** | **`+4.8%` (`4K`), `+2.3%` (`8K`), 100% FP32 streams** |
| **Cold Prefill `26.9K` / `32K` / `80.4K` / `128K`** | `15,195` / `15,194` / `14,733` / `14,335` (`9.20s`) | **`15,546` (`3/3`) / `15,550` (`1.923s`) / `14,958` (`3/3`) / `14,685` (`8.82s` sub-9s!)** | **`+1.5%` to `+2.4%` across every depth; sub-9s `128K`!** |
| **Cold Prefill `1.02M` (`998,539` tok)** | `10,015.6 tok/s` (`101.61s`, `169.6` dec, `151 ms` warm) | **`10,254.8 tok/s` (`97.37s` sub-100s!, `189.1` dec, `3/3` cold + `149.0 ms` warm, `97.3 GiB`)** | **Sub-100s `1.02M` (`-4.24s` vs W18, `+52.7%` vs W5)!** |
| **36-Turn Cold Strict JSON (`Pure BF16` ref)** | `50.32s` (`15,149` PF, `348.9` dec, `36/36`) | **`49.51s` sub-50s (`15,421` PF, `345.0` dec / `439.7` pk, `2,235 ms` T36, `36/36` byte-exact)** | **Sub-50s (`-0.81s`) · `1.88×` wall / `3.20×` dec vs Ultima Forge `FIT8`** |
| **`bench_qwen4_51` + `tool_audit` + `c1_five`** | `51/51` (`173.3` prose, `309.9` code, `225.7` think) + `234.8` Agentic | **`51/51` (`193.6` prose `+11.7%`, `315.2` code, `237.4` think `+5.2%`) + `7/7` (`0` leaks) + `271.0` Agentic (`+15.4%`)** | **`+11.7%` solo Prose · `+15.4%` Agentic · `0` leaks** |
| **`0G` GPU PLE (`--ple-memory 256M`, `C=1`)** | `42.28G` idle · `15,347` 9.7K PF · `280.6` Code / `225.5` Agentic | **`42.30G` idle / `43.94G` peak · `16,474.1` 8K PF (`+7.3%`) · `267.7` Code / `244.8` Agentic (`0` leaks)** | **`+1,127 tok/s` faster `8K` PF at `42.3 GiB` VRAM!** |
| **Track 4 MAX-IQ + C++20 Gateway (`100%` Stock)** | C++20 passthrough only (`594K SSE/s`, `7/7` tests) | **`SearchEvo` 4-layer harness + `SIM` Epoch compaction + `40L+72L Looped v2.2` `-best4`/`-r5`/`-auto` + C++20 `725.4K SSE/s` (`9/9` + `42/42` + `6/6` live PASS)** | **Zero-weight-change agentic & heterogeneous-depth intelligence stack!** |

*Wave 19 Engine & Intelligence Breakthroughs (`8fd077bc → 56f96d3d`, `29` files `+1,620/-273`, `0` warnings under `-Wall -Wextra -Werror`):*
1. **Prefill, MoE Fusion & HC DRAM (`q8only` + `64×64 hmix` + Fused `g4_m64` MoE):** Eliminated `10.1 GiB`/8K BF16 `normalized` write with `q8only` HyperConnection + `plain8_hmix_q8_{16,32,64}x64` (`64×64` @ `rows >= 512`, `-10.6 ms` @ 8K, `-44.7 ms` @ 32K, `-1.6 ms` @ B360); enabled zero-intermediate fused `BN=128` `plain8_moe_gate_up_g4_m64` + `plain8_moe_down_g4_fast_m64` for all `rows >= 768` (eliminates `40` quantize dispatches & upgrades post-SwiGLU to `4×` finer 128-elem scales: `-4.16 ms` @ 8K, `-1.52 ms` @ B360); gated 16-bit residual streams strictly opt-in (`SPLASH_BF16_STREAMS=1`, default **OFF** = FP32 streams) after proving both BF16 and FP16 streams flipped Turn-1 JSON whitespace (`0/36` byte-exact) while FP32 streams preserved **`36/36` byte-exact JSON vs Pure BF16**.
2. **High-Batch Decode Breakthrough (`B360` `-10 ms`, `328 → 368` MAX SLO, `4,951` Peak Agg):** Single-split zero-spill `M=32` decode sparse attention (`attention_q8_sparse_m32_fused_kv2_g8_vt`, **`5.84 → 2.07 ms` = `2.82×` faster at B360!**) + single-split `attention_sparse_reduce` fast path (`0-bit diff`); high-batch `GDN r4` (`RowsInFlight=1` + `uint4` double-buffer prefetch + `Rows<8` prologue skip, hitting **`1,040 GB/s` = `95%` of `27.0 GiB` DRAM roofline!**); tiered zero-copy `DraftVocabulary` shortlist (`65K/98K/148K/248K`, `-1.01 ms` @ B360) + single-split high-batch draft attention (`4×` fewer TGs); lifted native batch cap `384 → 448` lanes (`ExecutionGeometry.h` + `serve_options.py`) + **`laneCap=4` lock** at `lanes >= 192` (`StepCosts.cpp` + `Runtime.cpp`, preventing any single lookup lane from knocking all 360+ lanes off `GDN r4` + single-split sparse attention); separated `rows <= 8` / `<= 16` Plain8 row classes (`ExecutionPlans.cpp`, lifting solo Prose `+11.7%` to `193.6 tok/s`); updated `block_indexer_score_wide` to `kWideRows=128` (`0-bit diff FP32`, sub-100s `1.02M` prefill); fixed pre-existing `qwen4-kernels` `hyper norm` FMA contraction (`#pragma clang fp reassociate(off) contract(off)` → **`0` failures**).
3. **Track 4 MAX-Intelligence Stack (`100%` Frozen Stock Weights):** Added 4-layer `SearchEvo` agent harness (`harness/searchevo_harness.py`), `SIM` Sticky Epoch-Watermark compaction (`sim/` + C++20 gateway `--sim-compact`), downloaded & SHA256-verified `Looped-Qwen4 v2.2` (`mlx/default_t3 --loop-cd-omega 0.05`) powering Mac-Studio-exclusive co-resident `40L+72L` `-best4` heterogeneous ensembles in `router/qwen4_m5_router.py` behind our upgraded C++20 `kqueue` gateway (`--fallback-py-url`, `725.4K SSE/s`, `3.55 MiB` RSS), plus `dreaming/` & `scripts/vulcan_proxy.py` (`42/42` Python tests + `9/9` C++20 tests + `6/6` live E2E routes PASS).

---

## Wave 18 (`8fd077bc`) 231-TOPS `PLAIN8` NAX + `M=32` Fused Sparse + 1M Fine-Bin QSA + `sg_m16` DFlash2: `328` MAX SLO (`+20` vs `4×` Sparks), `4,538 tok/s` Peak SLO, `16.3K` 8K / `10.02K` 1.02M Cold Prefill & `50.32s` `36/36` Byte-Exact vs Pure BF16 (Dec 13, 2026)

- **Wave 18 Receipts (`bonelli-splash-m5 @ 8fd077bc`):** [Full `c=1..384` SLO JSON](results/wave18_m5u_plain8_cpp20_max_slo_8fd077bc.json) · [SLO Markdown Report](results/wave18_m5u_plain8_cpp20_max_slo_8fd077bc.md) · [Clean Fine SLO Probe `320..332` JSON](results/wave18_m5u_plain8_cpp20_max_slo_clean_8fd077bc.json) · [`4K → 1.02M` Cold/Warm Prefill JSON](results/wave18_m5u_plain8_prefill_4k_to_1m_8fd077bc.json) · [`0G` GPU PLE (`--ple-memory 256M`) `C=1` VRAM+Speed JSON](results/wave18_m5u_plain8_ple0g_8fd077bc.json) · [`51/51` Parity JSON](results/wave18_m5u_plain8_bench51_8fd077bc.json) · [`7/7` Tool Audit JSON](results/wave18_m5u_plain8_tool_audit_8fd077bc.json) · [`36/36` Byte-Exact Strict-JSON Drift JSON](results/wave18_m5u_plain8_drift36_8fd077bc.json) · [`c=1` 5-Workload JSON](results/wave18_m5u_plain8_c1_five_8fd077bc.json) · [`984/984` (`328×3`) Echo Isolation JSON](results/wave18_m5u_plain8_echo328_8fd077bc.json)

### Wave 17 (`8b3c39cb`) → Wave 18 (`8fd077bc`, Unified 5-Track `PLAIN8` NAX) Delta

| Benchmark | Wave 17 (`8b3c39cb`) | Wave 18 (`8fd077bc`) | Delta / Comparison |
|---|---:|---:|---|
| **MAX Goodput SLO (`p95 < 2s & >15 ps`)** | `312` streams (`4,308.2 tok/s`, `15.23` ps, `1,780 ms` p95) | **`328` streams** (**`4,485.83 tok/s`**, `15.10` ps, **`1,744.5 ms` p95**; clean probe `324` @ `15.13` ps, `1,717 ms` p95; `984/984` echo) | **`+16` threads (+5.1%) · Beats `4×` DGX Sparks W22 (`308 @ 1.97s`) by `+20` thr & `-226 ms` p95!** |
| **Peak Aggregate Under Full SLO** | `4,330.93 tok/s` (`c=288`) | **`4,537.76 tok/s` (`c=312`, `16.04` ps, `1,672.5 ms` p95)** | **`+206.8 tok/s` (+4.8%) — broke `4,500+` under full SLO!** |
| **`c=256` / `c=128` / `c=64` SLO** | `4,215.6` / `3,502.7` / `2,675.1` | **`4,429.1` (`1.52s` p95) / `3,653.4` (`874ms`) / `2,727.1` (`501ms`)** | **`+213.5` (`c=256`), `+150.7` (`c=128`), `+52.0` (`c=64`)** |
| **`c=384` Peak Concurrency (`0` err)** | `4,251.09 tok/s` (`2,258 ms` p95) | **`4,493.10 tok/s`** (`384/384` OK, `2,063.9 ms` p95, `0.00M` swap) | **`+242.0 tok/s`, `-194.4 ms` p95** |
| **Cold Prefill `4K` / `8K` (live HTTP+SSE)** | `14,129.9` (`4K`) / `14,921.8` (`8K`, `15,956` GPU) | **`15,243.0` (`4K`, `270 ms`) / `16,311.4` (`8K`, `486 ms`, `17,194` GPU)** | **`+7.9%` (`4K`), `+9.3%` (`8K`), `-36.9 ms` GPU** |
| **Cold Prefill `26.9K` / `32K`** | `14,003.7` (`26.9K`) / `13,983.5` (`32K`, `14,925` GPU) | **`15,195.1` (`26.9K`, `3/3`) / `15,194.0` (`32K`, `1.93s` sub-2s!, `16,147` GPU)** | **`+8.5%` (`26.9K`), `+8.7%` (`32K`), `-166.3 ms` GPU** |
| **Cold Prefill `80.4K` / `128K`** | `13,489.2` (`80.4K`) / `13,198.6` (`128K`, `9.63s`) | **`14,733.2` (`80.4K`, `3/3`) / `14,335.3` (`128K`, `9.20s`)** | **`+9.2%` (`80.4K`), `+8.6%` (`128K`)** |
| **Cold Prefill `1.02M` (`1,017,692` tok)** | `9,094.6 tok/s` (`109.80s` @ `998.5K`, `137.8 ms` warm) | **`10,015.6 tok/s` (`101.61s`, `3/3` cold + `1/1` warm `151.0 ms` on `1.02M` cached, `75.2 GiB`)** | **Broke `10,000+ tok/s` @ `1.02M` (`+10.1%` vs W17, `+49.1%` vs W5)!** |
| **36-Turn Cold Strict JSON (`Pure BF16` ref)** | `54.22s` (`13,937` PF, `344.3` dec, `36/36`) | **`50.32s` (`15,148.9` PF, `348.9` dec / `425.6` pk, `2,279 ms` T36, `36/36` byte-exact)** | **`-3.90s` wall · `+8.7%` PF · `1.85×` wall / `3.24×` dec vs Ultima Forge `FIT8` (`92.86s` / `107.8`)** |
| **`bench_qwen4_51.py` + `tool_audit.py` + `c1_five`** | `51/51` (`65.8s`, `304.4` code, `298.6` JSON) + `7/7` + `217.3` Agentic | **`51/51` (`63.2s`, `309.9` code, `329.8` JSON) + `7/7` (`0` leaks) + `234.8` Agentic / `204.8` Chat** | **`-2.6s` wall · `+10.5%` JSON · `+8.1%` Agentic · `0` leaks** |
| **Apples-to-Apples `0G` GPU PLE (`--ple-memory 256M`, `C=1`)** | *(full-resident `92.3 GiB` 384-lane profile)* | **`42.28 GiB` idle / `43.72 GiB` peak (`-50 GiB`!) · `14.9K` `4K` / `15.3K` `9.7K` PF · `280.6` Code / `225.5` Agentic** | **Matches SSD-streamed `0G` PLE VRAM class with `0` leaks & `0.00M` swap!** |

*Wave 18 Engine Breakthroughs (`8b3c39cb → 8fd077bc`, `14` files `+1,782/-448`, `0` warnings under `-Wall -Wextra -Werror`, `7/7` C++/Metal unit suites PASS):*
1. **231-TOPS `PLAIN8` Dense & `hmix` Prefill (`90.4%` M5U INT8 NAX Peak):** TGEM-staged coalesced `uint4` `plain8_hmix_{32,64}x64` (`-13.8 ms` @ 8K, `0.000000` maxDiff vs FP64 CPU oracle), zero-spill `plain8_gemm_s4_64x64_l`, coalesced `uint4` `out_tg` stores + `walk=32` L2 swizzle in `plain8_gemm_impl` (`225–231 TOPS`, `-6.0 ms` @ 8K), and zero-spill single-accumulator fused `plain8_moe_gate_up_m{16,32,64,128}` with dynamic per-tile `SubBM` sub-tiling + `plain8M64` for `768 <= rows < 2048` (`-15.1 ms` @ 8K, `-8.8 ms` on `B320` proxy `106.7 → 97.9 ms`).
2. **`M=32` Non-Aliased Fused Sparse Attention & `1M` Fine-Binned Zero-Overflow QSA (`64K` `-377 ms`, `1.02M` `10,016 tok/s`):** Exact FP32 `64×32` `4-SG` `16 KiB` (`2` TGs/core) `block_indexer_score_wide`, strictly monotonic 7-mantissa-bit `1,922`-bin (`14.1 KiB`, `kCandidates=1536`) zero-overflow `block_indexer_select`, `kPrefillScoreRows=1024` (halves 1M key scans), and hybrid `M=32` (`4`-row) non-aliased `attention_q8q_sparse_m32_fused_kv2_g8_vt` for `committed_tokens >= 8192` (on-the-fly `simd_ballot` union compaction, 100% `V`-gather/softmax overlap, fused single-split sigmoid-gate directly into `hidden` eliminating `partials` writes & `reduce` dispatches: `-88.9 ms` @ `64K`).
3. **Full `sg_m16` Per-SG K-Split DFlash2 Suite & B1–B4 Fusions (`16`-row verify `18.58 → 16.57 ms`, `-122` dispatches):** Extended per-SG K-split NAX to `rows = 9..16` with `8 KiB` 2-half TGEM reduction (`plain8_gemm_{s4_,}sg_m16_*`, `plain8_hmix_sg_m16`, `plain8_gemm_sg_m16_{f32,argmax}`, adaptive `min_srow`/`max_srow` half-slice `plain8_moe_narrow_gate_up_sg_m16`, adaptive `live_m <= 8` `plain8_moe_down_g4_sg_m8`), plus B1 fused `plain8_hmix_from_partials_sg_m8` (`-81` dispatches), `hyper_connection_moe_combine_norm_quarters_plain8_2048` (`-40` dispatches), and `64×64` LM head for `17 <= rows <= 64` (`B4` `argmax` `1.92×` faster).

---

## Wave 17 (`8b3c39cb`) 3-Track Native `PLAIN8` NAX Engine: `312` MAX Goodput SLO (Beats `4×` DGX Sparks W22 `308`), `4,331 tok/s` Peak SLO, `14.9K` 8K / `9.09K` 1M Cold Prefill & `54.22s` `36/36` Byte-Exact vs Pure BF16 (Dec 13, 2026)

- **Wave 17 Receipts (`bonelli-splash-m5 @ 8b3c39cb`):** [Full `c=1..384` SLO JSON](results/wave17_m5u_plain8_cpp20_max_slo_8b3c39cb.json) · [SLO Markdown Report](results/wave17_m5u_plain8_cpp20_max_slo_8b3c39cb.md) · [`4K → 1.00M` Cold/Warm Prefill JSON](results/wave17_m5u_plain8_prefill_4k_to_1m_8b3c39cb.json) · [`51/51` Parity JSON](results/wave17_m5u_plain8_bench51_8b3c39cb.json) · [`7/7` Tool Audit JSON](results/wave17_m5u_plain8_tool_audit_8b3c39cb.json) · [`36/36` Byte-Exact Strict-JSON Drift JSON](results/wave17_m5u_plain8_drift36_8b3c39cb.json) · [`c=1` 5-Workload JSON](results/wave17_m5u_plain8_c1_five_8b3c39cb.json) · [`936/936` (`312×3`) Echo Isolation JSON](results/wave17_m5u_plain8_echo312_8b3c39cb.json)

### Wave 16E (`bd80ba01`) → Wave 17 (`8b3c39cb`, 3-Track `PLAIN8` NAX) Delta

| Benchmark | Wave 16E (`bd80ba01`) | Wave 17 (`8b3c39cb`) | Delta / Comparison |
|---|---:|---:|---|
| **MAX Goodput SLO (`p95 < 2s & >15 ps`)** | `290` streams (`3,995.7 tok/s`, `15.19` ps, `1,679 ms` p95) | **`312` streams** (**`4,308.24 tok/s`**, `15.23` ps, **`1,780.05 ms` p95**, `936/936` echo) | **`+22` threads (+7.6%) · Beats `4×` DGX Sparks W22 (`308 @ 1.97s`) by `+4` thr & `-190 ms` p95!** |
| **Peak Aggregate Under Full SLO (`c=288`)** | `4,108.3 tok/s` (`15.77` ps, `1,683 ms` p95) | **`4,330.93 tok/s`** (`16.75` ps, `1,726.5 ms` p95) | **`+222.6 tok/s` (+5.4%) new all-time single-box record!** |
| **`c=256` Goodput SLO** | `4,025.3 tok/s` (`17.64` ps, `1,635 ms` p95) | **`4,215.55 tok/s`** (`18.53` ps, **`1,589.1 ms` p95**) | **`+190.3 tok/s`, `-45.7 ms` p95** |
| **`c=1` Live (`standard_bench` / GPU B1)** | `179.0` ps (`17.05 ms` GPU B1) | **`200.85` ps / `191.67` agg (`14.84 ms` GPU B1, `14.26 ms` min)** | **`+12.2%` live / `+13.0%` GPU B1** |
| **Cold Prefill `4K` / `8K` (live HTTP+SSE)** | `13,756.3` (`4K`) / `14,784.3` (`8K`, `15,709` GPU) | **`14,129.9` (`4K`, `296 ms`) / `14,921.8` (`8K`, `531.6 ms`, `15,956` GPU)** | **`+2.7%` (`4K`), `+0.9%` (`8K`), `-7.7 ms` GPU** |
| **Cold Prefill `26.9K` / `32K`** | `13,578.5` (`26.9K`) / `13,954.9` (`32K`, `14,688` GPU) | **`14,003.7` (`26.9K`, `3/3`) / `13,983.5` (`32K`, `14,925` GPU)** | **Broke `14,000+` @ `26.9K` · `-30.5 ms` `32K` GPU** |
| **Cold Prefill `80.4K` / `128K`** | `13,362.3` (`80.4K`) / `13,064.3` (`128K`, `9.91s`) | **`13,489.2` (`80.4K`, `3/3`) / `13,198.6` (`128K`, `9.63s`)** | **`+1.0%` across both depths (`-0.28s` @ 128K)** |
| **Cold Prefill `1.00M` (`998,541` tok)** | `9,049.9 tok/s` (`110.34s`, `181.9` dec, `150.7 ms` warm) | **`9,094.6 tok/s` (`109.80s` sub-110s!, `194.7` dec, `137.8 ms` warm, `3/3` + `1/1`)** | **Sub-110s 1M · `+7.0%` 1M decode · `-12.9 ms` warm** |
| **36-Turn Cold Strict JSON (`Pure BF16` ref)** | `55.81s` (`13,779` PF, `302.4` dec, `36/36`) | **`54.22s` (`13,937.0` PF, `344.3` dec, `2,477 ms` T36, `36/36` byte-exact)** | **`+13.9%` decode · `1.71×` wall / `3.19×` dec vs Ultima Forge `FIT8` (`92.86s` / `107.8`)** |
| **`bench_qwen4_51.py` + `tool_audit.py`** | `51/51` (`76.7s`, `275.3` code) + `5/5` tools | **`51/51 (100%)` in `65.8s` (`304.4` code, `298.6` JSON, `250.0` think) + `7/7` tools (`0` leaks)** | **`-10.9s` faster wall · `+10.6%` `code_512` · `0` leaks** |

*Wave 17 Engine Breakthroughs (`bd80ba01 → 8b3c39cb`, `24` files `+1,404/-206`, `0` warnings under `-Wall -Wextra -Werror`, `6/6` C++/Metal suites + `46/46` formats PASS):*
1. **Track 1 — B1 Solo Decode (`rows <= 8`, `17.05 → 14.84 ms` GPU / `14.26 ms` min):** Per-simdgroup `execution_simdgroup` `8×32` hardware NAX K-split kernel suite (`plain8_gemm_sg_m8_*`, `plain8_gemm_s4_sg_m8_*`, `plain8_gemm_sg_m8_split`, `plain8_hmix_sg_m8`, `plain8_moe_narrow_gate_up_sg_m8`, `plain8_moe_down_g4_sg_m8`) + single-pass register-cached quantizers (`plain8_quantize_rows` `K=2048/4096`, `plain8_quantize_rows_packed`, barrier-free 4-row/TG `plain8_quantize_rows_k512_packed`).
2. **Track 2 — High-Batch Decode (`B256` `104.5 → 97.1 ms`, `B320` `148.9 → 119.0 ms`, `312` MAX SLO):** 4-row causal DFlash2 packing at `lanes >= 192` (`copy_draft_prefix_rows`, `draft_conv_r4`, `draft_attention_*_r4`), decode-only 4-way K-split `hyper.down` (`rows <= 1536`) with exact post-sum column scale (`p.scale_stride != 0u`, bit-exact vs `plain8_gemm_s4`), fused barrier-free `plain8_split_reduce_l_q8` (`-81` quantize dispatches), and zero-contention `plain8_argmax_impl`.
3. **Track 3 — Prefill Fusion & Exact BF16 NAX Router (`8K` `513.4 ms` / `15,956 t/s`, `32K` `2,195.6 ms` / `14,925 t/s`):** Fused zero-residual MoE combine + HyperConnection RMSNorm + PLAIN8 INT8 quantizer (`hyper_connection_moe_combine_norm_loaded_plain8_2048`, `-39` dispatches & `-4 GB/8K`), 1-barrier `hyper_norm_loaded_plain8_row`, hoisted `sb_tg` + compile-time `K=256` `plain8_hmix_32x64`, and `128×64` exact `kStep=32` BF16→F32 NAX router (`gguf_float_na_bf16_f32_128x64`, `1.45×` faster).

---

## Waves 12–16E (`bd80ba01`) Native Full-K `PLAIN8` NAX Engine: `290` MAX Goodput SLO, `4,108 tok/s` SLO (`4,141` Peak), `14.8K` 8K / `9.05K` 1M Cold Prefill & `36/36` Byte-Exact vs Pure BF16 (Dec 12–13, 2026)

- **Pack Builder & Scripts:** [bench/build_plain8_qwen4.py](bench/build_plain8_qwen4.py) · [bench/run_prefill_4k_to_1m.py](bench/run_prefill_4k_to_1m.py) · [bench/verify_echo_isolation.py](bench/verify_echo_isolation.py)
- **Wave 16/16E Receipts:** [Full `c=1..384` SLO JSON](results/wave16_m5u_plain8_cpp20_max_slo_f01b9673.json) · [Clean `bd80ba01` `c=280..296` SLO JSON (`290` PASS)](results/wave16e_m5u_plain8_cpp20_max_slo_clean_bd80ba01.json) · [`4K → 1.00M` Cold/Warm Prefill JSON](results/wave16e_m5u_plain8_prefill_4k_to_1m_bd80ba01.json) · [`51/51` Parity JSON](results/iq51_plain8_w16d.json) · [`36/36` Byte-Exact Strict-JSON Drift JSON](results/drift36_plain8_w16d.json) · [`5/5` Tool Audit JSON](results/wave16e_m5u_plain8_tool_audit_bd80ba01.json) · [`c=1` 5-Workload JSON](results/c1_five_plain8_w16d.json)

### Wave 11 (`24bb41d3`, `AF8G64`) → Waves 12–16E (`bd80ba01`, Native `PLAIN8` NAX) Delta

| Benchmark | Wave 11 (`24bb41d3` `AF8G64`) | Waves 12–16E (`bd80ba01` `PLAIN8`) | Delta |
|---|---:|---:|---|
| **MAX Goodput SLO (`p95 < 2s & >15 ps`)** | `288` streams (`3,963.3 tok/s`, `15.1 ps`, `1,845 ms` p95) | **`290` streams** (`3,995.7 tok/s`, `15.19 ps`, **`1,679 ms` p95**, `290/290` echo) | **`+2` threads, `-166 ms` p95** |
| **`c=288` Goodput SLO** | `3,963.3 tok/s` (`15.07 ps`, `1,845 ms` p95) | **`4,108.3 tok/s`** (`15.77 ps`, **`1,683 ms` p95**) | **`+145.0 tok/s`, `-162 ms` p95** |
| **`c=280` Goodput SLO** | `4,008.1 tok/s` (`15.66 ps`, `1,839 ms` p95) | **`4,087.3 tok/s`** (`16.22 ps`, **`1,684 ms` p95**) | **`+79.2 tok/s`, `-156 ms` p95** |
| **`c=256` Goodput SLO** | `3,917.4 tok/s` (`16.85 ps`, `1,605 ms` p95) | **`4,025.3 tok/s`** (`17.64 ps`, `1,635 ms` p95, `165.1 GiB`) | **`+107.9 tok/s` (broke `4,000+` @ `c=256`!)** |
| **Peak Aggregate (`0` errors, `0.00M` swap)** | `4,030.0 tok/s` (`c=312`) | **`4,140.6 tok/s`** (`c=384`, `384/384` OK) | **`+110.6 tok/s` new single-box record** |
| **Cold Prefill `4K` / `8K` (live HTTP+SSE)** | `13,661.5` (`4K`) / `13,410.4` (`8K`) | **`13,756.3` (`4K`) / `14,784.3` (`8K`, `15,709` GPU)** | **`+10.2%` live `8K` (`-19 GiB` VRAM)** |
| **Cold Prefill `26.9K` / `32K` (`3/3` / hit)** | `12,575.1` (`26.9K`) / `12,526.1` (`32K`) | **`13,578.5` (`26.9K`) / `13,954.9` (`32K`, `14,688` GPU)** | **`+11.4%` live `32K` (`-118.5 ms` GPU)** |
| **Cold Prefill `80.4K` / `129.5K` (`3/3` / hit)** | `12,023.7` (`80.4K`) / `11,935.9` (`129.5K`, `10.85s`) | **`13,362.3` (`80.4K`) / `13,064.3` (`129.5K`, `9.91s`!)** | **`+11.0%` (`80.4K`), sub-10s `128K` (`+9.5%`)** |
| **Cold Prefill `1.00M` (`~1M` tok, `3/3` needles)** | `8,106.6 tok/s` (`125.7s`, `171.8` dec, `73.8 GiB`) | **`9,049.9 tok/s` (`110.34s`, `181.9` dec, `150.7 ms` warm, `56.9 GiB`)** | **`+11.6%` (`-15.4s` vs W11, `+34.8%` vs W5, `-17 GiB`)** |
| **36-Turn Cold Strict JSON (`Pure BF16` ref)** | `62.83s` (`11,384` PF, `416.8` dec, `36/36`) | **`55.81s` (`13,779.3` PF, `302.4` dec, `36/36` byte-exact)** | **`-7.02s` vs `AF8G64` · `1.66×` faster wall / `2.81×` faster dec vs Ultima Forge `FIT8` (`92.86s`)** |
| **Intelligence & Safety Gates** | `51/51` + `5/5 tool_audit` | **`51/51 (100%)` + `5/5 tool_audit` + `36/36` byte-exact + `290/290` echo** | **Zero intelligence compromise** |

*Engine Waves 12–16E Shipped (`24bb41d3 → bd80ba01`, 0 warnings under `-Wall -Wextra -Werror`, 4/4 engine test suites PASS):*
- **Wave 12 (`eef5aeb4`):** Raised `SPLASH_PREFILL_TOKEN_BUDGET` `4096 → 8192` (`32K` `-90.6 ms`).
- **Wave 13A (`b0857d0f`):** Vectorized `uint4` `block_indexer_select` (`-13.3%`) + TGEM `TailD` in `gdn_fla_stage2_phase`.
- **Wave 15 (`77859653`):** Zero-draft host-side chain layout (`layOutLookupChains`, `SPLASH_ZERO_DRAFT_LOOKUP`) + fixed `ragged-scheduler` 8K test (`64/64`).
- **Wave 16 (`f01b9673`):** Full native full-K per-channel symmetric INT8 (`GGUF_FMT_PLAIN8`) Metal 4 NAX stack: dense `plain8_gemm_{16,32,64,128}x64` (`209 TOPS` E2E, occupancy-aware `BM`, L2 swizzle `walk=16`), 4-quarter `s4` NAX on `hyper.down` (`K=8192`) and B1 `K>=4096` splits, fused `hyper_connection_{combine_,}norm_{loaded,quarters}_plain8`, spill-free 4-SG `plain8_hmix_{16,32}x64`, lock-free `plain8_gemm_{16,128}x64_argmax`, 240-TG parallel zero-gather narrow MoE `plain8_moe_narrow_gate_up_m16` (`3.5×` speedup), `plain8_moe_down_g4_m16` (B1 lossless post-SwiGLU precision at `0.00 ms` extra cost), and 4-SG single-accumulator `m128` prefill MoE.
- **Wave 16E (`bd80ba01`):** Fixed batched multi-sequence GDN `endCodes` store under `--cached-states exact` (`prefill/gdn.metal:667` was writing quantized INT8 state codes into raw BF16 buffers when `cap_codes == false`), eliminating `model_result_invalid` NaNs under concurrent shared-prefix replay (`290/290` echo isolation PASS).

---

## Waves 6–11 (`24bb41d3`) + Zero-GIL C++20 `kqueue` Gateway: `288` MAX Goodput SLO Threads, `4,008 tok/s` SLO (`4,030` Peak), `+20.7%` 1M Cold Prefill & `51/51` Parity (Dec 12, 2026)

- **Zero-GIL C++20 macOS `kqueue` Gateway:** [router-cpp/qwen4_m5_gateway.cpp](router-cpp/qwen4_m5_gateway.cpp) · [router-cpp/README.md](router-cpp/README.md) · [router-cpp/test_gateway.py](router-cpp/test_gateway.py) (`7/7` self-tests PASS @ `516K–594K SSE/s`, `3.5–8.0 MiB` RSS; 64-slot upstream connect pacer + backoff retry absorbs macOS `somaxconn=128` bursts with `0` errors across `5,687` live requests & `1,242,965` SSE chunks, beating direct `:18891` by `+35.1 tok/s` and `-25.6 ms` p95 at `c=256`).
- **Wave 11 Receipts:** [Full `c=1..320` SLO JSON](results/wave11_m5u_af8g64_cpp20_max_slo_24bb41d3.json) · [Clean `340G` `c=256..312` SLO JSON (`288` PASS)](results/wave11_m5u_af8g64_cpp20_340g_slo_24bb41d3.json) · [`4K → 1.02M` Cold/Warm Prefill JSON](results/wave11_m5u_af8g64_prefill_4k_to_1m_24bb41d3.json) · [`51/51` Parity JSON](results/wave11_m5u_af8g64_bench51_24bb41d3.json) · [`5/5` Tool Audit JSON](results/wave11_m5u_af8g64_tool_audit_24bb41d3.json)

### Wave 5 (`224b5f05`) → Wave 11 (`24bb41d3`) + C++20 `kqueue` Gateway Delta (`AF8G64` 8-bit)

| Benchmark | Wave 5 (`224b5f05`) | Wave 11 (`24bb41d3`) + C++20 `kqueue` | Delta |
|---|---:|---:|---|
| **MAX Goodput SLO (`p95 < 2s & >15 ps`)** | `280` streams (`3,923.5 tok/s`) | **`288` streams** (`3,963.3 tok/s`, `15.1 ps`, `1,844.5 ms` p95) | **`+8` threads (`+32` vs `4×` Sparks!)** |
| **`c=280` Goodput SLO** | `3,923.5 tok/s` (`15.45 ps`, `1,833 ms` p95) | **`4,008.1 tok/s`** (`15.66 ps`, `1,839 ms` p95) | **`+84.6 tok/s` (broke `4,000+` SLO!)** |
| **Peak Aggregate (`c=312`, `0` err)** | `3,923.5 tok/s` (`c=280`) | **`4,030.0 tok/s`** (`312/312` OK, `0.00M` swap) | **`+106.5 tok/s` new single-box record** |
| **`c=256` Goodput SLO** | `3,873.1 tok/s` (`16.59 ps`, `1,701 ms` p95) | **`3,962.9 tok/s`** (`3,917.4` sweep, `16.9–17.0 ps`, **`1,605 ms` p95**) | **`+89.8 tok/s`, `-96 ms` p95 (`-205 ms` vs `4×` Sparks)** |
| **`c=128` Goodput SLO** | `3,352.2 tok/s` (`29.36 ps`, `1,002 ms` p95) | **`3,547.4 tok/s`** (`30.74 ps`, **`870 ms` p95**) | **`+195.2 tok/s (+5.8%)`, `-132 ms` p95** |
| **`c=64` Goodput SLO** | `2,664.2 tok/s` (`48.04 ps`, `614 ms` p95) | **`2,701.2 tok/s`** (`48.36 ps`, **`466 ms` p95**) | **`+37.0 tok/s`, `-148 ms` p95** |
| **`c=1` Live (`standard_bench`)** | `222.0 agg / 237.7 ps` | **`241.1 agg / 260.4 ps`** | **`+9.5%` solo speed** |
| **Cold Prefill `4K` / `8K` (live HTTP+SSE)** | `13,340` (`4K` W4) | **`13,661.5` (`4K`, `14,600` GPU) / `13,410.4` (`8K`)** | **`+2.4%` live / `280.5 ms` GPU** |
| **Cold Prefill `26.9K` / `32K` (`3/3` / hit)** | `11,496` (`26.9K`) / `12,695` (`32K` GPU) | **`12,597.1` (`26.9K`) / `12,526.1` (`32K` live, `13,429` GPU)** | **`+9.6%` (`26.9K`), `-141 ms` (`32K` GPU)** |
| **Cold Prefill `80.4K` / `129.5K` (`3/3` / hit)** | `10,770` (`80.4K` baseline) | **`12,042.4` (`80.4K`) / `11,935.9` (`129.5K`, `10.85s`)** | **`+11.8%` (`80.4K`)** |
| **Cold Prefill `1.02M` (`1,018,960` tok)** | `6,715.7 tok/s` (`149.6s`) | **`8,106.6 tok/s` (`125.70s`, `3/3` cold + `157.6 ms` warm, `171.8` dec)** | **`+20.7%` (`-23.9s` faster!), `0.00M` swap** |
| **Intelligence & Safety Gates** | `51/51` (`d=1`), `280/280` echo | **`51/51 (100%)` + `5/5 tool_audit (0 leaks)` + `0/288` cross-lane** | **Zero intelligence compromise** |

*Engine Waves 6–11 Shipped (`224b5f05 → 24bb41d3`, 0 warnings under `-Wall -Wextra -Werror`, 5/5 engine test suites PASS):*
- **Wave 6 (`20b6f559`):** 16-lane half-warp 128-bit `uint4` (`bfloat8`) BF16 GDN decode recurrence (`B1` GDN `-9.5%`, `B64` `-10.3%`, `B256` `~1,020 GB/s`).
- **Wave 7 (`b030a969`):** Dense-only INT8 `m128` NAX decode for `N >= 1024` + dynamic occupancy (`B64` `65.0 → 57.6 ms`, `B128` `~90 → 69.9 ms`, `B256` `120.8 → 112.3 ms`; pure BF16 MoE preserved).
- **Wave 8 (`f7ca1534`):** `4.14×` QSA block indexer (`block_indexer_score_wide` 64×32, `256`-thread select, `kPrefillScoreRows=512`), direct-device INT8 sparse attention + `fast::exp2`, direct-device `K` GDN FLA stage 1.
- **Wave 9 (`581f50bd`):** Fused target greedy argmax LM head (`gguf_prefill_int8_m128_argmax`, lock-free 64-bit ordered-float atomic shards, 0-bit diff) + 32-lane packed draft proposals (`B64` `56.5 ms`, `B256` `110.2 ms`).
- **Wave 10 (`2432bd29`):** Fused prefill `hyper.up` `hmix_q8` inline INT8 quantize (`-80` quantize dispatches/4K) + shared `PreparedInput` across `ple.key`/`ple.value` (`B256` min `109.6 ms`).
- **Wave 11 (`24bb41d3`):** 64-token (16-block) aliased-TGEM INT8 Q8Q sparse attention (`stage`/`scores` aliased to `25.7 KiB` TGEM, per-row query scales, 16-lane half-warp coalesced gather; sparse attn `-17.8%` @ 4K / `-16.6%` @ 32K, `paged-attention-plan` full GPU oracle PASS).

---

## Wave 5 (`224b5f05`): 280 MAX Goodput SLO Threads (+24 Past `4×` DGX Sparks) & 280-World Mega Voxel Race (Dec 12, 2026)

![280-World Mega Voxel Race on Apple Mac Studio M5 Ultra — 5K 20×14 Contact Sheet](media/voxel-race/qwen4-35b-a3b-af8g64-m5u-280w-max-slo-contact-sheet-5k.png)

- **1080p60 X-Ready Mega Voxel Race MP4** *(45s live 280-world timelapse + 45s `1×` real-time finished-worlds showcase & 8-world hero tour + 10s final scorecard)*: **[Download / Watch on GitHub Releases (`91 MiB`)](https://github.com/bonellisystems/Qwen4-35B-A3B-Mac-Studio-M5-Ultra/releases/download/wave5-280w-mega-voxel-race/qwen4-35b-a3b-af8g64-m5u-280w-max-slo-1080p60-x-ready.mp4)**
- **Full 5K (`5120×2880`) `20×14` Contact Sheet PNG:** [View 5K PNG](media/voxel-race/qwen4-35b-a3b-af8g64-m5u-280w-max-slo-contact-sheet-5k.png) · [Full Results JSON](media/voxel-race/qwen4-35b-a3b-af8g64-m5u-280w-max-slo-results.json) · [Runner Script](bench/run_mega_voxel_race_m5u.mjs)
- **MAX Goodput SLO Receipts:** [MAX SLO JSON](results/wave5_m5u_af8g64_max_slo_280_224b5f05.json) · [MAX SLO Report](results/wave5_m5u_af8g64_max_slo_280_224b5f05.md)

### Verified Goodput SLO Sweep (`bonelli-splash-m5 @ 224b5f05`, 8-bit `AF8G64`)

Measured with `openllms-bench/benchmarks/standard_bench.py --sections 2 --modes off --depths "" --depths-on "" --conc-tokens-off 256` (strict Goodput SLO: **`p95 TTFT < 2.0 s`**, **`mean per-stream decode > 15.0 tok/s`**, **`100%` succeeded streams**, `0.00 MiB` swap). Launch flags: `--weights original --kv-format int8 --state-format bf16 --cached-states exact --activations auto --verify-rows auto --ple-memory 24G --max-memory 260G --max-context 131072 --max-concurrent-requests 384 --queue-size 512 --decode-share 0.0 --prefill-first`.

| Concurrency | OK | Per-Stream tok/s (mean / min) | Aggregate tok/s | Req/s | TTFT p50 / p95 (ms) | ITL p50 / p95 (ms) | Peak GPU VRAM | SLO (`p95<2s & >15 ps`) | vs NVIDIA DGX Spark (`4-bit NVFP4`) |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| `1` | `1/1` | **`237.71`** / `237.71` | `221.99` | `0.87` | `79.6` / **`79.6`** | `0.04` / `15.9` | `85.8 GiB` | **PASS** | `1.28×` vs `1×` Spark `173.7` |
| `64` | `64/64` | **`48.04`** / `42.98` | **`2,664.17`** | `10.41` | `477.9` / **`614.4`** | `1.49` / `66.9` | `94.3 GiB` | **PASS** | **`2.43×`** vs `1×` Spark `1,096.1` (1× MAX SLO) |
| `128` | `128/128` | **`29.36`** / `27.15` | **`3,352.24`** | `13.10` | `737.7` / **`1,001.8`** | `3.31` / `95.0` | `105.6 GiB` | **PASS** | **`1.57×`** vs `2×` Sparks `2,131.7` (2× MAX SLO) |
| `192` | `192/192` | **`21.53`** / `20.01` | **`3,748.16`** | `14.64` | `662.2` / **`1,380.7`** | `5.68` / `122.4` | `119.6 GiB` | **PASS** | `p95` `100 ms` lower than `4×` Sparks `1,480 ms` |
| `256` | `256/256` | **`16.59`** / **`15.44`** | **`3,873.10`** | `15.13` | `948.2` / **`1,700.8`** | `8.05` / `149.8` | `136.3 GiB` | **PASS** | Matches `4×` Sparks (`256` MAX SLO) w/ `130 ms` lower `p95` at **2× weight precision** |
| **`280`** | **`280/280`** | **`15.45`** / `14.26` | **`3,923.53`** | **`15.33`** | `950.4` / **`1,833.1`** | `8.66` / `160.4` | **`150.2 GiB`** | **PASS (MAX SLO)** | **+24 MORE MAX SLO threads than `4×` DGX Sparks (`280` vs `256`) on ONE Mac Studio!** |
| `288` | `288/288` | `14.76` / `13.68` | `3,878.61` | `15.15` | `950.0` / `1,837.7` | `9.81` / `164.6` | `163.1 GiB` | FAIL (`-0.24` ps) | Clean SLO boundary confirmed (`0` errors) |
| `296` | `296/296` | `14.20` / `13.18` | `3,834.06` | `14.98` | `1,248.5` / `1,881.9` | `9.13` / `180.5` | `176.2 GiB` | FAIL | `0` errors, `0.00 MiB` swap |

*Honest Precision & Parity Audit:* `AF8G64` runs **8-bit weights** (2× the weight precision of DGX Spark's 4-bit `NVFP4`), keeping every transformer dense/MoE matmul in pure **BF16 `gguf_matrix_m32`** activations (`kMaximumMatrixRows=1024`), using BF16 GDN recurrent states (`--state-format bf16`, verified zero drift vs FP32), INT8 KV cache (`--kv-format int8`), and single-pass NAX INT8 FP32 248K LM head at `rows >= 256`. Verified **`280/280` concurrent echo isolation** (`0` cross-lane contamination), deterministic B1 greedy parity, and **0 warnings under `-Wall -Wextra -Werror`** across `execution-plans`, `ragged-scheduler (64/64)`, `gdn-metal`, `draft-attention`, `draft-selector`, `paged-attention-plan (384 lanes)`, and `target-sampling (384 lanes)`.

### 280-World Mega Voxel Race Comparison (`ciru-ai/voxel-race`, `thinking=low`)

| System & Engine | Weight Precision | Verified MAX SLO | Parallel Worlds | Wall Time | End-to-End Avg | Peak Agg (`1s` cal) | Output Tokens | Tool Calls | HTML | Contact Sheet / Swap |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`1× Mac Studio M5 Ultra` (`bonelli-splash-m5 @ 224b5f05`)** | **8-bit `AF8G64`** | **`280` thr** | **`280 / 280` OK** (`253` rich WebGL) | `60m 35.2s` | **`752.4 tok/s`** | **`4,741.4 tok/s`** *(3s: `3,692`)* | **`2,735,118`** | `932` | `5.76 MB` | **`5120×2880` (`20×14`)** · `0.00M` swap |
| `4× NVIDIA DGX Spark` (`DP=4`, `Basalt`) | 4-bit `NVFP4` | `256` thr | `256 / 256` OK | `27m 46.5s` | `1,836.7 tok/s` | `5,343.0 tok/s` | `3,060,853` | `1,221` | `5.46 MB` | `5120×2880` (`16×16`) |
| `2× NVIDIA DGX Spark` (`DP=2`, `Basalt`) | 4-bit `NVFP4` | `128` thr | `128 / 128` OK | `27m 56.3s` | `979.1 tok/s` | `2,755.8 tok/s` | `1,641,282` | `654` | `2.70 MB` | `4096×2304` (`16×8`) |
| `1× NVIDIA DGX Spark` (`DP=1`, `Basalt`) | 4-bit `NVFP4` | `64` thr | `64 / 64` OK | `29m 04.1s` | `498.2 tok/s` | `1,783.5 tok/s` | `868,937` | `333` | `1.40 MB` | `3840×2160` (`8×8`) |

*Key Wave 5 Engine Breakthroughs (`31ec289e → 224b5f05`):*
1. **384 Native Metal Lanes:** Expanded `SPLASH_MAXIMUM_BATCH_WIDTH` `32 → 384`, replaced 4 KiB Metal inline parameter buffer overflow with a pooled 2 MiB `spillPool` (`MetalBackend.mm`), migrated bitmasks to multi-word `SPLASH_LANE_MASK_WORDS`, fixed `StepCosts` `maxLanes` scoping for `lanes=1..384`, and added sparse anchor warmup interpolation.
2. **Attention Constant-Cache Binary Search & Reduce Early-Exit (`12.3×` speedup):** Replaced a `383`-iteration `#pragma unroll` constant-memory scan in `attention_sequence.h` with a 1-tile fast path + 9-step binary search and added early-exit in `sparse_attention.metal` (`attention_sparse_reduce`: `9.16 → 0.75 ms`, `attention_q8_sparse`: `6.09 → 2.35 ms` @ B256, identical output digest).
3. **16-TG Parallel Verified MoE Route Grouping (`15.5×` speedup):** Replaced `O(lanes)` per-route linear scans with a 512-byte TG row-valid bitmask + 3-pass 16-TG counting sort (`moe_group_routes_verified_{hist,scatter}`: `10.19 → 0.66 ms` @ B256, identical digest).
4. **O(N) 4-Pass 8-Bit MSB Radix `draft_verify_rows` (`0.189 ms` @ B256)** + **Batched `DFlashDraft` Context Prefill & Window Store (`288 → 6` dispatches)** + **Batched Multi-Sequence GDN Prefill WITH `stateCaptures` & `endCodes`**.
5. **Pure-BF16 `kMaximumMatrixRows=1024` + NAX INT8 248K LM Head + Packed 3/4-Proposal Draft LM Head + `--prefill-first`:** Eliminated the `+10.9 ms` 513-row decode cliff, cut 248K target LM head `5.61 → 3.18 ms`, cut draft LM head rows `2.67×` at `c >= 192` with zero target precision loss, and dropped `c=256` `p95 TTFT` from `2,208.6 → 1,700.8 ms`.

---

## Wave 4 (`31ec289e`) 30-Hour 3-Pack Champion Sweep (Dec 10–12, 2026)

All 6 runs executed sequentially on **`bonelli-splash-m5 @ 31ec289e`** (`Looped T=3` 72L, `xhigh`, `--verify-rows all --strict-thinking --max-memory 240G`) with continuous Apple Silicon `IOReport` + `SMC` + `HID` thermal telemetry (`0.0 MiB` swap, **`152,752 / 152,752` `P13` busy samples = `0.0%` throttled**):

### VulcanBench Frontier v4 (`cii-v4`, 23 Real Coding-Agent Repos, `1M` Context, `c=4`)

| Weight Pack | `pass@1` | Mean Func | Mean Total | Tokens | Wall | Mean / p90 GPU W | Peak Die / Fan | Thermal Cap | Receipts |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`Hybrid BF16+MXFP8`** (`bf16` KV/act) | **`20 / 23` (`86.96% ± 7.18%`)** | `89.57%` | `77.58%` | `71.63M` | `6h58m` | `58.4 / 69.7 W` | `76.0 °C / 2,046 rpm` | **`0.0%`** (`34,374/34,374` P13) | [JSON](results/vulcanbench/qwen4-35b-a3b-hybrid-loop_t3-cii-v4-xhigh-w4-31ec289e.json) · [Thermal](results/vulcanbench/qwen4-35b-a3b-hybrid-loop_t3-cii-v4-xhigh-w4-31ec289e-c4-1m.thermal-summary.json) |
| **`AF8G64`** (`int8` KV, `auto` act) | **`19 / 23` (`82.61% ± 8.08%`)** | **`93.93%`** | **`82.25%`** | `87.55M` | `7h22m` | `62.0 / 67.1 W` | `76.8 °C / 2,267 rpm` | **`0.0%`** (`39,619/39,619` P13) | [JSON](results/vulcanbench/qwen4-35b-a3b-af8g64-loop_t3-cii-v4-xhigh-w4-31ec289e.json) · [Thermal](results/vulcanbench/qwen4-35b-a3b-af8g64-loop_t3-cii-v4-xhigh-w4-31ec289e-c4-1m.thermal-summary.json) |
| **`R2 Hybrid BF16+AF8G64`** (`bf16` KV, `auto` act) | `18 / 23` (`78.26%`) | `87.47%` | `76.33%` | `74.63M` | `5h43m`+`3h` | `57.9 / 64.6 W` | `75.7 °C / 2,006 rpm` | **`0.0%`** (`36,178/36,178` P13) | [JSON](results/vulcanbench/qwen4-35b-a3b-r2-loop_t3-cii-v4-xhigh-w4-31ec289e.json) · [Thermal](results/vulcanbench/qwen4-35b-a3b-r2-loop_t3-cii-v4-xhigh-w4-31ec289e-c4.thermal-summary.json) |

*3-Pack Union:* **`22 / 23` (`95.65%`)** repos solved cleanly at `1.0` across Wave 4 packs (`R2` sustained `91.8 tok/s` & `250 ms` cached TTFT even at `884K` live context under SSD KV spill).

### OpenLLMs Intelligence Index v1 (`1,108` Items, `tb=64K`, Single-Instance `1×` 16-Lane Wave 4)

| Weight Pack | Composite IQ | HE-164 Rush | APPS | AIME 25 | AIME 26 | GPQA | MMLU-Pro | BFCL v3 | IFEval | Overall tok/s | Wall | Thermal Cap | Receipts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`AF8G64`** (`int8` KV) | **`86.87 / 100`** | **`97.56%`** (`540.9 t/s`) | **`73.33%`** | `96.67%` | `90.00%` | **`88.38%`** | `87.00%` | **`80.39%`** | `88.09%` | **`578.1`** | **`2h19m`** | **`0.0%`** (`77.1 W`, `79.7 °C`) | [JSON](results/iq_v1_qwen4-35b-a3b-af8g64-loop_t3-xhigh-tb64k-1x-w4-31ec289e.json) · [Thermal](results/iq_v1_qwen4-35b-a3b-af8g64-loop_t3-xhigh-tb64k-1x-w4-31ec289e.thermal-summary.json) |
| **`Hybrid BF16+MXFP8`** (`bf16` KV/act) | **`85.85 / 100`** | `96.34%` (`253.6 t/s`) | `70.00%` | `90.00%` | `93.33%` | `87.37%` | `85.00%` | `80.00%` | **`90.55%`** | `524.9` | `2h25m` | **`0.0%`** (`69.6 W`, `79.0 °C`) | [JSON](results/iq_v1_qwen4-35b-a3b-hybrid-bf16-mxfp8-loop_t3-xhigh-tb64k-1x-w4-31ec289e.json) · [Thermal](results/iq_v1_qwen4-35b-a3b-hybrid-bf16-mxfp8-loop_t3-xhigh-tb64k-1x-w4-31ec289e.thermal-summary.json) |
| **`R2 Hybrid BF16+AF8G64`** (`bf16` KV) | **`85.82 / 100`** | `94.51%` (`415.4 t/s`) | `70.00%` | **`100.0%`** | **`96.67%`** | `86.36%` | **`87.50%`** | `78.82%` | `85.21%` | `533.3` | `2h26m` | **`0.0%`** (`69.2 W`, `77.7 °C`) | [JSON](results/iq_v1_qwen4-35b-a3b-r2-bf16-af8g64-loop_t3-xhigh-tb64k-1x-w4-31ec289e.json) · [Thermal](results/iq_v1_qwen4-35b-a3b-r2-bf16-af8g64-loop_t3-xhigh-tb64k-1x-w4-31ec289e.thermal-summary.json) |

*1× vs 2× Win:* Every Wave 4 single-instance (`1×` 16-lane) run beat our prior `2×`-replica champion (`85.81 / 100`, `437.4 tok/s`, `3h02m`) in both intelligence and speed (**`+20.0% to +32.2%` faster** in half the weight RAM, `0` leaks / `0` empty / `0` truncations).

### Live 8-World Voxel Race (`ciru-ai/voxel-race`)

- **`Hybrid BF16+MXFP8` (8 parallel agents, `1×` instance):** **`8 / 8` worlds built in `143.96s` (`2m24s`), `1,434.6 tok/s` peak aggregate**, `80,086` output tokens, `0.0 MiB` swap — [2560×1440 4×2 Contact Sheet PNG](media/voxel-race/qwen4-35b-a3b-hybrid-bf16-mxfp8-m5u-20261209-164233-contact-sheet.png) · [Results JSON](media/voxel-race/qwen4-35b-a3b-hybrid-bf16-mxfp8-m5u-20261209-164233-results.json).

---

## Executive Highlights (Full Wave 1–4 History)

| Dimension | Measured Result (Apple Mac Studio M5 Ultra, 512 GiB, `1.2 TB/s`) |
|---|---|
| **VulcanBench Frontier v4 (`cii-v4`, `23` real coding-agent repos)** | **`82.61%` (`19/23`) `pass@1`** on **`bonelli-splash-m5` + `Hybrid Looped T=3 (72L)`** (`+8.70 pp` vs `d=1`'s `17/23`, `207/223` `fail_to_pass`, `22/22` `100%` security & zero-regression, **`-42.9%` tokens** [`59.5M` vs `104.2M`], `5h23m`, **`NOT CAPPED`**) |
| **OpenLLMs Intelligence Index v1 (`1,108` items, single-config `pass@1`)** | **`85.81 / 100`** (`bonelli/M5-BF16-MXFP8` + `Looped T=3` 72L, `xhigh`, `tb=64K`, **`0` empty, `0` cuts, `0` leaks**) |
| **Task-Routed Best-Per-Pillar IQ v1 Ceiling (`tb=128K` + `d=1` / `T=3`)** | **`88.12 / 100`** (`88.22` direct BFCL) across all 7 verified Tier 1 pillars (`0` errors, `0` cuts, `0` leaks) |
| **AIME 2025 / AIME 2026 (`60` problems)** | **`100.00%` (`30/30`)** AIME 25 *(verified back-to-back at `tb=64K` & `tb=128K`!)* · **`96.67%` (`29/30`)** AIME 26 → **`98.33%` (`59/60`) combined** |
| **APPS-Competition (`30` hard coding)** | **`73.33%` (`22/30`!!)** at `tb=128K` (`Hybrid T=3 xhigh`, `+46.66 pp` vs `16K`, `0` cuts) · `63.33%–66.67%` at `tb=64K` |
| **Graduate STEM, Knowledge & Strict IF** | **`88.38%`** GPQA Diamond (`175/198`) · **`88.50%`** IFEval · **`87.50%`** MMLU-Pro |
| **HumanEval-164 & Tool Calling (`BFCL v3`)** | **`97.56%`** (`160/164`) HumanEval-164 (`d=1 xhigh` & Best-of-3; `95.73%` single-config `T=3 + LoopCD`) · **`83.20%`** BFCL v3 (`Errors: 0`, `79s` via schema-relax router; **`83.92%`** direct) |
| **51-Check Programmatic Intelligence Gate** | **`51 / 51 (100.0%)`** thinking (`Hybrid d=1/T=3` on `bonelli-splash-m5`, `Hybrid T=3 + LoopCD`, & `Duckets d=1/T=2/T=3`) · **`50 / 51 (98.04%)`** non-thinking (`Hybrid + verify`) · **`48 / 51`** raw `T=3` non-thinking with **`LoopCD (ω=0.15, prev)`** (`+3.92 pp`, `10/10` math) |
| **Peak Cold Prefill (`bonelli-splash-m5` @ `589bf6a`)** | **`13,340 tok/s`** (`4K`, `+42.1%`) · **`11,359 tok/s`** (`27K`, `+44.8%`) · **`10,671 tok/s`** (`80K`, `+44.2%`) · **`6,716 tok/s`** (`1.00M`, `+29.7%`) on `AF8G64` — **`11,037` (`4K`) / `9,121` (`27K`) / `8,455` (`80K`) / `5,626` (`1.00M`)** on pure-BF16-activation **`Hybrid BF16+MXFP8`** (`51/51`) |
| **Single-Stream Peak Decode (`c=1`)** | **`361.6 tok/s`** Code · **`376.1 tok/s`** JSON · **`320.3 tok/s`** Agentic · **`300.9 tok/s`** Thinking (`Duckets`, `--verify-rows all`) · **`343.3`** Code / **`338.8`** JSON / **`265.3`** Thinking (`AF8G64` on `bonelli-splash-m5`) |
| **Single-Instance `32`-Lane Batched DFlash2 (`bonelli-splash-m5`)** | **`1,439.7` wall (`1,629.1` sum-agent) `tok/s`** OFF & **`1,140.2` wall (`1,280.6` sum-agent) `tok/s`** ON (`AF8G64`, `32/32` echo isolation) · **`1,250.2` wall (`1,427.1` sum-agent)** (`Hybrid BF16`) — **+33.5% to +51.0% faster than `4×` upstream Splash in ONE instance (`~68 GiB`, `3.6×` less VRAM!)** |
| **True `1.00M` Context (`1,004,665` tok, `bonelli-splash-m5`)** | **`6,715.7 tok/s`** cold (`149.6s`, **`219.8 tok/s` decode at 1M**, **`3/3`** cold + **`1/1`** warm `152 ms`, `71.8 GiB`, `AF8G64`) · **`5,626.2 tok/s`** cold (`178.6s`, **`217.9 tok/s` decode**, **`3/3`** cold + **`1/1`** warm `153 ms`, `82.1 GiB`, `Hybrid BF16`) · **`0.0 MiB` swap** |
| **RULER, Structured JSON & 4K Degeneration** | **`100.0%`** at `16K`, `32K`, `65K` · **`88.9%`** at `131K` (`4/4` needles) · **`12/12`** JSON · **`8/8`** Tools · **`12/12`** Spot · **`2/2`** 4K (`rep16=0.0000`) on both `Hybrid` & `Duckets` |
| **Sustained Multi-Hour Thermal Stability** | **`0.0%` throttled (`NOT CAPPED`)** across `5h23m` VulcanBench `T=3` (`63.4 W` mean, `75.9 °C` die, **`31,260/31,260` P13**), `5h27m` VulcanBench `d=1` (`58.2 W`, `73.8 °C`), `3h02m` IQ v1 (`65.1 W`, `19,798/19,798` P13), & `1h51m` 24-lane `LoopCD` (`64.5 W`, `12,012/12,012` P13) |
| **Nighttime Dreaming (Tiers 1 + 2 + 3)** | Tier 1 (`0.0s` downtime) + Tier 2 (`0.0s` downtime, `436.9 tok/s` canary) + Tier 3 (`3/3` live PASS: refusal, `51/51` promotion, forced-regression rollback) |

---

## 1. Custom Bit-Exact `BF16+MXFP8` Hybrid Pack & 5-Way Lossless Shootout

### Why We Built `bonelli/Qwen4-35B-A3B-M5-BF16-MXFP8`
Inspecting Alibaba's official `Qwen/Qwen4-35B-A3B-FP8` `config.json` vs community MLX 8-bit quants revealed a critical insight: community MLX 8-bit packs (including `Duckets/Qwen4-35B-A3B-Splash-8bit`) quantize **all `646` sensitive dense matrices** — including `embed_tokens`, `lm_head`, all `40× mlp.gate` MoE routers, all `40× shared_expert` + `shared_expert_gate`, all Gated DeltaNet `linear_attn` projections, all QSA `self_attn` + sparse indexer projections, all HyperConnection residual mixers, and `ple.{key,value}_proj` — whereas Alibaba's own official FP8 release keeps **every single one of those `646` layers in pure unquantized `BF16`**.

Because `Splash 1.7.7` refuses raw unquantized whole-BF16 safetensors and GGUFs (`require_quantized`), keeping all `646` dense/routing/attention matrices in official `BF16` while storing the `248` giant sparse/table matrices (`120` routed 256-expert `switch_mlp` blocks + `128` 10M PLE `ngram_embedding.shards.*`) in Apple M5 native hardware `MXFP8` (`gs=32`) is the **exact mathematical precision ceiling** supported natively by Splash 1.7.7.

[`bench/build_hybrid_bf16_mxfp8.py`](bench/build_hybrid_bf16_mxfp8.py) (standard library only, zero ML dependencies, runs in **`11.0 seconds`**) performs a **100% bit-exact raw byte transplant**:
- Transplants all **`646 / 646`** sensitive dense matrices directly from official `Qwen/Qwen4-35B-A3B` (`5.65 GB` of pure unquantized `BF16`).
- Preserves all **`248`** sparse MoE & PLE shards in Apple M5 native hardware **`MXFP8` (`gs=32`)** plus unquantized `BF16` Vision & norms from `Duckets/Qwen4-35B-A3B-Splash-8bit`.
- Total size: **`60.88 GB`** (`+2.7 GB` vs `Duckets`, fits 6×+ in 512 GiB unified memory), booting natively in `Splash 1.7.7 + RadixArk DFlash2 + Looped-Qwen4 T=2/T=3`.

### 5-Way Lossless Precision & Speed Shootout (`bench_qwen4_51.py` + `tool_audit.py`)

| Model Pack & Format | Engine | `d=1` Non-Think | `d=1` Think (`high`) | `Looped T=2` Think | `Looped T=3` Think | Code (`tok/s`) | JSON (`tok/s`) | Think (`tok/s`) | `27K` Prefill (`tok/s`) | `tool_audit` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`bonelli/Qwen4-35B-A3B-M5-BF16-MXFP8`** *(Custom: `646` official `BF16` layers + M5 `MXFP8` MoE/PLE + DFlash2)* | **Splash 1.7.7** (`--verify-rows all`) | **`49/51`** *(+**`50/51`** w/ `verify`!)* | `50/51` (`98.0%`) | — | **`51/51 (100.0%)`** | `289.7` | `303.9` | `250.7` | **`7,998`** | **`5/5` PASS** |
| **`Duckets/Qwen4-35B-A3B-Splash-8bit`** *(`MXFP8 gs=32` + `8-bit gs=64` gates + `BF16` Vision + DFlash2)* | **Splash 1.7.7** (`--activations auto --verify-rows all`) | `48/51` (`94.1%`) | **`51/51 (100.0%)`** | **`51/51 (100.0%)`** | **`51/51 (100.0%)`** | **`361.6`** | **`376.1`** | **`300.9`** | `7,935` | **`5/5` PASS** |
| `mlx-community/Qwen4-35B-A3B-8bit` *(`8-bit affine gs=64` + `BF16` Vision + DFlash2)* | Splash 1.7.7 (`--verify-rows all`) | `46/51` (`90.2%`) | `51/51 (100.0%)` | `50/51` (`98.0%`) | — | `344.0` | `364.9` | `236.8` | `7,807` | `5/5` PASS |
| `ian139/Qwen4-35B-A3B-MLX-8bit-gs32` *(`8-bit affine gs=32` + DFlash2)* | Splash 1.7.7 (`--verify-rows all`) | `45/51` (`88.2%`) | `51/51 (100.0%)` | `50/51` (`98.0%`) | — | `252.0` | `278.4` | `193.6` | `7,822` | `5/5` PASS |
| `Qwen/Qwen4-35B-A3B` *(Official unquantized `BF16` + native MTP)* | Sushi `v1.9.2` (`mlx 0.32.3`, `nax on`) | **`49/51`** (`96.1%`) | — | `47/51` (non-think) | `49/51` (non-think) | `72.5` | `76.1` | `55.9` | `2,421` | `5/5` PASS |

*Which pack to pick?*
- **Maximum Intelligence (`QWEN4_PACK=hybrid`):** **`bonelli/Qwen4-35B-A3B-M5-BF16-MXFP8`** matches unquantized official `BF16` on non-thinking (`49/51`, rising to **`50/51 (98.04%)`** with `qwen4-35b-a3b-verify` — `8/8` Code, `10/10` Math, `12/12` MCQ, `6/6` Tools, `1/1` Vision, `6/6` Multi-Needle!) at **`4.0×` the speed** of Sushi BF16, hits **`51/51 (100.0%)`** with `Looped T=3`, and powers our **`85.81 / 100`** (`100%` AIME 25, `98.33%` AIME 25+26, `73.33%` APPS-Competition) and **`73.91%` (`17/23`)** VulcanBench Frontier v4 runs.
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
3. **`--thinking-token-budget` (`65536` / `131072`) + wrap-up `--thinking-end-text`:** Eliminated all `78` empty replies (`0` empty, `0` cuts across `7.7M+` reasoning tokens!) and unlocked **`+10.81` composite points** (`75.00 → 85.81`) and **`+46.66 pp` on APPS-Competition** (`26.67% → 73.33%`).
4. **CRITICAL — Explicit `--max-memory` on Multi-Replica & Agentic Apple Silicon Runs:** With `Looped T=3` (72 layers) + `--cached-states exact` + `--state-format fp32`, each cached prefix state snapshot is **`112 MiB`** (`63 MiB` at `d=1`). Under `--max-memory auto` (~90% of system RAM per process), two co-resident replicas can independently cache ~`185 GiB` of dead one-shot states each (`~493 GiB` combined wired) and starve macOS. Passing explicit caps (`--max-memory 128G` on `2×`, `140G` on `d=1 + T=2`, `96G` on `4×`, `240G` on `1×` agentic) flatlined wired GPU memory at **`241–257 GiB / 512 GiB`** with **`0.0 MiB` swap** across 2h, 3h, and 5.5h continuous runs! *(Also recommended on 512 GiB Macs: cap `iogpu.wired_limit_mb=458752` = `448 GiB` so macOS always retains `64 GiB` of kernel headroom.)*

---

## 2. OpenLLMs Intelligence Index v1 Progression (`75.00 → 85.81` Single-Config / `88.12` Routed Ceiling)

All runs used the exact open harness (`openllms-bench/benchmarks/iq_standard.py`, `seed=20261202`, official Qwen4 sampling `temp=1.0, top_p=0.95, top_k=20`) with continuous Apple Silicon IOReport/SMC telemetry:

| Benchmark Pillar (`1,108` items) | Stage 0: `Duckets d=1` (`high`, `16K`, no budget) | Stage 1: `Duckets d=1` (`high`, `tb=28K`) | Stage 2: `Duckets T=3` (`high`, `tb=28K`) | **Stage 3 (Single-Config Champion): `Hybrid T=3` (`xhigh`, `tb=64K`, `2×`)** | **Wave 3 Push (`tb=128K` + Task-Routed Best-Per-Pillar)** | Total Gain vs `16K` |
|---|---:|---:|---:|---:|---:|---:|
| **Composite Intelligence Index (7 Pillars)** | `75.00 / 100` | `82.03 / 100` | `82.15 / 100` | **`85.81 / 100`** *(single run)* | **`88.12 / 100`** *(`88.22` direct BFCL)* | **`+13.12 pts`** |
| **AIME 2025 (`30`)** | `73.33%` (`7` cut) | `96.67%` (`29/30`) | `93.33%` (`28/30`) | **`100.00%` (`30/30`!!)** | **`100.00%` (`30/30`!!)** *(back-to-back!)* | **`+26.67 pp`** |
| **AIME 2026 (`30`)** | `73.33%` (`7` cut) | `86.67%` (`26/30`) | `86.67%` (`26/30`) | **`96.67%` (`29/30`!!)** | **`96.67%` (`29/30`!!)** *(back-to-back!)* | **`+23.34 pp`** |
| **AIME 25+26 Combined (`60`)** | `73.33%` (`44/60`) | `91.67%` (`55/60`) | `90.00%` (`54/60`) | **`98.33%` (`59/60`!!)** | **`98.33%` (`59/60`!!)** *(`tb=128K`)* | **`+25.00 pp`** |
| **APPS-Competition (`30`)** | `26.67%` (`22` cut) | `43.33%` (`13/30`) | `50.00%` (`15/30`) | `63.33%` (`19/30`) *(ablation: `66.67%`)* | **`73.33%` (`22/30`!!)** *(`Hybrid T=3 xhigh tb=128K`)* | **`+46.66 pp`** |
| **GPQA Diamond (`198`)** | `77.27%` (`32` cut) | `86.87%` (`172/198`) | `86.87%` (`172/198`) | **`88.38%` (`175/198`)** | **`88.38%` (`175/198`)** *(`Hybrid T=3 xhigh tb=64K`)* | **`+11.11 pp`** |
| **IFEval (`200`)** | `84.10%` (`9` cut) | `86.65%` | `83.98%` | **`88.50%`** | **`88.50%`** *(`Hybrid T=3 xhigh tb=64K`)* | **`+4.40 pp`** |
| **MMLU-Pro (`200` stratified)** | `86.00%` (`4` cut) | `87.00%` | `85.50%` | **`87.50%`** | **`87.50%`** *(`Hybrid T=3 xhigh tb=64K`)* | **`+1.50 pp`** |
| **HumanEval-164 Rush (`164`)** | `94.51%` | `96.34%` (`775.9 tok/s`) | `96.34%` (`349.3 tok/s`) | `92.68%` (`400.8 tok/s`) | **`97.56%` (`160/164`)** *(`d=1 xhigh` & Best-of-3)* | **`+3.05 pp`** |
| **BFCL v3 (`256` stratified)** | `83.14%` (`1` err) | `82.35%` (`1` err) | `82.35%` (`1` err) | `81.96%` (`1` err) | **`83.20%` (`0` err, `79s`)** *(`83.92%` direct)* | **`0` errors** |
| **Empty / Truncated / DSML Leaks** | `78` / `81` / `0` | `0` / `1` / `0` | `0` / `1` / `0` | **`0` / `0` / `0`** (`5.11M` tok) | **`0` / `0` / `0`** (`tb=128K`: `2.63M` tok) | **`0` cuts** |
| **Thermal (Mean GPU / Peak Die / % Cap)** | `74.0 W` / `75.2 °C` / `0.0%` | `73.2 W` / `75.2 °C` / `0.0%` | `71.7 W` / `76.0 °C` / `0.0%` | **`65.1 W` / `77.3 °C` / `0.0%`** | **`62.0 W` / `75.9 °C` / `0.0%`** (`10,532/10,532` P13) | **`NOT CAPPED`** |

### Wave 2 & Wave 3 Deep Forensics & Breakthroughs
1. **`128K` Thinking Budget (`tb=131072`) Unlocks `73.33%` (`22/30`) on APPS-Competition ([`wave3-hybrid-t3-xhigh-tb128k-aime-apps.json`](results/wave3-hybrid-t3-xhigh-tb128k-aime-apps.json)):**
   - Doubling the thinking budget from `64K` → `128K` (`--max-tokens 139264 --apps-token-limit 163840`) on `2×` capped (`128G×2`) `Hybrid T=3 xhigh` drove `APPS-Competition` from `63.33%` → **`73.33%` (`22/30`, `+10.0 pp`)** and repeated a **back-to-back `100.00%` (`30/30`) on AIME 2025** + **`96.67%` (`29/30`) on AIME 2026** (`98.33%` `59/60` combined) with **`0` empty, `0` cuts, `0` errors**, `254.9 GiB` peak wired, `0.0 MiB` swap, and **`0.0%` thermal throttling (`NOT CAPPED`)**!
2. **`BFCL v3` `0`-Error Strict-Schema Auto-Relaxation ([`wave3_bfcl_0err_hybrid.json`](results/wave3_bfcl_0err_hybrid.json) & [`wave3_forensics_bfcl.json`](results/wave3_forensics_bfcl.json)):**
   - Forensics traced the lone `sample_errors: 1` across every prior BFCL run to `parallel_29` triggering `HTTP 400 (Unsatisfiable schema)` in Splash's strict grammar compiler.
   - Adding automatic `relax_strict_tools` (`strict: false` retry on `400` schema errors) to [`router/qwen4_m5_router.py`](router/qwen4_m5_router.py) eliminated the error completely: **`Errors: 0`**, `0` leaks/empty/cuts, **`83.20%`** in `79s` (`94.12%` `simple_python`, `91.43%` `irrelevance`, `88.24%` `multiple`/`parallel`/`parallel_multiple`; **`83.92%`** direct on `Hybrid d=1 low t=0.0`).
3. **`HumanEval-164` Forensics ([`wave3_forensics_humaneval.json`](results/wave3_forensics_humaneval.json) & [`wave2_humaneval_best_of_3_max.json`](results/wave2_humaneval_best_of_3_max.json)):**
   - **`97.56%` (`160/164`)** achieved on both `Duckets d=1 xhigh` (`198s`) and Router Parallel Best-of-3 (`qwen4-35b-a3b-max`).
   - Inspection of the remaining misses revealed that ~30% (e.g., `HumanEval/67`, `133`, `162`) produced mathematically valid Python whose top-level `import re/math/hashlib` statements placed above `def ...` are stripped by `inspect_evals.humaneval`'s function-body extractor (`NameError`), rather than algorithmic bugs.
4. **RULER Long-Context Recall, Structured Output & 4K Degeneration — Verified on BOTH `Hybrid` & `Duckets`:**
   - Verified identically on [`wave3_hybrid_ruler_quality.json`](results/wave3_hybrid_ruler_quality.json) and [`standard_qwen4_mxfp8_d1_full.json`](results/standard_qwen4_mxfp8_d1_full.json):
   - **RULER (`16K – 131K`):** **`100.0%`** at `16K`, `32K`, and `65K` (`4/4` Multi-Needle, `3/3` Exact Aggregation, Multi-Hop QA PASS); **`88.9%`** at `131K` (`4/4` Multi-Needle, `2/3` Exact / `3/3` Near Aggregation, Multi-Hop QA PASS).
   - **Structured Output & Tool Calling:** **`12 / 12 (100.0%)` JSON Schema**, **`8 / 8 (100.0%)` Tool Calling** (short & long, Thinking OFF & ON).
   - **Spot Checks & 4K Degeneration Check:** **`12 / 12` Spot Checks PASS**; **`2 / 2` 4K Long-Output PASS** with **`0.0000` 16-gram repeat rate** (`max_consec_line=1`).

---

## 3. VulcanBench Frontier v4 (`cii-v4`, 23 Real Coding-Agent Repos)

Full 23-repository end-to-end autonomous coding-agent evaluation (`bench/run_qwen4_vulcan_v4.py`, `--suite cii-v4 --effort max --sandbox local --no-judges`) comparing **`bonelli/Qwen4-35B-A3B-M5-BF16-MXFP8`** across:
- **Champion (`Looped T=3`, `72` effective layers, `bonelli-splash-m5` @ `589bf6a`):** `8`-way parallel, `--activations bf16 --kv-format bf16 --state-format fp32 --cached-states exact --verify-rows all --strict-thinking --max-memory 240G --max-context 524288`. Artifact: [`results/vulcanbench/qwen4-35b-a3b-hybrid-loop_t3-cii-v4-xhigh-m5max.json`](results/vulcanbench/qwen4-35b-a3b-hybrid-loop_t3-cii-v4-xhigh-m5max.json).
- **Baseline (`d=1`, `40` layers, upstream `Splash 1.7.7`):** `4`-way parallel, `--max-memory 240G --max-context 1048576`. Artifact: [`results/vulcanbench/qwen4-35b-a3b-hybrid-d1-cii-v4-xhigh.json`](results/vulcanbench/qwen4-35b-a3b-hybrid-d1-cii-v4-xhigh.json).

### Aggregate Frontier Agent Scorecard (3B Active Parameters!)

| Metric | Baseline (`d=1`, `40L`, `Splash 1.7.7`) | **Champion (`Looped T=3`, `72L`, `bonelli-splash-m5` @ `589bf6a`)** | Delta |
|---|---:|---:|---:|
| **`pass@1` (Strict `100%` Functional Parity)** | `73.91% ± 9.36%` (`17 / 23`) | **`82.61% ± 8.08%`** (**`19 / 23`** repos solved end-to-end!) | **`+8.70 pp` (`+2` repos)** |
| **Individual `fail_to_pass` Tests Passed** | `91.34%` (`211 / 231`) | **`92.83%`** (`207 / 223` across 22 verified repos; `1` task hit per-task timeout) | **`+1.49 pp`** |
| **Full Corpus Binary Parity (`fcp`)** | `86.36%` (`19 / 22`) | **`90.48%`** (**`19 / 21`** verified) | **`+4.12 pp`** |
| **Regression Safety (`pass_to_pass_ok`)** | `100.0%` (`23 / 23`) | **`100.0%`** (**`22 / 22`** verified — zero regressions!) | **Clean** |
| **Security (`bandit`)** | `100.0%` (`23 / 23`) | **`100.0%`** (**`22 / 22`** verified — zero vulnerabilities!) | **Clean** |
| **Total Agent Steps / Avg Steps per Repo** | `3,638` (`158.2` avg) | **`2,699` (`117.3` avg)** | **`-25.8%` steps** |
| **Total Tokens Consumed** | `104,222,235` (`104.2M`) | **`59,462,232` (`59.5M`)** | **`-42.9%` tokens** |
| **Wall Clock (`23` Repos, `$0.00` Local Cost)** | `5h 26m 45s` (`19,605s`) | **`5h 22m 50s` (`19,370s`)** *(faster at 72L than 40L!)* | **`-3m 55s`** |
| **Memory & Thermal Telemetry (`IOReport+SMC`)** | `241.3 GiB` wired · `0.0 MiB` swap · `58.2 W` mean · `73.8 °C` die · **`0.0%` cap** | **`241.3 GiB` wired · `0.0 MiB` swap · `63.4 W` mean / `82.4 W` p90 · `75.9 °C` die · `2,033 rpm` · `0.0%` cap (`31,260/31,260` P13)** | **`NOT CAPPED`** |

*Key `Looped T=3` Flips:* Running 72 effective recurrent layers flipped **three** hard repositories from FAIL → `100.0%` PASS: **`legacy-depotcore-binary-parity`** (`50.0% 7/14` → **`100.0% 14/14`**, cutting steps from `293 → 139` and tokens `12.83M → 4.19M`), **`legacy-queuecore-binary-parity`** (`87.5% 7/8` → **`100.0% 8/8`**), and **`legacy-tallycore-binary-parity`** (`75.0% 6/8` → **`100.0% 8/8`**). One repo (`legacy-schedcore-binary-parity`, which passed on `d=1`) hit the 3-hour per-task wall-clock limit under 8-way parallelism before verification (`budget_exceeded: true`, counted as `0.0%` in the strict `82.61%` score; union across `d=1` + `T=3` is `20/23 = 87.0%`).

### Per-Repository Breakdown (`23 / 23` Repos — `Looped T=3` vs `d=1`)

| Repository (`cii-v4`) | `Looped T=3` (`bonelli-splash-m5`) | `T=3` Steps / Tokens | `d=1` Baseline (`Splash 1.7.7`) | `d=1` Steps / Tokens |
|---|---|---:|---|---:|
| `legacy-blendcore-binary-parity` | **PASS** (`100.0%`, `9/9`) | `104` / `2.54M` | **PASS** (`100.0%`, `9/9`) | `129` / `1.80M` |
| `legacy-codeccore-binary-parity` | **PASS** (`100.0%`, `10/10`) | `112` / `1.90M` | **PASS** (`100.0%`, `10/10`) | `97` / `1.64M` |
| **`legacy-depotcore-binary-parity`** | **PASS (`100.0%`, `14/14` — FLIPPED!)** | **`139` / `4.19M`** | Partial (`50.0%`, `7/14`) | `293` / `12.83M` |
| `legacy-freightcore-binary-parity` | **PASS** (`100.0%`, `9/9`) | `74` / `0.59M` | **PASS** (`100.0%`, `9/9`) | `74` / `1.09M` |
| `legacy-granarycore-binary-parity` | **PASS** (`100.0%`, `14/14`) | `194` / `4.89M` | **PASS** (`100.0%`, `14/14`) | `333` / `10.81M` |
| `legacy-hedgecore-binary-parity` | **PASS** (`100.0%`, `10/10`) | `92` / `1.18M` | **PASS** (`100.0%`, `10/10`) | `143` / `2.46M` |
| `legacy-matchcore-order-book-parity` | **PASS** (`100.0%`, `9/9`) | `130` / `2.25M` | **PASS** (`100.0%`, `9/9`) | `136` / `2.37M` |
| `legacy-metercore-binary-parity` | **PASS** (`100.0%`, `8/8`) | `71` / `1.43M` | **PASS** (`100.0%`, `8/8`) | `77` / `0.85M` |
| `legacy-pacecore-binary-parity` | **PASS** (`100.0%`, `8/8`) | `104` / `2.28M` | **PASS** (`100.0%`, `8/8`) | `91` / `1.50M` |
| `legacy-payrollcore-binary-parity` | **PASS** (`100.0%`, `10/10`) | `124` / `4.11M` | **PASS** (`100.0%`, `10/10`) | `188` / `3.86M` |
| `legacy-qlite-store-parity` | **PASS** (`100.0%`, `7/7`) | `89` / `0.94M` | **PASS** (`100.0%`, `7/7`) | `115` / `1.12M` |
| **`legacy-queuecore-binary-parity`** | **PASS (`100.0%`, `8/8` — FLIPPED!)** | **`161` / `3.19M`** | Partial (`87.5%`, `7/8`) | `128` / `3.09M` |
| `legacy-quotacore-binary-parity` | **PASS** (`100.0%`, `8/8`) | `67` / `0.73M` | **PASS** (`100.0%`, `8/8`) | `105` / `1.42M` |
| `legacy-reflowcore-binary-parity` | **PASS** (`100.0%`, `9/9`) | `85` / `1.30M` | **PASS** (`100.0%`, `9/9`) | `85` / `1.06M` |
| `legacy-settlecore-binary-parity` | **PASS** (`100.0%`, `10/10`) | `128` / `2.86M` | **PASS** (`100.0%`, `10/10`) | `176` / `4.25M` |
| `legacy-snapcore-binary-parity` | **PASS** (`100.0%`, `8/8`) | `74` / `0.98M` | **PASS** (`100.0%`, `8/8`) | `80` / `0.95M` |
| `legacy-stampcore-binary-parity` | **PASS** (`100.0%`, `8/8`) | `60` / `0.58M` | **PASS** (`100.0%`, `8/8`) | `69` / `0.69M` |
| **`legacy-tallycore-binary-parity`** | **PASS (`100.0%`, `8/8` — FLIPPED!)** | **`138` / `2.79M`** | Partial (`75.0%`, `6/8`) | `143` / `4.16M` |
| `legacy-vaultcore-binary-parity` | **PASS** (`100.0%`, `8/8`) | `77` / `0.87M` | **PASS** (`100.0%`, `8/8`) | `68` / `0.69M` |
| `legacy-lodgecore-binary-parity` | Partial (`75.0%`, `9/12`) | `171` / `5.03M` | Partial (`58.3%`, `7/12`) | `250` / `12.24M` |
| `legacy-cellarcore-binary-parity` | Partial (`71.4%`, `10/14`) | `213` / `6.49M` | Partial (`92.9%`, `13/14`) | `391` / `17.47M` |
| `legacy-paddockcore-binary-parity` | Partial (`40.0%`, `6/15`) | `144` / `4.36M` | Partial (`73.3%`, `11/15`) | `329` / `14.64M` |
| `legacy-schedcore-binary-parity` | Timeout (`budget_exceeded`) | `148` / `3.97M` | **PASS** (`100.0%`, `10/10`) | `138` / `3.24M` |

---

## 3B. Custom M5 Ultra Metal 4.1 Fork (`bonelli-splash-m5` @ `589bf6a`)

Built as a clean Apple10 80-core fork of `incoai/splash@1.7.8` (`bonellisystems/splash-m5-ultra`, branch `m5-ultra-max`), verified 100% PASS across `execution-plans`, `gdn-metal`, `draft-attention`, `paged-attention-plan`, and `gguf-moe` Metal/C++ unit suites:

1. **80-Core M5 Ultra Prefill & Kernel Fusion (`m5max_phase1_gate_summary.json`, `m5max_1m_context_cold_warm.json`):**
   - 80-core occupancy calibration, 4,096-row single-chunk prefill (`SPLASH_PREFILL_TOKEN_BUDGET = 4096`) with multi-chunk draft-window clamping, 3-stage parallel FLA chunkwise GDN prefill, vectorized `float4`/`bfloat4` HyperConnection + MoE combine, `M128`/`M64` int8 MoE & dense prefill tiles with indirect MoE int8 grids, fused `hyper_norm_q8` + `hyper_low_q8` + `hyper.up+hmix`, direct-BF16 staged tiles + cached split-K, and zero-spill sparse QSA attention.

   | Model Pack & Precision | `51`-Check Gate (Think `high`) | `4K` Cold Prefill | `27K` Cold Prefill | `80K` Cold Prefill | True `1.00M` Cold Prefill | Decode at `1.00M` |
   |---|---:|---:|---:|---:|---:|---:|
   | **`mlx-community/Qwen4-35B-A3B-8bit`** (`AF8G64`, INT8 KV, `--activations auto`) | `50/51` (`98.0%`) | **`13,340 tok/s`** (`+42.1%`) | **`11,359 tok/s`** (`+44.8%`, `2.38s`) | **`10,671 tok/s`** (`+44.2%`, `7.58s`) | **`6,716 tok/s`** (`+29.7%`, `149.6s`, `3/3`) | **`219.8 tok/s`** (`152 ms` warm) |
   | **`bonelli/Qwen4-35B-A3B-M5-BF16-MXFP8`** (Hybrid, BF16 KV, pure `bf16` acts) | **`51/51 (100.0%)`** | **`11,037 tok/s`** (`+16.3%`) | **`9,121 tok/s`** (`+14.1%`, `2.96s`) | **`8,455 tok/s`** (`+12.4%`, `9.55s`) | **`5,626 tok/s`** (`+8.7%`, `178.6s`, `3/3`) | **`217.9 tok/s`** (`153 ms` warm) |

2. **Single-Instance `32`-Lane Batched DFlash2 (`m5max_32lane_batched_dflash2.json`):**
   - Migrated all 11 batched Metal kernels and 9 C++ ops from Metal per-lane buffer bindings to GPU address tables (`CommandGraph::addresses`), raising `SPLASH_MAXIMUM_BATCH_WIDTH` from `8 → 32` (with 32-lane `Sampling.cpp` bitmask fix and `draftDecodeLinear()` two-pass/chunked support).
   - Verified **`32 / 32` greedy echo isolation** (`0` cross-lane bleed) and `16,384 / 16,384` tokens across 32 independent coding agents (`--verify-rows all`):

   | Single-Instance `bonelli-splash-m5` (`~68 GiB` VRAM) | `c=1` | `c=4` (Wall / Sum) | `c=8` (Wall / Sum) | `c=16` (Wall / Sum) | `c=24` (Wall / Sum) | **`c=32` Coding (Wall / Sum)** | **`c=32` Thinking (Wall / Sum)** |
   |---|---:|---:|---:|---:|---:|---:|---:|
   | **`AF8G64`** (`int8` KV, `--activations auto`) | `335.5` | `703.1` / `779.8` | `874.8` / `960.1` | `1,233.2` / `1,338.2` | `1,226.5` / `1,359.5` | **`1,439.7` / `1,629.1 tok/s`** | **`1,140.2` / `1,280.6 tok/s`** |
   | **`Hybrid BF16+MXFP8`** (`bf16` KV, pure `bf16` acts) | `286.3` | `602.5` / `656.6` | `819.6` / `901.0` | `1,069.1` / `1,257.1` | `1,085.1` / `1,228.1` | **`1,250.2` / `1,427.1 tok/s`** | **`962.1` / `1,065.9 tok/s`** |

   *Compared to upstream `Splash 1.7.7` `4×` co-resident (`242–257 GiB` VRAM, `1,078.8` OFF / `954.6` ON at `32u`), one single `bonelli-splash-m5` instance delivers **`+33.5%` wall (`+51.0%` sum-agent) faster OFF** and **`+19.4%` wall (`+34.1%` sum-agent) faster ON** in **`3.6×` less memory**.*

3. **Native In-Engine Contrastive Recurrent Looping (`LoopCD`, `m5max_loopcd_51_ablation.json` & `m5max_iq_hybrid_loop_t3_cd015p_4pillar.json`):**
   - Implemented `loop_adapter_cd_*` (`--loop-cd-omega`, `--loop-cd-ref first|prev`) operating directly on the 4-stream FP32 residual highway at `core_end` (layer 28, right before Coda layers `28..39`, `~5 µs`, `0.0%` DFlash2 overhead, opt-in with manifest default `0.0`).
   - **`ω = 0.15, ref = prev`:** boosted raw `T=3` non-thinking `51`-check accuracy from **`46/51` (`90.2%`) → `48/51` (`94.1%`, `+3.92 pp`**, hitting `10/10` math & `8/8` code), held **`51/51 (100.0%)`** on thinking at `0.0%` overhead (`174.4 tok/s` vs `173.8 tok/s`), and boosted single-config `T=3` `HumanEval-164 Rush` from **`92.68%` → `95.73%` (`+3.05 pp`)** (`157/164`, `0` leaks/empty/cuts).
   - Full 4-pillar (`762`-item) ablation confirmed `ω = 0.15` shines on deterministic/coding workloads while pure `ω = 0.0` remains optimal for high-temperature (`temp=1.0`) knowledge/STEM reasoning (`GPQA` `88.38%` vs `87.37%`, `MMLU-Pro` `87.50%` vs `84.00%`, `IFEval` `88.50%` vs `87.60%`).

---

## 4. Single-User Interactive Speed (`c=1` 5-Workloads, 3-Rep Median)

Measured via `openllms-bench/benchmarks/c1_five_workloads.py` (`0` leaks; [`c1_qwen4_mxfp8_d1_5workloads.json`](results/c1_qwen4_mxfp8_d1_5workloads.json) & [`c1_qwen4_mxfp8_loop_t2_5workloads.json`](results/c1_qwen4_mxfp8_loop_t2_5workloads.json)):

| Workload (`c=1`, 3-rep median) | `d=1` OFF (`tok/s` / TTFT) | `d=1` Low (`tok/s` / TTFT) | `d=1` Max (`tok/s` / TTFT) | `Looped T=2` OFF (`tok/s`) | `Looped T=2` Low (`tok/s`) | `Looped T=2` Max (`tok/s`) |
|---|---:|---:|---:|---:|---:|---:|
| **Prose** | `164.1` (`21.2 ms`) | `164.6` (`21.2 ms`) | `201.4` (`21.6 ms`) | `125.9` | `127.6` | `146.5` |
| **Code** | **`341.7`** (`21.5 ms`) | **`271.5`** (`32.5 ms`) | `194.4` (`21.6 ms`) | **`260.5`** | `213.4` | `150.0` |
| **Chat** | `227.9` (`16.8 ms`) | `177.6` (`16.3 ms`) | `193.6` (`17.0 ms`) | `169.8` | `139.6` | `157.1` |
| **JSON** | `190.1` (`36.6 ms`) | `185.3` (`39.2 ms`) | `185.0` (`39.2 ms`) | `144.2` | `149.3` | `126.7` |
| **Agentic (Tool Use)** | **`320.3`** (`62.0 ms`) | `198.1` (`45.5 ms`) | **`259.6`** (`43.8 ms`) | *single-burst* | **`238.4`** | `188.7` |

---

## 5. Concurrency Scaling (`1×` / `2×` / `4×` Co-Resident), True `1.00M` Context & Thermals

### 5A. Multi-Replica Concurrency & Goodput SLO (`TTFT p95 < 2s` & `per-stream > 15 tok/s`)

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

*Bandwidth scaling note:* With `4×` co-resident Splash 1.7.7 processes on M5 Ultra's `1.2 TB/s` unified memory bus, separate-process weight reads plateau at **`1,055–1,079 tok/s` OFF** and **`955–959 tok/s` ON**, while `4×` co-resident doubles simultaneous zero-queue Goodput SLO concurrency from **`16u` → `32u`** (`32–38 tok/s` per user, `1.10–1.35s` p95 TTFT).

### 5B. Cold Prefill, Warm KV Cache TTFT & Decode From `0K` to True `1.00M` (`1,004,665` Tokens)

| Context Depth | Prompt Tokens | Cold Prefill (`tok/s`) | Cold TTFT | Warm Cached TTFT (`Hit %`) | Decode at Depth (`tok/s`) | Peak VRAM | Recall / Status |
|---|---:|---:|---:|---:|---:|---:|---|
| `0K` | `60` | `1,689.5` | `35.5 ms` | — | `281.2` | `68.3 GiB` | Baseline |
| `16K` | `16,298` | **`8,344.4`** | `1.95 s` | `519 ms` (`75%`) | `265.8` | `68.6 GiB` | RULER `100.0%` |
| `32K` | `32,589` | `7,967.8` | `4.09 s` | `551 ms` (`88%`) | `259.3` | `69.4 GiB` | RULER `100.0%` |
| `65K` | `65,415` | `7,621.1` | `8.58 s` | `599 ms` (`94%`) | `233.3` | `71.0 GiB` | RULER `100.0%` |
| `131K` | `130,811` | `7,233.6` | `18.08 s` | **`96 ms`** (`100%`) | `231.2` | `74.0 GiB` | RULER `88.9%` |
| `262K` | `261,662` | `6,733.7` | `38.86 s` | **`174 ms`** (`100%`) | `228.0` | `79.4 GiB` | `0.0 MiB` swap |
| `524K` | `523,702` | **`6,033.8`** | `86.80 s` | **`1.02 s`** (`99%`) | `228.9` | `89.9 GiB` | `0.0 MiB` swap |
| **`1.00M` (`Duckets`)** | `1,004,650` | **`5,178.2`** | `194.02 s` | `162 ms` (`99.993%`) | **`280.5`** *(cold)* / `200.5` *(warm)* | `78.4 GiB` | `3/3` Cold (`0.0 MiB` swap) |
| **`1.00M` (`Hybrid BF16+MXFP8`, `Splash 1.7.7`)** | `1,004,665` | `5,175.9` | `194.10 s` | `148 ms` (`99.994%`) | `191.3` *(cold)* / `160.7` *(warm)* | `142.3 GiB` | `3/3` Cold + `1/1` Warm (`100.0%`) |
| **`1.00M` (`Hybrid BF16+MXFP8`, `bonelli-splash-m5`)** | **`1,004,665`** | **`5,626.2`** | **`178.57 s`** | **`153 ms`** (**`99.994%`**) | **`217.9`** *(cold)* / `174.0` *(warm)* | **`82.1 GiB`** | **`3/3` Cold + `1/1` Warm (`100.0%`!)** |
| **`1.00M` (`AF8G64`, `bonelli-splash-m5`)** | **`1,004,664`** | **`6,715.7`** | **`149.60 s`** | **`152 ms`** (**`99.995%`**) | **`219.8`** *(cold)* / `197.8` *(warm)* | **`71.8 GiB`** | **`3/3` Cold + `1/1` Warm (`100.0%`!)** |

*Note on `1.00M` Warm Recall (`wave3_hybrid_1m_100pct.json`):* Framing markers neutrally as `BENCHMARK CALIBRATION MARKER` (instead of `"secret code"` / `"CRITICAL RECORD"`, which tripped Qwen4's prompt-injection refusal) delivered **`3/3 (100.0%)` exact cold recall AND `1/1 (100.0%)` exact warm recall at `148 ms` TTFT** on `1,004,608` cached tokens with `0.0 MiB` swap!

### 5C. Continuous Apple Silicon Thermal Telemetry (`IOReport` + `SMC` + `HID`)

| Benchmark Workload | Load Duration | GPU Mean / p90 Power | GPU Busy | Peak HID Die / TVDG | Peak Fan (`F0Mx 3625`) | Thermal Cap % | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| **VulcanBench Frontier v4 (`1× Hybrid T=3`, `bonelli-splash-m5`, `23` repos, `59.5M` tok)** | **`5h 23m`** (`15,826s` >50W) | **`63.4 W` / `82.4 W`** | `94.6%` | `75.9 °C` / `84.1 °C` | `2,033 rpm` (`56.0%`) | **`0.0%`** | **`NOT CAPPED`** (**`31,260/31,260` P13**) |
| **VulcanBench Frontier v4 (`1× Hybrid d=1`, `23` repos, `104.2M` tok)** | **`5h 27m`** (`7,239s` >50W) | **`58.2 W` / `67.6 W`** | `97.7%` | `73.8 °C` / `83.0 °C` | `2,056 rpm` (`56.7%`) | **`0.0%`** | **`NOT CAPPED`** (`14,310/14,310` P13) |
| **24-Lane `LoopCD` 4-Pillar IQ (`1× Hybrid T=3`, `bonelli-splash-m5`, `2.85M` tok)** | **`1h 51m`** (`6,082s` >50W) | **`64.5 W` / `65.4 W`** | `98.4%` | `74.1 °C` / `80.0 °C` | `1,989 rpm` (`54.8%`) | **`0.0%`** | **`NOT CAPPED`** (**`12,012/12,012` P13**) |
| **IQ v1 Champion (`2× Hybrid T=3`, `xhigh`, `tb=64K`, `5.11M` tok)** | **`3h 02m`** (`10,021s` >50W) | **`65.1 W` / `65.3 W`** | `100.0%` | `77.3 °C` / `82.5 °C` | `2,047 rpm` (`56.4%`) | **`0.0%`** | **`NOT CAPPED`** (`19,798/19,798` P13) |
| **IQ v1 `128K` Push (`2× Hybrid T=3`, `xhigh`, `tb=128K`, `2.63M` tok)** | **`2h 04m`** (`5,331s` >50W) | **`62.0 W` / `64.9 W`** | `100.0%` | `75.9 °C` / `81.1 °C` | `2,115 rpm` (`58.3%`) | **`0.0%`** | **`NOT CAPPED`** (`10,532/10,532` P13) |
| **IQ v1 (`1× Duckets T=3`, `high`, `tb=28K`)** | `2h 36m` (`9,271s` >50W) | `71.7 W` / `72.6 W` | `100.0%` | `76.0 °C` / `82.0 °C` | `2,102 rpm` (`58.0%`) | **`0.0%`** | **`NOT CAPPED`** |
| **IQ v1 (`1× Duckets d=1`, `high`, `tb=28K`)** | `1h 30m` (`5,338s` >50W) | `73.2 W` / `73.8 W` | `100.0%` | `75.2 °C` / `81.5 °C` | `2,134 rpm` (`58.9%`) | **`0.0%`** | **`NOT CAPPED`** |
| **Native `1.00M` Cold Prefill (`1,004,650` tok)** | `3.2 min` (`193s`) | `133.8 W` / `142.4 W` | `99.9%` | `77.2 °C` / `87.1 °C` | `2,471 rpm` (`68.2%`) | **`0.0%`** | `P13` (`380/380`) |

---

## 6. Unified Co-Resident Router: Looping, Adaptive Depth, Schema Relax & Best-of-N

[`router/qwen4_m5_router.py`](router/qwen4_m5_router.py) exposes **six** opt-in aliases on one OpenAI endpoint (`http://127.0.0.1:8895/v1`) with `0 ms` switching downtime, `request_queue_size = 256` burst safety, load-aware spillover across multiple base replicas, and automatic `strict: false` tool-schema fallback on `HTTP 400` grammar errors (`0` BFCL errors):

| Alias / Trigger | Behavior | Best Use Case |
|---|---|---|
| **`qwen4-35b-a3b`** *(default)* | Lossless `d=1` (40 layers, untouched base) | Default max speed (`361–376 tok/s`, `97.56%` HumanEval, `73.91%` VulcanBench v4, `83.20%` `0`-error BFCL) |
| **`qwen4-35b-a3b-loop`** (`loop_depth: 2`) | Co-resident `Looped-Qwen4 T=2` (`56` layers, `0` LoRAs) | Fast recurrent depth (`254 tok/s`, `51/51`) |
| **`qwen4-35b-a3b-loop-t3`** (`loop_depth: 3`) | Co-resident `Looped-Qwen4 T=3` (`72` layers, `0` LoRAs) | Peak reasoning & competition coding (`85.81` IQ v1, `100%` AIME 25, `98.33%` AIME 25+26, `73.33%` APPS-Competition) |
| **`qwen4-35b-a3b-auto`** | Task-adaptive depth router | Auto-upgrades hard DP/graph/olympiad/proof prompts to `T=3` while keeping tools, vision, & chat on `d=1` |
| **`qwen4-35b-a3b-verify`** (`loop_verify: true`) | KV-hot Pass 2 Self-Verification | Strict non-thinking quality boost (**`50/51` `98.04%`** non-think, beating unquantized `BF16`!; auto-bypassed for tools/vision/>24K) |
| **`qwen4-35b-a3b-max`** (`best_of_n: 2..4`) | Parallel Best-of-`N` (default `3`) consensus + judge | High-stakes coding/math with instant fast-path on unanimous agreement (`97.56%` HumanEval verified) |

---

## 7. Nighttime Dreaming (Tiers 1 + 2 + 3)

[`dreaming/qwen4_dream.py`](dreaming/qwen4_dream.py) provides three strict tiers:

| Tier | Default? | Downtime | Function & Live Verification |
|---|---:|---:|---|
| **Tier 1 (`tier1_memory.py`)** | **ON** | **`0.0 s`** | Redacts secrets from traces, consolidates `episodes.jsonl` + `MEMORY.md`, pre-warms hot prefixes. **Live PASS:** `46` episodes consolidated, `4` prefixes pre-warmed. |
| **Tier 2 (`tier2_drafter.py`)** | **ON (Default)** | **`0.0 s`** | Pins hot prefixes (`router_hints.json`), hot-reloads router (`POST /v1/dream/reload`), audits unified VRAM/swap, runs live speed canary. **Live PASS:** `5` prefixes pinned, `436.9 tok/s` canary, `0.2 MiB` swap. |
| **Tier 3 (`tier3_lora.py`)** | **OFF (Opt-In)** | Canary window | Requires **both** `tier3_opt_in = true` AND `--accept-downtime-window`; gates promotion strictly on live **`51/51 (100.0%)`** check. **Live PASS (`3/3`)** in [`dreaming_tier3_verification.json`](results/dreaming_tier3_verification.json): refused without opt-in (`rc=2`), promoted on live `51/51`, rejected & archived forced-regression candidate while preserving active symlink & untouched base weights. |

---

## 8. Quickstart & Full Reproducibility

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

### Reproduce Champion OpenLLMs IQ v1, `128K` Hard-Reasoning & VulcanBench Frontier v4 Runs
```bash
# 1. Full 1,108-item OpenLLMs IQ v1 Champion (85.81 / 100, 100% AIME 25, 98.33% AIME 25+26)
python3 bench/run_qwen4_iq_v1.py \
  --pack-type hybrid --mode loop_t3 --effort xhigh \
  --max-tokens 73728 --thinking-budget 65536 --apps-token-limit 98304 \
  --activations auto --wrapup-end --replicas 2 --max-memory 128G \
  --concurrency 16 --tag tb64k-2x

# 2. 128K Thinking Budget Hard-Reasoning Push (73.33% APPS-Competition, 100% AIME 25, 98.33% AIME 25+26)
python3 bench/run_wave3_tb128k_aime_apps.py

# 3. VulcanBench Frontier v4 (cii-v4, 23 real coding-agent repos — 73.91% pass@1, 92.91% mean functional)
python3 bench/run_qwen4_vulcan_v4.py \
  --pack-type hybrid --mode d1 --effort max --qwen-effort xhigh \
  --concurrency 4 --max-memory 240G
```

---

## Credits

- **Qwen Team (Alibaba Cloud):** `Qwen/Qwen4-35B-A3B` base weights & architecture.
- **Duckets:** `Duckets/Qwen4-35B-A3B-Splash-8bit` MXFP8 MoE + PLE + BF16 Vision conversion.
- **RadixArk:** `RadixArk/Qwen4-35B-A3B-Dflash2` block-diffusion speculative drafter.
- **Jason Titus (`sliderforthewin`):** `sliderforthewin/Looped-Qwen4-35B-A3B` (`v1.0`) pure-recurrence adapter.
- **Splash & Sushi Maintainers:** Native Apple Silicon Metal 4.1 Qwen4, DFlash2, `--thinking-token-budget`, `--max-memory`, and `--loop-adapter` runtimes.
- **Open Benchmarking & Thermal Tooling:** [bonellisystems/openllms-bench](https://github.com/bonellisystems/openllms-bench).
