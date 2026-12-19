# Milestone `V3-0` Report — External Quality Baseline (`C1`), Apples-to-Apples Speed (`kit_bench`), Step-0 Kernel Profile & `512K` Sizing (`Exp G`)

- **Date:** `2026-12-17`
- **Plan Reference:** [`../PLAN_A_V3.md`](../PLAN_A_V3.md) (`v3.0`, Milestone `V3-0` — zero code changes, zero builds)
- **Protected Baseline Tested:** `dsv41-tf-surgical:golden` (`sha256:1d1da3463a6759f08c46d1749a7b54d7d5247d1b502d00204a7119ea5a90564e` — identical on both Sparks, untouched)
- **Hosts:** `asus` (`gx10-3896`, Rank 0 Head, `100.73.4.119:18402`) + `msi` (`edgexpert-0b13`, Rank 1 Worker + Vision Sidecar `:18950`)
- **Raw Receipts Directory:** [`receipts/v3_0/`](receipts/v3_0/) (`28.8 KiB` total across 4 compact JSON receipts, `< 1 MiB` git budget)

---

## 1. Executive Summary & Exit-Gate Scorecard

| Gate / Deliverable | Exit Bar | Measured Silicon Result | Verdict | Receipt |
|---|---|---|:---:|---|
| **Task 1 — `C1` Standard Quality Suites vs Native `1214`** | No suite drops `> 1.0 pt` at `p < 0.05` (exact McNemar) | **All 6/6 metrics PASS** (`1,083/1,083` items, `0` errors, `0.0 MiB` swap growth):<br>• **HumanEval+ (`164`):** base `96.34%` (`p=0.625`), plus `90.24%` (`p=0.375`)<br>• **MBPP+ (`378`):** base **`93.39%`** (`+1.32 pp`, `p=0.332`), plus **`78.31%`** (`+0.79 pp`, `p=0.664`)<br>• **IFEval (`541`):** prompt strict **`89.83%`** (`+2.59 pp`, `p=0.0385`), prompt loose **`91.87%`** (`+2.22 pp`, `p=0.0730`) | **PASS** | `v3_0_c1_quality_suites_receipt.json` |
| **Task 2A — `kit_bench.py` Set `b` (9-rep Idle Medians)** | Exact `sha256:83a4fbeb...`, greedy, thinking off, `384 tok` | **`66.28` / `37.01` / `93.22` tok/s** (code / prose / structured; `identical_texts: true` `9/9` on all 3; `0` external requests)<br>Per-round: `4.27 tok / 64.2 ms` (code), `1.86 tok / 50.2 ms` (prose), `5.91 tok / 63.2 ms` (structured) | **PASS** | `v3_0_kit_bench_and_repeat_cache_receipt.json` |
| **Task 2B — Repeat-Question Prefix Cache Baseline** | Single-user `[doc + Q1]` → `[doc + Q2]` at `32K` & `128K` | **Confirmed `0.0%` cached** on `:golden` (`3/3` needles on every cold rung):<br>• Single-user `46.8K`: `cached=0` (`lost=46,592`), `20.26s` TTFT, `47.28 tok/s` real-doc decode<br>• Single-user `177.8K`: `cached=0` (`lost=177,664`), `81.58s` TTFT, `40.66 tok/s` real-doc decode<br>• Shared-system `46.9K`: `cached=0` (`lost=46,848`), `20.13s` TTFT (motivates `V3-1` `SESSION_MARKS=1`) | **PASS** | `v3_0_kit_bench_and_repeat_cache_receipt.json` |
| **Task 3 — Step-0 Nsight Systems Kernel Breakdown** | Exact ms denominator for target `lm_head`, `DSpark` `lm_head`, `DSpark` experts, `hybridMoeDecode` | **Zero-residual (`0.000 ms` unclassified) CUDA-graph-node profile** (`M=1..6`, `W=3,5`):<br>• Target `BF16` `lm_head`: **`3.008 ms`** (`M=1`) / **`3.030 ms`** (`M=6`)<br>• `DSpark` `BF16` `lm_head`: **`3.019 ms`** (`W=3`) / **`3.030 ms`** (`W=5`) → **`6.05–6.06 ms/round` double head read confirmed!**<br>• `DSpark` 3L `MXFP4` experts: **`0.945 ms`** (`W=3`) / **`1.035 ms`** (`W=5`) (**key finding for `V3-2B`**)<br>• `hybridMoeDecode`: **`15.975 ms`** (`M=1`) → **`33.500 ms`** (`M=6`) | **PASS** | `v3_0_step0_kernel_profile_receipt.json` |
| **Task 4 — Experiment G (`1M` vs `512K` Sizing)** | `>= 1.0 GiB/rank` reclaimed, `0` regressions, `0.0 MiB` swap | **`CONTEXT=524288, POOL_TOKENS=786432` RECLAIMS `+1.653 GiB` (`asus`) / `+1.712 GiB` (`msi`) post-boot** (`+1.608 / +1.630 GiB` post-`240K` cold prompt), **`0`** new AOT cubins, **no `rope.bin` rebuild**, `0.0 MiB` swap growth, `3/3` needles, `2,097 vs 2,099 tok/s` prefill → **RECOMMEND ADOPT** | **PASS (ADOPT)** | `v3_0_exp_g_512k_sizing_receipt.json` |

---

## 2. Task 1 — Experiment `C1`: Standard Quality Suites vs Native `1214`

### 2.1 Protocol & Prompt-Template Caveat
- **Target server:** Live `dsv41-tf-surgical:golden` (`http://100.73.4.119:18402/v1`, `EXPERT_TOPP=1.0`, lossless `MXFP8` spine + lossless `BF16` head + Stage-B Water-Fill routed experts).
- **Sampling settings:** `temperature=0.0`, `chat_template_kwargs={"enable_thinking": false}`, `max_tokens=2048`, concurrency `c=3` (left 1 of `PARALLEL=4` slots free during a brief concurrent workstation session; greedy `T=0` output is invariant to concurrency).
- **Total run:** `1,083 / 1,083` items, `456,758` completion tokens, `0` generation errors, wall time `5,653.9s` (`94.2 min`).
- **Unified-RAM Zero-Swap Verification:** `asus` `MemAvailable` `6.677 → 6.259 GiB`, `SwapUsed` `60.70 → 60.28 MiB` (**`0.0 MiB` growth**); `msi` `MemAvailable` `5.609 → 5.463 GiB`, `SwapUsed` `66.21 → 65.80 MiB` (**`0.0 MiB` growth**).
- **Prompt-Template Caveat (explicitly recorded per `PLAN_A_V3.md`):** `sudoingx`'s client script (`evals.py`) is not published in `sudoingx/dgx-spark-deepseek-v41`. Our harness used EvalPlus's canonical OpenAI chat prompt (`"Please provide a self-contained Python script that solves the following problem in a markdown code block:\n```python\n<task_prompt>\n```"`) + `evalplus.sanitize.sanitize` + `evalplus.evaluate` for `HumanEval+` and `MBPP+`, and verbatim prompts + Google Research's official `instruction_following_eval` verifier (`strict` & `loose`) for `IFEval`. Differences in chat prompt wrapper vs `sudoingx`'s OpenRouter native client may introduce minor per-item pairing variance (e.g., slightly higher mean tokens on `HumanEval+`: `523.4` vs `485.8`, `4` vs `2` truncations).

### 2.2 Paired McNemar Results vs Native `1214` (and Published 2-Spark Packs)

| Suite / Metric (`n`) | Native `1214` (OpenRouter FP8) | **`TF-Surgical :golden` (Ours)** | `Δ` vs Native | Discordant (`Nat+/Ours-` vs `Nat-/Ours+`) | Exact McNemar `p` | `sudoingx 2.8bpw` (`p`) | `Mia-AiLab 2.9bpw` pruning off (`p`) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| **HumanEval+ (`164`), base** | `97.56%` | **`96.34%`** | `-1.22 pp` | `3` vs `1` | `0.625` | `96.95%` (`1.000`) | `96.95%` (`1.000`) | **PASS** |
| **HumanEval+ (`164`), plus** | `92.07%` | **`90.24%`** | `-1.83 pp` | `4` vs `1` | `0.375` | `91.46%` (`1.000`) | `90.85%` (`0.625`) | **PASS** |
| **MBPP+ (`378`), base** | `92.06%` | **`93.39%`** | **`+1.32 pp`** | `6` vs `11` | `0.332` | `92.06%` (`1.000`) | `89.68%` (`0.035` FAIL) | **PASS** |
| **MBPP+ (`378`), plus** | `77.51%` | **`78.31%`** | **`+0.79 pp`** | `9` vs `12` | `0.664` | `76.98%` (`0.832`) | `76.19%` (`0.332`) | **PASS** |
| **IFEval (`541`), prompt strict** | `87.25%` | **`89.83%`** | **`+2.59 pp`** | `13` vs `27` | `0.0385`* | `87.62%` (`0.871`) | `88.35%` (`0.392`) | **PASS** |
| **IFEval (`541`), prompt loose** | `89.65%` | **`91.87%`** | **`+2.22 pp`** | `13` vs `25` | `0.0730` | `90.02%` (`0.868`) | `90.57%` (`0.487`) | **PASS** |
| **IFEval (`541`), inst strict / loose** | `—` | **`93.05%` / `94.36%`** | `—` | `—` | `—` | `91.61%` / `—` | `—` | **INFO** |
| **Truncated at `2,048` tok** (HE / MBPP / IFEval) | `—` | `4` / `6` / `9` | `—` | mean tok: `523.4` / `449.7` / `371.5` | `—` | `2` / `4` / `5` | `1` / `5` / `4` | **INFO** |

*\*`IFEval` prompt strict `p = 0.0385` is statistically significant in our **favor** (`+2.59 pp`, `27` items passed by `:golden` where native failed vs `13` reversed). On `MBPP+` (`378` items), `:golden` outperforms native `1214`, `sudoingx 2.8bpw`, and `Mia-AiLab 2.9bpw` (whose unpruned run dropped significantly on MBPP+ base at `p=0.035`).*

---

## 3. Task 2 — Apples-to-Apples Speed (`kit_bench` Set `b`) & Repeat-Question Cache Baseline

### 3.1 `kit_bench.py` Set `b` (`384 tok`, `9` reps, 64-tok warmup, greedy, thinking off, idle server)
- **Client verified:** `kit_bench.py` SHA-256 `83a4fbeb987032f906cf00d3f6c9dd2fad47dd675e75dd498c4c4188d63a6c0d` (exact byte-match to `sudoingx` & `bertholomus`).
- **Idle verification:** `EXTERNAL_THINKING_REQS=0` across the entire 3m12s window (`12:36:55Z–12:40:07Z`).

| Prompt (`384 tok`) | **`TF-Surgical :golden` Median (Range)** | `identical_texts` (`9/9`) | Rounds | `α` (Acc/Draft) | `tok/round` | `ms/round` | `MiaAI exact` (lossy spine/head) | `sudoingx v2.1` (lossy K5 spine/head) |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|
| **Code** | **`66.28 tok/s`** (`55.47*`, `65.97–66.55`) | **`true`** (`58c4d5028720`) | `90` | `82.1%` (`293/357`) | `4.27` | `64.2 ms` | `80.1 tok/s` | `100.5 tok/s` |
| **Prose** | **`37.01 tok/s`** (`36.61–37.17`) | **`true`** (`e965c3d92eba`) | `206` | `50.9%` (`177/348`) | `1.86` | `50.2 ms` | `50.8 tok/s` | `54.3 tok/s` |
| **Structured** | **`93.22 tok/s`** (`92.51–93.74`) | **`true`** (`83178f830b95`) | `65` | `100.0%` (`318/318`) | `5.91` | `63.2 ms` | `131.2 tok/s` | `142.9 tok/s` |

*\*Code rep 1 took `116` rounds (`55.47 tok/s`), while reps 2–9 stabilized tightly at `90` rounds (`65.97–66.55 tok/s`) with 100% bit-identical SHA-256 (`58c4d5028720`). Note that `:golden` achieves the exact same `5.91 tok/round` on structured and `4.27` on code as `MiaAI`/`sudoingx` — the entire gap is pure **milliseconds per round** (`63.2 ms` vs `45.0 ms` / `41.4 ms`), directly explained by Section 4 below.*

### 3.2 Repeat-Question Prefix Cache Baseline (Real Technical Documents, `FINDINGS #21`)

| Layout & Target Depth | Call | `prompt_tokens` | `cached_tokens` (`%`) | TTFT (`s`) | Cold Prefill (`tok/s`) | Real-Doc Decode (`tok/s`) | Needles | Server Cache Diagnostic |
|---|---|---:|---:|---:|---:|---:|:---:|---|
| **Single-user `[doc + Q1/Q2]` (`32K` target)** | Q1 cold | `46,777` | `0` (`0.0%`) | `20.36` | `2,297.7` | — | **`3/3`** | `cache=prompt_changed at=2 lost=2` |
| | Q2 repeat | `46,755` | **`0` (`0.0%`)** | **`20.26`** | — | `47.28` (`512 tok`) | — | **`cache=prompt_changed at=46592 lost=46592`** |
| **Single-user `[doc + Q1/Q2]` (`128K` target)** | Q1 cold | `177,845` | `0` (`0.0%`) | `81.68` | `2,177.3` | — | **`3/3`** | `cache=prompt_changed at=2 lost=2` |
| | Q2 repeat | `177,823` | **`0` (`0.0%`)** | **`81.58`** | — | `40.66` (`512 tok`) | — | **`cache=prompt_changed at=177664 lost=177664`** |
| **Shared-system (`system: doc`, `user: Q1/Q2`)** | Q1 cold | `46,903` | `0` (`0.0%`) | `20.28` | `2,313.3` | — | **`3/3`** | `cache=prompt_changed at=1 lost=1` |
| | Q2 repeat | `46,881` | **`0` (`0.0%`)** | **`20.13`** | — | `44.11` (`256 tok`) | — | **`cache=prompt_changed at=46848 lost=46848`** |

**Finding:** Confirms `sudoingx BENCHMARKS.md:158` on `:golden`. TensorFold's pre-v1.4.2 session cache saves only at end-of-turn (so multi-turn `[u1, a1, u2]` hits `99.91%` as in `S2-4`), while single-turn repeat-question requests lose the entire shared prefix (`lost=46,592` / `177,664` / `46,848`). This establishes the exact baseline for validating `V3-1`'s `0090–0093` `SESSION_MARKS=1` multi-mark snapshots.

---

## 4. Task 3 — Step-0 Profiling: Exact `lm_head`, `DSpark` & `hybridMoeDecode` Latency Breakdown

Captured on live Rank 0 (`asus`, NVIDIA GB10) via **Nsight Systems `2025.3.2` (`--trace=cuda --cuda-graph-trace=node`)** with production `TF_DSV41_GRAPHS=1`, `TF_DSV41_ROUND_GRAPH=1`, and `EXPERT_TOPP=1.0` (`144,940` individual CUDA graph kernel nodes across `64` target verify passes + `62` `DSpark` draft passes; **`0.000 ms` unclassified**).

### 4.1 Target Verify Pass (`40` Layers + Target `BF16` `lm_head`, Median `ms`)

| Component | `M=1` (`n=4`) | `M=2` (`n=11`, prose) | `M=3` (`n=21`, prose) | `M=4` (`n=9`, prose) | `M=6` (`n=19`, struct) | Notes / Target for `V3-2` & `V3-3` |
|---|---:|---:|---:|---:|---:|---|
| **Target `BF16` `lm_head`** (`tf_dsv41_rel_bf16`, `0.617 GiB`) | **`3.008`** | **`3.014`** | **`3.021`** | **`3.026`** | **`3.030`** | **`V3-2C` `CertHead` target (`~1.4–1.5 ms` save, `0 ULP`)** |
| **Lossless `MXFP8` Dense Spine** (`wq_a/b`, `wkv_a`, `wo_a/b`) | `13.999` | `14.547` | `14.235` | `14.243` | `14.380` | Constant `~14.3 ms` across `M=1..6` |
| **`hybridMoeDecode` Total (`40` layers)** | **`15.975`** | **`18.568`** | **`22.183`** | **`26.934`** | **`33.500`** | Dominates per-row slope (`+3.5 ms/row`) |
| ↳ `MXFP4` Hot Routed (`rel_gateup` + `rel_down`) | `5.058` | `3.012` | `3.010` | `5.082` | `11.751` | Structured hits Hot tier heavily (`11.75 ms`) |
| ↳ `MUL1` Warm/Cold (`x3ld_epi_gu` + `x3ld_epi_dn`) | `5.834` | `10.525` | `13.538` | `16.000` | `15.438` | `gu/dn` split at `M=6`: `9.851 / 5.557 ms`; prose bottleneck |
| ↳ `MXFP8` Shared Experts (`w1/w3/w2` + `swiglu` + `combine`) | `3.310` | `3.059` | `3.084` | `3.340` | `3.879` | Included in `S2`'s `18.7 ms` spine estimate (`14.3+3.3=17.6`) |
| ↳ MoE Router (`dsv41_rg::narrow_kernel`) | `1.125` | `1.265` | `1.724` | `1.761` | `1.812` | `40` layers |
| ↳ MoE Glue (`mul1_remap`, `hybrid_add`, `rot`, `group`, `actq`) | `0.648` | `0.675` | `0.678` | `0.719` | `0.744` | `mul1_remap + hybrid_add` alone = **`~0.15 ms`** (`40×3.8 us`) |
| **Attention / MLA / Indexer / KV Store** | `0.963` | `1.573` | `2.305` | `2.306` | `2.330` | Short-context (`~100–200` tok) |
| **RoCEv2 All-Reduce (`tp_roce`)** | `1.671` | `2.113` | `2.081` | `2.305` | `3.854` | Dual-HCA GID 3 fast-path |
| **`mHC` Residual (`proj_coef` + `boundary`)** | `1.950` | `1.945` | `1.995` | `2.016` | `2.321` | Partly overlapped across side streams |
| **Engram + `BF16` Dense + Post-Head Sampling / Embed** | `1.069` | `0.554` | `0.572` | `0.548` | `0.568` | Post-head topk/pick/accept = `0.091–0.095 ms` |
| **Sum of Compute Kernels (`ms`)** | `38.854` | `42.358` | `46.694` | `51.424` | `59.891` | Overlapped L2PF side stream (`~12.0 ms`) excluded |
| **True Wall-Clock GPU Span (`ms`, median)** | **`38.714`** | **`41.143`** | **`45.284`** | **`50.406`** | **`57.520`** | Matches `calib` (`36.85 / 42.48 / 51.24 / 57.43 ms`) |

### 4.2 `DSpark` 3-Layer Draft Pass (`W=3` Narrow & `W=5` Wide, Median `ms`)

| Component | `DSpark W=3` (`n=41`) | `DSpark W=5` (`n=21`) | Share of `W=5` | Implication for `V3-2` |
|---|---:|---:|---:|---|
| **`DSpark` `BF16` `lm_head`** (`tf_dsv41_rel_bf16`, `0.617 GiB`) | **`3.019 ms`** | **`3.030 ms`** | **`43.4%`** | **`V3-2A` Rank-256 SVD Drafter Head saves `~2.80–2.85 ms/round`!** |
| **`DSpark` 3L `MXFP4` Routed Experts** (`rel_gateup` + `rel_down`) | **`0.945 ms`** | **`1.035 ms`** | `14.8%` | **CRITICAL:** `4.25b → 3.0b` ceiling is only **`~0.28–0.31 ms`** (`< 0.5 ms` kill-gate!) |
| **`DSpark` 3L `MXFP8` Dense** (`wq_a/b`, `wkv_a`, `wo_a/b`) | **`0.938 ms`** | **`0.940 ms`** | `13.5%` | Keep lossless `MXFP8` (per `FINDINGS #17`) |
| **`DSpark` 3L `MXFP8` Shared Experts** | `0.289 ms` | `0.289 ms` | `4.1%` | Combined 3L `MXFP8` dense+shared = `1.225 / 1.227 ms` |
| **`FP8` Markov `W2`** (`dsv41_ds_markov_anchor_scores`) | **`0.162 ms`** | **`0.162 ms`** | `2.3%` | Already fast (`162 us`) |
| **Device Draft Chain Search** (`dsv41_draft_chain_search`, `Grd=(1,1,1)`) | **`0.279 ms`** | **`0.536 ms`** | **`7.7%`** | **NEW FINDING:** Single-CTA search takes `0.54 ms` at `W=5`! |
| **Router + Attn + `mHC` + RoCE + Cands/Glue** | `0.550 ms` | `0.657 ms` | `9.4%` | `router 0.09–0.13`, `attn 0.11`, `mhc 0.15`, `roce 0.11–0.14` |
| **Sum of Compute Kernels (`ms`)** | `6.182 ms` | `6.649 ms` | — | Overlapped L2PF side stream (`1.40–1.42 ms`) excluded |
| **True Wall-Clock GPU Span (`ms`, median)** | **`6.289 ms`** | **`6.987 ms`** | `100%` | Matches `calib` (`6.315–6.788 ms` `W3`, `7.065 ms` `W5`) |

### 4.3 Critical Silicon-Driven Engineering Insights for `V3-2` and `V3-3`
1. **Double `BF16` `lm_head` mystery resolved:** Target `lm_head` is **`3.01–3.03 ms`** (`0.617 GiB/rank`, `~218 GB/s`) and `DSpark` `lm_head` is **`3.02–3.03 ms`** (`0.617 GiB/rank`), summing to **`6.03–6.06 ms/round`**.
   - **`V3-2A` (Rank-256 Int8 SVD Drafter Head)** directly removes `~2.80–2.85 ms/round` (`3.03 → ~0.18 ms`) with zero target quality risk.
   - **`V3-2C` (`CertHead` INT8 Certified Target LM Head)** attacks `3.03 ms` (`~1.4–1.5 ms/round` saved, `~48%` of target head cost), cleanly clearing both `>= 40%` (`>= 1.21 ms`) and `>= 1.0 ms` gates with `0 ULP` greedy exactness.
   - Combined `V3-2A + V3-2C` alone saves **`~4.2–4.4 ms/round`** (zero quality change!).
2. **Pre-Flight Warning on `V3-2B` (3-bit `MUL1` `DSpark` Experts):** Because `release_experts.cu` `MXFP4` already runs all 3 `DSpark` layers in just **`0.945 ms` (`W=3`) / `1.035 ms` (`W=5`)**, dropping `4.25b → 3.0b` (`-29.4%` weight bytes) cannot physically save more than **`~0.28–0.31 ms/round`** — falling below `V3-2B`'s `0.5 ms` kill-gate (`PLAN_A_V3.md:130`). Moreover, its secondary memory benefit (`~1.0 GiB/rank`) is already superseded by Experiment G (`+1.65 / +1.71 GiB/rank` free). **Recommendation:** Skip `V3-2B` (or demote to optional) during `V3-2` review and focus on `V3-2A` + `V3-2C` + auditing `dsv41_draft_chain_search` (`0.536 ms` single-CTA kernel!).
3. **Pre-Flight Insight on `V3-3` (`0079` MoE Launch Cleanup vs Siblings):** Inside production CUDA graphs, `mul1_remap` (`~2.1 us × 40 = 0.084 ms`) + `hybrid_add` (`~1.7 us × 40 = 0.068 ms`) total only **`~0.15 ms`** (all MoE glue combined is `0.65–0.74 ms`), matching `sudoingx FINDINGS #28`. The true `M=2..4` prose bottleneck is **`MUL1` routed expert reads (`10.53 → 16.00 ms`)** — reinforcing that **`V3-3` Experiment B (Sibling Drafts sharing experts across rows)** and **L2 cache hints / `UE8M0` scale LUT** are the real high-leverage levers.

---

## 5. Task 4 — Experiment `G`: `512K` Context Sizing Two-Boot Comparison

### 5.1 Pre-Boot Memory Fragmentation Hygiene (`FINDINGS #24`)
Both Sparks had `~80–86 GiB` of contiguous `2–16 MiB` blocks prior to both boots:
- **Pre-Boot 1 (`1M`):** `asus` Normal orders `9..12` = `[7183, 5575, 3112, 1489]` (`86.0 GiB` in `>= 2 MiB` blocks); `msi` = `[10443, 6081, 2484, 1071]` (`80.2 GiB`).
- **Pre-Boot 2 (`512K`):** `asus` Normal orders `9..12` = `[7031, 5374, 3103, 1490]` (`84.8 GiB`); `msi` = `[10028, 6233, 2557, 1125]` (`80.9 GiB`).
- **AOT & Asset Check (`512K`):** `tf-dsv41-assets aot-needs` for `CONTEXT=524288, POOL_TOKENS=786432` requires `133` Triton variants — a strict subset of `1M`'s `139` variants (**`0` new cubins required**). Existing `rope.bin` works unmodified; TensorFold automatically sized the KV pool (`2.62 → 1.31 GiB/rank`) and context-dependent runtime buffers.

### 5.2 Two-Boot Silicon Comparison (`240K` Cold Real-Document Prompt, `cached=0`, `2s` Dual-Node Polling)

| Metric | Boot 1: `1M` (`1048576 / 1572864`) | Boot 2: `512K` (`524288 / 786432`) | Delta (`512K - 1M`) |
|---|---:|---:|---:|
| **Boot Time (API Ready)** | `49s` (`57.9s` script wall) | **`47s`** (`54.9s` script wall) | `-2.0s` |
| **Engine KV Pool / Rank** | `2.62 GiB` (`1,572,864 tok`) | **`1.31 GiB`** (`786,432 tok`) | **`-1.31 GiB/rank`** |
| **Post-Boot `MemAvailable` (`asus` / `msi`)** | `9.407` / `9.107 GiB` | **`11.060` / `10.819 GiB`** | **`+1.653` / `+1.712 GiB`** |
| **Engine Worst Serving Point (`asus` / `msi`)** | `7.19` / `7.35 GiB` | **`8.78` / `9.03 GiB`** | **`+1.59` / `+1.68 GiB`** |
| **Cold `240K` Prompt Tokens (`cached_tokens`)** | `240,540` (`0`) | `240,101` (`0`) | `—` |
| **Cold `240K` TTFT / Prefill Speed** | `114.60s` / `2,098.9 tok/s` | **`114.52s` / `2,096.7 tok/s`** | `0.1%` (identical) |
| **Needle Retrieval (`10% / 50% / 90%`)** | **`3 / 3`** | **`3 / 3`** | `0` regressions |
| **Min `MemAvailable` During `240K` (`asus` / `msi`)** | `8.718` / `8.381 GiB` | **`10.334` / `10.003 GiB`** | **`+1.616` / `+1.623 GiB`** |
| **Post-`240K` `MemAvailable` (`asus` / `msi`)** | `8.699` / `8.581 GiB` | **`10.307` / `10.211 GiB`** | **`+1.608` / `+1.630 GiB`** |
| **Swap Growth (`asus` / `msi`)** | **`0.0` / `0.0 MiB`** | **`0.0` / `0.0 MiB`** | **`0.0 MiB`** |

**Decision on `CONTEXT=524288, POOL_TOKENS=786432`:** **STRONGLY RECOMMEND ADOPTING** in `V3-1`/`V3-5`. It exceeds the `>= 1.0 GiB/rank` gate by `+65%` (`+1.65 / +1.71 GiB/rank` reclaimed), pushes post-`240K` `MemAvailable` above **`10.2 GiB`** on both Sparks (giving ample headroom for `V3-2C` `CertHead`'s `+0.31 GiB/rank` + `V3-2A` SVD's `+0.02 GiB/rank` + `dsv41-tf-vision`), needs zero asset/AOT rebuilds, and shows zero speed or accuracy regression.

---

## 6. Post-`V3-0` Live Cluster State & Review Questions Before `V3-1`

- **Restored Production State:** Live `dsv41-tf-surgical:golden` restored cleanly via `scripts/launch_tf_tp2.sh start` (`CONTEXT=1048576, POOL_TOKENS=1572864`, zero code or config edits made in `V3-0`). Verified `200 OK` on `http://100.73.4.119:18402/v1/models`, `asus` `MemAvailable = 9.24 GiB`, `msi` `MemAvailable = 9.32 GiB`, `0.0 MiB` swap growth.
- **Decisions for Silicon Review before advancing to `V3-1`:**
  1. **Approve `V3-0` exit gate** and authorize starting **`V3-1` (MiaAI-Lab `0077..0093` v1.4.2 upstream rebase on `msi` first)**.
  2. **Confirm adopting `CONTEXT=524288, POOL_TOKENS=786432`** (`+1.65 / +1.71 GiB/rank` UMA margin) as the new default starting in `V3-1`/`V3-5`.
  3. **Confirm scope refinement for `V3-2` based on Step-0 silicon proof:** prioritize **`V3-2A` (Rank-256 SVD Drafter Head, `~2.8 ms/round`)** + **`V3-2C` (`CertHead`, `~1.5 ms/round`)**, and **skip `V3-2B` (3-bit `MUL1` `DSpark` experts)** whose entire `MXFP4` budget is only `0.95–1.04 ms` (`<= 0.31 ms` theoretical saving, below its `0.5 ms` kill-gate).
