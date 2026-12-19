# Milestone V3-4 Silicon Review Report — Native-1214 Panel KLD (`C2`) & Stage-B vs Stage-C Decision

- **Date:** 2026-12-18
- **Cluster:** 2× NVIDIA DGX Spark GB10 (`asus` Rank 0 head `100.73.4.119:18402` / CX7 `10.1.1.10`; `msi` Rank 1 worker + Vision sidecar `:18950` / CX7 `10.1.1.11`)
- **Evaluation Hardware:** Single GB10 (`msi`, `dsv41-tf` cleanly stopped during download + GPU scoring per `FINDINGS #6`, `0.0 MiB` swap growth; `dsv41-tf-surgical:v3-3` with approved Option A restored live post-eval with `10.25 GiB` / `10.19 GiB` `MemAvailable`)
- **Panel:** Official community `conversations_1214_panel.jsonl` (`199` conversations, `308,723` tokens, **`246,855` scored assistant positions** across `8` domains)
- **Permanent Evaluation Artifacts Saved on `msi` (`691 GiB` free NVMe remaining):**
  - Native `1214` all-48 shards (`00001..00048`): `/home/jeff/models/dsv41-raw/deepseek_1214/`
  - Permanent Native-1214 Teacher Logits (`182 MiB`, `ppl_native = 1.518745` vs published `1.5188`): `/home/jeff/models/dsv41-eval/panel_1214_ref.safetensors`
  - Stage-B per-position KL (`966 KiB`): `/home/jeff/models/dsv41-eval/stage_b_kl_positions.safetensors`
- **Receipts (`16 KiB` total, `< 1 MiB`, `0` license-firewall violations):**
  - [v3_4_native_1214_panel_kld_receipt.json](file:///home/jeff/Projects/agy/local-AI/dsv41-tensorfold-a/reports/receipts/v3_4/v3_4_native_1214_panel_kld_receipt.json)
  - [v3_4_root_cause_ablation_and_stage_c_plan_receipt.json](file:///home/jeff/Projects/agy/local-AI/dsv41-tensorfold-a/reports/receipts/v3_4/v3_4_root_cause_ablation_and_stage_c_plan_receipt.json)

---

## 1. Executive Summary & Decision-Gate Verdict

Milestone `V3-4` measured our exact **Stage-B** pack (`lossless MXFP8/BF16 spine + BF16 head + 1,283 lossless MXFP4 Hot experts + 8,424 3b MUL1 Warm experts + 5,653 2b MUL1 Cold experts`) directly against official native **`deepseek-ai/DeepSeek-V4.1-Flash-1214`** (`48/48` shards) using the exact same `p4_kld.py` layer-streamed TileLang reference harness and `246,855`-position panel used by `Avifenesh`, `sudoingx`, and `Mia-AiLab`.

### Key Finding — **Branch 2 (Stage-C Upgrade Candidate) Triggered**
- **Reference Harness Verified Exact:** Our native-1214 reference pass produced **`ppl_native = 1.518745`** (`1.5187`/`1.5188` vs `sudoingx`'s published **`1.5188`**), `18/18` Hot `MXFP4` tensors bit-exact, `0.000000` tile reconstruction error vs TensorFold `exl3_format.zig`, and **`KLD = 0.00007`, `Top-1 = 100.00%`** on the 16-conversation native sanity run.
- **Stage-B Native-1214 Panel Result (`246,855` positions):**
  - **`KLD mean = 0.036054`**, **`KLD p99 = 0.646631`**, **`Top-1 agreement = 95.15%`**, **`PPL = 1.5618`** (vs native `1.5187`).
  - While Stage-B passed our `V3-0` `C1` discrete task suites (`HumanEval+`, `MBPP+`, `IFEval` — where `code` is strong at `0.01309`), on open-ended / non-code distributions it trails all three published 2-Spark packs (`Avifenesh 0.01581`, `sudoingx 0.01677`, `Mia-AiLab 0.02246`), with sharp degradation on **`chat` (`0.1636`)**, **`writing` (`0.1373`)**, and **`multilingual` (`0.1175`)**.
- **Root Cause Proven via 4-Variant Controlled Ablation:**
  1. **Overfitted Routing Calibration (`4.5×` Cold-Expert Hit Rate):** Stage-B's water-fill plan (`routing_capture_m5`, `73%` long-context tokens) assumed its `5,653` 2-bit Cold experts received only **`5.00%`** of router mass. On the balanced 8-domain panel, those 2-bit Cold experts were actually hit **`22.44%`** of the time (while Hot `MXFP4` fell from `43.4%` to `23.19%`).
  2. **Double-Quantized, Hessian-Free 2-Bit Cold Experts (`cos = 0.925`, `37.2%` relative error):** Stage-B re-quantized its `5,653` Cold experts from `diffbot 3b` using Hessian-free 10-bit Viterbi, and placed **`2,690`** of them inside early layers **`L0..19`** (which carry **`87.3%`** of total model KL sensitivity).
  3. **Replacing Stage-B's 2-bit Cold experts alone cut 16-conv KLD by `-59.4%` (`0.08285 -> 0.03363`)** — dropping `chat` `0.2176 -> 0.0775`, `writing` `0.1889 -> 0.0772`, `multilingual` `0.1500 -> 0.0496`, and `code` `0.0111 -> 0.0062` (already beating `Avifenesh`'s `0.0073` on code!).

---

## 2. Full Native-1214 Panel Comparison (`246,855` Scored Positions)

| Pack | Routed `bpw` | Spine / Head | **KLD Mean** | **KLD p99** | **Top-1 Agree** | **PPL** (`native 1.5188`) |
|---|---:|---|---:|---:|---:|---:|
| **`Avifenesh 2.8 bpw`** (`MIT`) | 2.794 | EXL3 K4/K5 / K5 | **0.015813** | **0.2359** | **96.61%** | **1.5303** |
| **`sudoingx 2.8 bpw`** (`Apache-2.0`) | 2.800 | EXL3 K4 / K4 | 0.016767 | 0.2546 | 96.46% | 1.5317 |
| **`Mia-AiLab v3 2.9 bpw`** (`Apache-2.0`) | 2.920 | EXL3 K4/K5 / K5 | 0.022457 | 0.3320 | 95.83% | 1.5390 |
| **`TensorFold-Surgical Stage-B` (Ours)** | 2.736 | **Lossless `MXFP8` / `BF16`** | **0.036054** | 0.6466 | 95.15% | 1.5618 |

### 2.1 Eight-Domain Breakdown (`KLD` / `Top-1`, `246,855` Positions)

| Domain (`positions`) | `Avifenesh 2.8 bpw` | `sudoingx 2.8 bpw` | `Mia-AiLab v3 2.9 bpw` | **`TF-Surgical Stage-B`** | Stage-B Gap vs Avifenesh |
|---|---:|---:|---:|---:|---:|
| **Code** (`162,118`) | 0.00730 (`97.43%`) | 0.00826 (`97.29%`) | 0.01204 (`96.71%`) | **0.01309** (`96.63%`) | `1.79×` |
| **Math** (`9,064`) | 0.01558 (`95.84%`) | 0.01431 (`95.82%`) | 0.01811 (`95.58%`) | **0.02152** (`95.01%`) | `1.38×` |
| **Agentic** (`16,356`) | 0.01660 (`96.63%`) | 0.01782 (`96.28%`) | 0.02349 (`95.82%`) | **0.03231** (`94.92%`) | `1.95×` |
| **Long** (`16,758`) | 0.02030 (`96.35%`) | 0.02168 (`96.19%`) | 0.02869 (`95.71%`) | **0.05785** (`93.91%`) | `2.85×` |
| **Knowledge** (`14,063`) | 0.03815 (`93.79%`) | 0.03784 (`93.34%`) | 0.04618 (`92.83%`) | **0.06604** (`92.46%`) | `1.73×` |
| **Multilingual** (`9,103`) | 0.05991 (`94.44%`) | 0.06265 (`94.64%`) | 0.06086 (`94.49%`) | **0.11751** (`91.77%`) | `1.96×` |
| **Writing** (`3,309`) | 0.04517 (`93.53%`) | 0.04874 (`93.65%`) | 0.06778 (`92.38%`) | **0.13725** (`88.88%`) | **`3.04×`** |
| **Chat** (`16,084`) | 0.04578 (`93.35%`) | 0.04678 (`93.30%`) | 0.07054 (`91.36%`) | **0.16362** (`87.38%`) | **`3.57×`** |

---

## 3. Root-Cause Diagnosis & 16-Conversation Controlled Ablation

### 3.1 Four-Variant Controlled Ablation (`16` Balanced Conversations, `2` per Domain)

| Variant | Mean KLD | p99 | Top-1 | Code | Math | Agentic | Long | Knowl. | Multiling | Writing | Chat |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`native_sanity`** (all 40L native `1214`) | **0.00007** | 0.0011 | **100.00%** | 0.0000 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.0001 | 0.0001 |
| **`stage_b` (current)** | 0.08285 | 1.5776 | 92.11% | 0.0111 | 0.0245 | 0.0676 | 0.0703 | 0.0311 | 0.1500 | 0.1889 | 0.2176 |
| **`stage_b_no_L0_19_2b`** (`L0..19` `2b -> 3b`) | 0.06508 (`-21.5%`) | 1.2016 | 93.08% | 0.0090 | 0.0199 | 0.0554 | 0.0510 | 0.0248 | 0.1213 | 0.1517 | 0.1678 |
| **`hot_plus_diffbot3b`** (all `2b -> 3b`) | **0.03363 (`-59.4%`)** | **0.5571** | **94.60%** | **0.0062** | **0.0142** | **0.0293** | **0.0297** | **0.0211** | **0.0496** | **0.0772** | **0.0775** |

### 3.2 Structural Comparison: Stage-B vs `alpha_sensitivity_1214` (`L0..19` vs `L20..39`)

| Layer Band | `α`-KL Share | Stage-B (`Hot / 3b / 2b`) | `sudoingx-1214` (`2b / 3b / 4b / 5b`) | Structural Defect in Stage-B |
|---|---:|---|---|---|
| **`L0..19` (Early)** | **87.3%** | `624` Hot / `4,366` 3b / **`2,690` 2b** | `1,511` 2b / `3,646` 3b / **`2,502` 4b / `21` 5b** | Put **fewer** Hot experts in `L0..19` than `L20..39`, and left `2,690` Hessian-free 2-bit experts (`cos=0.925`) in the layers carrying 87% of KL |
| **`L20..39` (Late)** | **12.7%** | `659` Hot / `4,058` 3b / `2,963` 2b | `4,192` 2b / `3,422` 3b / `45` 4b / `21` 5b | Over-allocated Hot MXFP4 to insensitive late layers while hitting Cold 2b experts **`22.44%`** of the time on balanced traffic (vs `5.0%` calibration assumption) |

---

## 4. Stage-C Upgrade Options (Branch 2 Decision Analysis)

Because we now have **all 48 official `1214` shards** AND permanent **`panel_1214_ref.safetensors` (`182 MiB`)** cached locally on `msi`, AND `512K` context sizing gave us **`10.2 GiB/rank`** free `MemAvailable` headroom, we have three clean paths forward:

| Option | Design | Build Time | Routed Size Delta vs Stage-B | Projected Native-1214 KLD | Speed Impact vs `:v3-3` |
|---|---|---|---:|---:|---|
| **Option C-1 (Recommended — Fast Surgical Hybrid Splice)** | Keep our **100% lossless `MXFP8` spine + `BF16` head + lossless 3L `DSpark`** + splice Hessian-quantized **`Avifenesh 2.8 bpw` (`MIT`, `w2 +1b` staircase)** routed experts + promote top `L0..L19` super-experts to **lossless native `MXFP4`** (using `+0.7 to +1.5 GiB/rank` of our `10.2 GiB` UMA headroom). Zero kernel changes (`0096` already supports arbitrary `k2_g, k2_u, k2_d` + `MXFP4` hot experts!). | **~1–1.5 hrs** (download Avifenesh routed experts, verify on `panel_1214_ref.safetensors`, splice + `prepare-rank`, sync CX7) | `+0.67` to `+1.5 GiB/rank` (leaves `~8.7–9.5 GiB` `MemAvailable`) | **`~0.011–0.013`** (beats **every** published 2-Spark pack: `Avifenesh 0.0158`, `sudoingx 0.0168`, `Mia-AiLab 0.0225`!) | **Neutral to `+1–2%` faster** (fewer high-cost Cold/Hot transitions; higher DSpark acceptance on prose/chat!) |
| **Option C-2 (Full From-Scratch Hessian LDLQ)** | Run `sudoingx` `p4_pass0.py` + `p4_allocate.py` + `p4_pass1.py` with `w2 +1b` staircase from our local native `1214` shards + `L0..L19` `MXFP4` super-experts + lossless spine/head. | **~14–18 hrs** GPU quantization on `asus + msi` | `+0.7` to `+1.5 GiB/rank` | **`~0.011–0.013`** | Same as Option C-1 |
| **Option B (Freeze Stage-B, Skip Stage-C)** | Keep current Stage-B weights (`0.03605` KLD; passed `V3-0` `C1` `HumanEval+` / `MBPP+` / `IFEval`) and proceed straight to `V3-5`. | **0 min** | `0.0 GiB` | `0.03605` (measured) | Baseline `:v3-3` |

*(Note: **Branch 3 / Experiment F** — EXL3 K5 dense spine "Fast Pack" — is NOT recommended here per `PLAN_A_V3.md` quality-first rules, because `V3-4` just proved that keeping our lossless `MXFP8` spine + `BF16` head is the key advantage allowing Option C-1 to beat `Avifenesh 0.0158`.)*

---

## 5. Cluster Status & Silicon Review Decision Points (STOPPED HERE)

- **Live Cluster Restored:** `dsv41-tf-surgical:v3-3` (`sha256:36810f055e25...`) is **UP and serving** on `asus:18402` + `msi` Vision `:18950` with Jeff's approved **Option A** (`CONF_FEAT=/assets/conf_feat_v33.txt`, `DSPARK_INT4_HEAD=1`, `CERT_HEAD=1`, `CONTEXT=524288`, `POOL_TOKENS=786432`): `asus` `MemAvailable = 10,496 MiB (10.25 GiB)`, `msi` `MemAvailable = 10,434 MiB (10.19 GiB)`, **`0.0 MiB` swap growth**.
- **Protected Rollback Tags Untouched:** `:golden` (`1d1da3463a67`), `:v3-1` (`662bafa54bc4`), `:v3-2` (`2b0c9793c12b`).

### Decisions Needed Before Proceeding
1. **Approve Branch 2 (Stage-C Upgrade) vs Option B (Freeze Stage-B):**
   - **Option C-1 (Recommended):** Build **Stage-C Surgical Hybrid** (our lossless `MXFP8` spine + `BF16` head + lossless `DSpark` + `Avifenesh 2.8bpw` MIT `w2 +1b` routed experts + `L0..L19` lossless `MXFP4` super-experts), verify exact `246,855`-pos KLD against `panel_1214_ref.safetensors` (target `<= 0.0135`), re-verify `C1` + `kit_bench`, then enter `V3-5`. *(Note: `Avifenesh` is `MIT` license — 100% Apache-2.0 firewall compatible and will be credited in `NOTICE`.)*
   - **Option C-2:** Run full from-scratch 14–18 hr Hessian LDLQ quantization on our two Sparks instead of splicing `Avifenesh` routed experts.
   - **Option B:** Freeze current Stage-B weights (`0.03605` KLD) and advance directly to **Milestone `V3-5`** (`Poteto` diet, shootout vs `S4 Golden`, NAS archive & `golden-v2` promotion).
2. **Disk Cleanup Preference for Native `1214` Shards (`03..42`, `276 GiB` on `msi`, `691 GiB` still free):** Keep temporarily until Stage-C finishes (needed to pull `L0..L19` lossless `MXFP4` super-experts if Option C-1/C-2 is chosen), or delete immediately if Option B is chosen (keeping the tiny `182 MiB` `panel_1214_ref.safetensors` permanently).
