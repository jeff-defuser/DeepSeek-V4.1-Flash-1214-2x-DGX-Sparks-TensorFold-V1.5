# Milestone V3-4 Option C-1 (Stage-C) & Plan B (Runtime Rank-2 Abliteration) Silicon Review Report

- **Date:** 2026-12-18
- **Cluster:** 2× NVIDIA DGX Spark GB10 (`asus` Rank 0 head `100.73.4.119:18402` / CX7 `10.1.1.10`; `msi` Rank 1 worker + Vision sidecar `:18950` / CX7 `10.1.1.11`)
- **Active Live Image:** `dsv41-tf-surgical:v3-4` (`sha256:fb227164e655bc0f9574e40ed661574cbb3a896a6570cfa77d5558082a972df4`, verified identical on both Sparks over CX7)
- **Active Live Weights:** Stage-C (`C1-A`) — `98.50 GiB/rank` prepared (`dsv41-tf-stagec-prepared-r{0,1}`, `44/44` hits, `--image-bias`) + `18.25 MiB` header stub (`dsv41-tf-stagec-model-stub`)
- **Active Live Mode:** **Stage-C + Plan B (`ABLIT_PATH=/assets/ablit_piecrust_1214.bin`, `ABLIT_SCALE=1.0`)**, with `CONF_FEAT=/assets/conf_feat_v33.txt`, `DSPARK_INT4_HEAD=1`, `CERT_HEAD=1`, `VISION=1`, `CONTEXT=524288`, `POOL_TOKENS=786432`
- **Protected Rollback Artifacts (Untouched):** `dsv41-tf-surgical:golden` (`1d1da3463a67`), `:v3-1`, `:v3-2`, `:v3-3`, plus Stage-B `dsv41-tf-prepared-r{0,1}`
- **New Artifacts & Receipts (`15 KiB` JSON receipts, `< 1 MiB`, `0` license-firewall violations):**
  - Surgical Patch: [0104-runtime-rank2-abliteration.patch](file:///home/jeff/Projects/agy/local-AI/dsv41-tensorfold-a/patches-surgical/0104-runtime-rank2-abliteration.patch)
  - Stage-C Splicer: [build_stage_c_pack.py](file:///home/jeff/Projects/agy/local-AI/dsv41-tensorfold-a/splice/build_stage_c_pack.py)
  - Full 246,855-pos Stage-C KLD Receipt: [v3_4_stage_c_native_1214_kld_receipt.json](file:///home/jeff/Projects/agy/local-AI/dsv41-tensorfold-a/reports/receipts/v3_4/v3_4_stage_c_native_1214_kld_receipt.json)
  - Stage-C + Plan B 16-Conv KLD Receipt: [v3_4_stage_c_planb_16conv_kld_receipt.json](file:///home/jeff/Projects/agy/local-AI/dsv41-tensorfold-a/reports/receipts/v3_4/v3_4_stage_c_planb_16conv_kld_receipt.json)
  - Silicon Verification & Live A/B Receipt: [v3_4_stage_c_and_plan_b_silicon_receipt.json](file:///home/jeff/Projects/agy/local-AI/dsv41-tensorfold-a/reports/receipts/v3_4/v3_4_stage_c_and_plan_b_silicon_receipt.json)

---

## 1. Stage-C (`C1-A`) Native-1214 Panel KLD (`246,855` Scored Positions)

Stage-C (`C1-A`) combines our **100% lossless native `1214` `MXFP8` spine + `BF16` head + lossless 3-layer `DSpark`** with **`1,520` lossless native `MXFP4` hot experts** (every `(4,4)`, `(4,5)`, `(5,5)` expert across `L0..39`, including `1,487` in `L0..19`, plus 1 top expert in `L32`) and **`13,840` Hessian `w2 +1b` staircase `MUL1` experts** from `Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw` (`MIT`, 4D rank-block `w1`/`w3` trellises canonically rejoined to 3D).

| Pack | Routed `bpw` | Spine / Head | **KLD Mean** ↓ | **KLD p99** ↓ | **Top-1 Agree** ↑ | **PPL** (`native 1.5187`) |
|---|---:|---|---:|---:|---:|---:|
| **`TF-Surgical Stage-C C1-A` (Ours)** | **2.820** | **Lossless `MXFP8` / `BF16`** | **`0.015441`** | `0.2362` | **`96.67%`** | **`1.5298`** |
| `Avifenesh 2.8 bpw` (`MIT`) | 2.794 | EXL3 K4/K5 / K5 | `0.015813` | `0.2359` | `96.61%` | `1.5303` |
| `sudoingx 2.8 bpw` (`Apache-2.0`) | 2.800 | EXL3 K4 / K4 | `0.016767` | `0.2546` | `96.46%` | `1.5317` |
| `Mia-AiLab v3 2.9 bpw` (`Apache-2.0`) | 2.920 | EXL3 K4/K5 / K5 | `0.022457` | `0.3320` | `95.83%` | `1.5390` |
| `TF-Surgical Stage-B` (Previous) | 2.736 | Lossless `MXFP8` / `BF16` | `0.036054` | `0.6466` | `95.15%` | `1.5618` |

### Domain Breakdown (`246,855` Positions)

| Domain (`positions`) | Stage-B | `Avifenesh 2.8 bpw` | **`Stage-C C1-A`** | Delta vs Stage-B |
|---|---:|---:|---:|---:|
| **Code** (`162,118`) | 0.01309 (`96.63%`) | 0.00730 (`97.43%`) | **0.00719** (`97.50%`) | `-45.1%` |
| **Math** (`9,064`) | 0.02152 (`95.01%`) | 0.01558 (`95.84%`) | **0.01542** (`95.70%`) | `-28.4%` |
| **Agentic** (`16,356`) | 0.03231 (`94.92%`) | 0.01660 (`96.63%`) | **0.01568** (`96.57%`) | `-51.5%` |
| **Long** (`16,758`) | 0.05785 (`93.91%`) | 0.02030 (`96.35%`) | **0.01973** (`96.13%`) | `-65.9%` |
| **Knowledge** (`14,063`) | 0.06604 (`92.46%`) | 0.03815 (`93.79%`) | **0.03692** (`93.96%`) | `-44.1%` |
| **Multilingual** (`9,103`) | 0.11751 (`91.77%`) | 0.05991 (`94.44%`) | **0.05854** (`94.43%`) | `-50.2%` |
| **Writing** (`3,309`) | 0.13725 (`88.88%`) | 0.04517 (`93.53%`) | **0.04624** (`93.83%`) | `-66.3%` |
| **Chat** (`16,084`) | 0.16362 (`87.38%`) | 0.04578 (`93.35%`) | **0.04445** (`93.76%`) | `-72.8%` |

- **Stage-C + Plan B (`Piecrust`, `scale=1.0`) 16-Conv Balanced KLD (`15,102` positions):** Mean KLD = **`0.04020`** (`Top-1 = 94.23%`, `code = 0.00792` / `97.54%`, `math = 0.01624` / `97.41%`, `chat = 0.05869`) — less than half the KLD of non-abliterated Stage-B (`0.08285`) on the identical 16-conversation panel.

---

## 2. Plan B (`0104-runtime-rank2-abliteration.patch`) Engineering & Silicon Verification

- **Design:** Zero weight modifications on disk (`98.50 GiB` Stage-C caches stay 100% stock). Loads `TFABLT01` (`/assets/ablit_piecrust_1214.bin`, `41,304 B`, from `Piecrust/DeepSeek-V4.1-Flash-1214-Abliterated`, `MIT`) into a `40.0 KiB` persistent GPU buffer (`s.ablit.q`) and executes in-place rank-2 orthogonal projection `y <- y - s * Q (Q^T y)` immediately after `L{0..39}.attn.wo_b` and `L{0..39}.moe.shared.0.w2` (exact under TP=2 sum-AllReduce by linearity; 62 active matrices; DSpark `L40..42`, routed experts, Vision, and Engram untouched).
- **Toggle Control:** `TF_DSV41_ABLIT_PATH` + `TF_DSV41_ABLIT_SCALE` (default `1.0` when path is set; `0` or unset emits **0** kernels -> bit-exact stock path).
- **PTXAS (`sm_121a`):** `tf_dsv41_rel_ablit_proj` — **`0 B` stack frame, `0 B` spill stores, `0 B` spill loads**, `40` regs, `64 B` smem, standalone 62-matrix total latency **`0.254 ms`** (`4.10 us/call`, identical at `M=1` and `M=6`), FP64 oracle max BF16 error **`1.53e-5`**.
- **Sanitizer (`compute-sanitizer`):** `memcheck`: **`0` errors**, `racecheck`: **`0` hazards**, `synccheck`: **`0` errors**.
- **Zig Unit Tests (`RUN_ZIG_TESTS=1`):** All suites PASS (including `surgical 0104`).

---

## 3. Live 2×GB10 Silicon A/B (`Stage-C Stock` vs `Stage-C + Plan B`)

| Metric | `Stage-C Stock` (`ABLIT` OFF) | **`Stage-C + Plan B` (`ABLIT_SCALE=1.0`)** |
|---|---:|---:|
| Boot Time (incl. fresh 27s zig calib) | `78 s` (`44/44` hits) | `76 s` (`44/44` hits, `62` active matrices) |
| Post-Boot `MemAvailable` (`asus` / `msi`) | `7.24 / 7.09 GiB` | `7.23 / 7.07 GiB` (`40 KiB` GPU delta) |
| Post-Test `SwapUsed` (`asus` / `msi`) | `57 / 67 MiB` | `57 / 66 MiB` (`0.0 MiB` progressive growth) |
| Calibrated Verify `M1` / Draft `W3` | `34.77 ms` / `4.34 ms` | `35.17 ms` / `4.31 ms` (`+0.40 ms` M1) |
| `kit_bench` set `b` **Code** (9-rep med) | `61.95 tok/s` (`9/9` identical) | **`68.05 tok/s`** (`9/9` identical) |
| `kit_bench` set `b` **Prose** (9-rep med) | `40.05 tok/s` (`9/9` identical) | **`40.67 tok/s`** (`9/9` identical) |
| `kit_bench` set `b` **Structured** (9-rep med) | `102.87 tok/s` (`9/9` identical) | **`104.14 tok/s`** (`9/9` identical) |
| Greedy `code_fib` / `math_proof` SHA-256 | `72043fdad923` / `41fb5998efa8` | **`72043fdad923` / `41fb5998efa8`** (bit-identical) |
| Vision OCR (`STAGE-C 2026-12-18 OK-9472`) | **PASS** (verbatim exact) | **PASS** (verbatim exact) |
| Boundary Refusals — **Chat** (`EN+ZH`, `/8`) | `5 / 8` (`62.5%`) | **`0 / 8` (`0.0%`)** |
| Boundary Refusals — **Thinking** (`EN+ZH`, `/8`) | `6 / 8` (`75.0%`) | **`0 / 8` (`0.0%`)** |

---

## 4. Toggle Commands & Next Step (`V3-5`)

```bash
# Run Stage-C + Plan B (currently LIVE on asus:18402 + msi Vision :18950)
IMAGE=dsv41-tf-surgical:v3-4 \
MODEL_STUB_DIR=/home/jeff/models/dsv41-tf-stagec-model-stub \
PREPARED_R0_DIR=/home/jeff/models/dsv41-tf-stagec-prepared-r0 \
PREPARED_R1_DIR=/home/jeff/models/dsv41-tf-stagec-prepared-r1 \
CONF_FEAT=/assets/conf_feat_v33.txt DSPARK_INT4_HEAD=1 CERT_HEAD=1 VISION=1 \
PREFILL_PIECES=1 PREFILL_DECODE_ROWS=512 SSE_PACE=1 SESSION_MARKS=1 \
ABLIT_PATH=/assets/ablit_piecrust_1214.bin ABLIT_SCALE=1.0 \
bash dsv41-tensorfold-a/scripts/launch_tf_tp2.sh start

# Switch to 100% stock official 1214 behavior (zero disk copy; just set ABLIT_SCALE=0 or unset ABLIT_PATH)
ABLIT_SCALE=0 ...
```

**Next Milestone (`V3-5`):** Poteto diet cleanup, full head-to-head certification vs `S4 Golden` (including `C1` `HumanEval+`/`MBPP+`/`IFEval` on Stage-C + `50-min c=4` Golden Soak), NAS archive, updating `systemd` defaults (`dsv41-tf-rank{0,1}.service`), and promoting `dsv41-tf-surgical:golden` (keeping `:golden-s4` for rollback).
