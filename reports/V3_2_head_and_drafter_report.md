# Milestone V3-2 Silicon Review Report — Head & Drafter Kernel Acceleration

- **Date:** 2026-12-18
- **Cluster:** 2× NVIDIA DGX Spark GB10 (`asus` Rank 0 head `100.73.4.119:18402` / CX7 `10.1.1.10`; `msi` Rank 1 worker + Vision sidecar `:18950` / CX7 `10.1.1.11`)
- **Serving Profile:** `CONTEXT=524288`, `POOL_TOKENS=786432`, `PARALLEL=4`, `PREFILL_PIECES=1`, `PREFILL_DECODE_ROWS=512`, `SSE_PACE=1`, `SESSION_MARKS=1`, `VISION=1`
- **Active Image:** `dsv41-tf-surgical:v3-2` (`sha256:2b0c9793c12b5b80ac711eb0173b7fadb477625d79c46eb2b794c2042ca26dec`, CX7-synced and verified identical on both Sparks)
- **Protected Rollback Images (Untouched):** `dsv41-tf-surgical:golden` (`1d1da3463a67`), `dsv41-tf-surgical:v3-1` (`662bafa54bc4`)
- **Receipts (`40 KiB` total, `< 1 MiB`):**
  - [v3_2_build_sanitizer_and_exactness_receipt.json](file:///home/jeff/Projects/agy/local-AI/dsv41-tensorfold-a/reports/receipts/v3_2/v3_2_build_sanitizer_and_exactness_receipt.json)
  - [v3_2_ab_shootout_and_calib_receipt.json](file:///home/jeff/Projects/agy/local-AI/dsv41-tensorfold-a/reports/receipts/v3_2/v3_2_ab_shootout_and_calib_receipt.json)
  - [v3_2_fallback_smoke_and_memory_receipt.json](file:///home/jeff/Projects/agy/local-AI/dsv41-tensorfold-a/reports/receipts/v3_2/v3_2_fallback_smoke_and_memory_receipt.json)

---

## 1. Executive Summary & Gate Scorecard

Milestone `V3-2` targeted the two remaining BF16 LM head bottlenecks (`~3.0 ms` each per speculative round, `~6.0 ms/round` combined) on the 2×GB10 cluster (`V3-2B` was previously approved to skip in `V3-0`):

1. **`V3-2A` (Drafter LM Head — SVD Killed, Group-32 INT4 Passed):**
   - **Original Rank-256 Int8 SVD (`0099-dspark-svd-drafter-head.patch`) failed its acceptance kill-gate on real silicon** and was retired (kept disabled by default). Real `DeepSeek-V4.1-Flash-1214` `head.weight` (`[64640, 5120]` per rank) has a flat singular spectrum; Rank-256 retains only **`17.40%` (Rank 0) / `18.73%` (Rank 1)** of Frobenius energy, causing live acceptance to collapse (`structured`: `100.00% -> 36.01%`, **`-63.99 pp`**; `code`: `79.99% -> 37.82%`, **`-42.17 pp`**).
   - **Pivoted to Group-32 Symmetric INT4 (`0101-dspark-int4-drafter-head.patch`, `TF_DSV41_DSPARK_INT4_HEAD=1`):** Quantized directly from `head.w` on GPU at boot in **`6.95 ms`** (**zero offline files**, `177.54 MiB = 0.173 GiB/rank`, **`99.045%`** Frobenius energy retained). Cuts standalone `M=3` head from `2.997 -> 0.900 ms` (`-2.097 ms`, `-70.0%`, `91%` of peak GB10 LPDDR5X bandwidth) and cuts live calibrated `W3` from `6.551–6.872 -> 4.019 ms` (**`-2.53 to -2.85 ms/round`**), lifting `kit_bench` set `b` 9-rep medians by **`+2.37%` Code / `+6.12%` Prose / `+2.88%` Structured** with bit-identical greedy SHA-256 outputs.
2. **`V3-2C` (Target LM Head — `CertHead` Passed Every Gate):**
   - Per-row INT8 certified 0-ULP exact greedy target head (`0100-cert-int8-target-lm-head.patch`, `TF_DSV41_CERT_HEAD=1`), built on GPU from `head.w` at boot in **`20.17 ms`** (`320.59 MiB` allocated, `~297 MiB` `MemAvailable` delta = `0.290 GiB/rank`, well under `<= 0.35 GiB/rank`).
   - Verified **`0/10,296` argmax diffs** and **`0/10,296` bit-exact ULP diffs (`0 ULP`)** across peaked, adversarial near-tie, and flat isotropic queries, plus 100% fail-closed NaN handling (`n_surv = 64,640`).
   - Cuts standalone target head from `2.922 -> 1.569 ms` (`-1.353 ms`, `-46.3%`) at `M=1` and `2.941 -> 1.589 ms` (`-1.352 ms`, `-46.0%`) at `M=6`; saves **`-1.22 to -1.68 ms/round`** live on 2×GB10; passes `3/3` non-greedy fallback smoke tests (`T=0.7`, JSON grammar, `logprobs=true`).
3. **`V3-2D` (Combined `:v3-2` + Fresh `TF_DSV41_CALIB=zig` Recalibration):**
   - Combined `DSPARK_INT4_HEAD=1 + CERT_HEAD=1 + VISION=1` saves **`-3.90 to -4.93 ms/round`** on real decode and lifts `kit_bench` set `b` 9-rep medians vs `:v3-1` to **`69.98 tok/s` Code (`+4.64%`)**, **`41.21 tok/s` Prose (`+9.62%`)**, and **`98.71 tok/s` Structured (`+5.14%`)**, with **`3/3` bit-identical greedy SHA-256**, **`0.0 MiB` swap growth**, and **`9.73 GiB` (`asus`) / `9.64 GiB` (`msi`) `MemAvailable`** post-boot.

| Gate | Target / Requirement | Measured Result | Verdict |
|---|---|---|---|
| `V3-2A` (Rank-256 SVD) | `W3 >= 2.0 ms` saved, accept drop `<= 0.5 pp` | `W3 -3.06 ms`, accept collapsed `-14.4` to `-64.0 pp` | **FAIL (Killed & Retired)** |
| `V3-2A-INT4` (Group-32 INT4) | `W3 >= 2.0 ms` saved, accept preserved, `3/3` exact SHAs | `W3 -2.53 to -2.85 ms`, Prose `+1.1 to +2.9 pp`, Code `-0.24 pp` (vs Boot 1), Structured `-1.78 pp` (`+1` round/67), net **`+2.4%` to `+6.1%`**, `3/3` exact SHAs | **PASS** |
| `V3-2B` (Hybrid-Spark) | Skip per `V3-0` approval | Skipped | **SKIPPED (Approved)** |
| `V3-2C` (`CertHead` Phase 1) | `>= 1.21 ms` / `>= 40%` head saved, `0` diffs/10k, `<= 0.35 GiB/rank`, `3/3` fallback smoke | `-1.353 ms` (`-46.3%`) standalone, `-1.22 to -1.68 ms/round` live, `0/10,296` (`0 ULP`), `+0.290 GiB/rank`, `3/3` fallback PASS | **PASS** |
| `V3-2C` (Phase 2 `T > 0`) | Audit `sampling.cu` before enabling | `sampling.cu:105-155` needs full-vocab softmax normalizer `Z` across all 129,280 tokens → kept canonical `materializeBf16` fallback | **DEFERRED (Exactness Preserved)** |
| `V3-2D` Combined Calib | `M1 <= 35.0 ms`, `M6 <= 55.5 ms`, fresh `calib-zig` saved | **`M1 = 34.605 ms`**, **`M6 = 55.220 ms`**, `W3 = 4.107 ms`, `W5 = 4.655 ms` | **PASS** |
| Zero-Spill & Sanitizer Law | `0 B` stack/spill (`sm_121a`), `0` sanitizer errors/hazards | All 14 kernels (`5` SVD + `2` INT4 + `7` CertHead): **`0 B` stack/spill**, **`0`** `memcheck`/`racecheck`/`synccheck` errors | **PASS** |
| Memory, Swap & Cache Law | `0.0 MiB` swap growth, `MemAvailable >= 5.0 GiB`, `0` cache rebuilds | `0.0 MiB` swap delta, `9.73 / 9.64 GiB` free, `44 read / 0 built / 0 written` | **PASS** |
| License Firewall & Tests | `test_license_firewall.py` + 5 Zig test suites | `0` license violations; all 5 Zig suites (`0099`, `0100`, `0101`) PASS | **PASS** |

---

## 2. Alternating-Boot A/B Shootout on Real 2×GB10 Silicon

Every configuration was booted fresh (`launch_tf_tp2.sh stop` → `/cache/calib/*.json` cleared → fresh `TF_DSV41_CALIB=zig` → `kit_bench.py decode --set b --reps 9`) with `/proc/buddyinfo` orders `9–12`, memory, and swap logged pre-boot, post-boot, and post-bench.

### 2.1 Calibrated Round-Cost Table (`TF_DSV41_CALIB=zig`, ms)

| Configuration | `M1` (verify) | `M6` (verify) | `W3` (draft narrow) | `W5` (draft wide) | `asus` Avail (post-boot) | `msi` Avail (post-boot) |
|---|---:|---:|---:|---:|---:|---:|
| `v3_1_baseline` (`:v3-1`, Boot 1) | 37.423 | 56.777 | 6.872 | 7.740 | 10,467 MiB | 10,723 MiB |
| `v3_1_baseline_b` (`:v3-1`, Boot 2) | 36.848 | 57.304 | 6.551 | 7.141 | 10,469 MiB | 10,725 MiB |
| `v3_2a_svd_only` (`0099` — **Killed**) | 36.776 | 57.457 | 3.813 | 4.396 | 10,504 MiB | 10,717 MiB |
| `v3_2a_int4_only` (`0101` — **Kept**) | 36.499 | 57.271 | **4.019** | **4.557** | 10,280 MiB | 10,661 MiB |
| `v3_2c_cert_only` (`0100` — **Kept**) | **35.700** | **55.833** | 6.408 | 7.005 | 10,170 MiB | 10,421 MiB |
| **`v3_2d_combined`** (`0101 + 0100 + VISION=1`) | **34.605** | **55.220** | **4.107** | **4.655** | **9,966 MiB** | **9,876 MiB** |

### 2.2 End-to-End `kit_bench` Set `b` (9-Rep Medians, Exact SHAs & Per-Round Timing)

All 6 runs produced **100% bit-identical greedy outputs** across all 9 reps per prompt (`code`: `9979f833506d`, `512` tok; `prose`: `bce10ee76c0a`, `411` tok; `structured`: `0b83470bc146`, `400` tok).

| Configuration | Code `tok/s` (`ms/rnd`, accept) | Prose `tok/s` (`ms/rnd`, accept) | Structured `tok/s` (`ms/rnd`, accept) | Delta vs `:v3-1` Boot 2 (`Code / Prose / Struct`) |
|---|---|---|---|---|
| `v3_1_baseline` (`:v3-1` Boot 1) | 67.05 (`64.58 ms`, 79.99%, 118 rnd) | 37.54 (`50.28 ms`, 49.56%, 218 rnd) | 94.03 (`63.28 ms`, 100.00%, 67 rnd) | `+0.26% / -0.15% / +0.16%` |
| `v3_1_baseline_b` (`:v3-1` Boot 2) | 66.88 (`64.75 ms`, 80.96%, 118 rnd) | 37.59 (`50.21 ms`, 51.36%, 218 rnd) | 93.88 (`63.40 ms`, 100.00%, 67 rnd) | baseline |
| `v3_2a_svd_only` (**Killed**) | 33.24 (`51.24 ms`, 37.82%, 300 rnd) | 30.76 (`43.03 ms`, 35.14%, 311 rnd) | 28.51 (`47.84 ms`, 36.01%, 293 rnd) | `-50.30% / -18.18% / -69.63%` |
| `v3_2a_int4_only` (`0101`) | **68.46** (`61.16 ms`, 79.75%, 122 rnd) | **39.90** (`47.09 ms`, 52.49%, 219 rnd) | **96.59** (`60.75 ms`, 98.22%, 68 rnd) | **`+2.37% / +6.12% / +2.88%`** |
| `v3_2c_cert_only` (`0100`) | **68.46** (`63.27 ms`, 80.65%, 118 rnd) | **38.67** (`48.60 ms`, 51.37%, 219 rnd) | **95.95** (`62.06 ms`, 100.00%, 67 rnd) | **`+2.37% / +2.86% / +2.20%`** |
| **`v3_2d_combined`** (`0101+0100+Vis`) | **69.98** (`59.82 ms`, 80.33%, 122 rnd) | **41.21** (`45.39 ms`, 54.30%, 220 rnd) | **98.71** (`59.50 ms`, 98.22%, 68 rnd) | **`+4.64% / +9.62% / +5.14%`** |

---

## 3. Technical Analysis & Lessons Learned

### 3.1 Why Rank-256 SVD Failed (`V3-2A` Root Cause) and Why Group-32 INT4 Won
- `DeepSeek-V4.1-Flash-1214`'s `head.weight` (`[64640, 5120]` per rank) has a very flat singular spectrum (`s[0]=364.2`, `s[63]=74.1`, `s[255]=51.5`), so a Rank-256 truncation discards **`82.6%`** of the matrix's Frobenius energy. Synthetic high-SNR tests mask this because a single vocabulary row dominates the dot product; real DSpark hidden states have realistic signal-to-noise ratios where the missing `82.6%` tail scrambles the shortlist ranking.
- Group-32 symmetric INT4 (`release_ds_int4_head.cuh`, patch `0101`) keeps **`99.045%`** of Frobenius energy (`157.81 MiB` packed 4-bit weights + `19.73 MiB` BF16 scales = **`177.54 MiB/rank`**), builds in **`6.95 ms`** on GPU at boot directly from `head.w` (eliminating offline SVD files and CX7 asset sync), and executes as a **single CUDA-graph-capturable Tensor Core `rel::mma_bf16` kernel** (`2`-stage `cp.async`, `128 B` bursts, `rel::chunk_at<128>` zero-bank-conflict swizzle, `56` regs, `0 B` spill, `0.900 ms` at `M=3` = `91%` of peak GB10 LPDDR5X bandwidth).
- On `structured` (`400` tokens), Group-32 INT4 adds only `1` speculative round (`67 -> 68`) while cutting `2.65 ms/round` (and `3.90 ms/round` combined with `CertHead`), delivering a clean `+5.14%` net gain. On `prose`, where speculative rounds are shortest and the drafter head is the highest fraction of round cost, combined throughput jumps **`+9.62%`** (`37.59 -> 41.21 tok/s`).

### 3.2 `CertHead` 0-ULP Exactness & Phase 2 (`T > 0`) Audit
- `release_cert_head.cuh` (patch `0100`) uses a 4-stage `cp.async` `128 B` burst INT8 Tensor Core screen (`70` regs, `49,152 B` smem, `0 B` spill) with outward-rounded certified per-row error bounds $B_v$, followed by exact BF16 rescoring of only the surviving union (`p50 = 16` rows out of `64,640`) using TensorFold's exact `rel::mma_bf16` ascending K-order — guaranteeing **`0 ULP` bit-exactness** to `tf_dsv41_rel_bf16`.
- **Deferred Head Lazy Fallback:** `block_moe.zig` emits `glue.defer_head` (skipping BF16 head and `s.head.pf` prefetch for `n <= 16`). `forward_sample.zig` invokes `CertHead.runGreedy` whenever `T == 0`, no grammar mask is active, and `logprobs` is not requested; otherwise `Forward.materializeHead()` transparently runs canonical `tf_dsv41_rel_bf16`.
- **Fallback Smoke Verification (`v3_2d_combined`):**
  - `sampled_t07` (`T=0.7, top_p=0.9`): **PASS** (`59` tokens in `1.951 s`)
  - `grammar_json` (`response_format=json_schema`): **PASS** (`{"city": "Tokyo", "count": 3}` in `0.694 s`)
  - `logprobs_top3` (`logprobs=true, top_logprobs=3`): **PASS** (`"Paris"`, `logprob = -0.008860`, `3` top logprobs in `0.204 s`)
- **Phase 2 (`T > 0` Nucleus-64) Audit:** Inspecting `sampling.cu:105-155` confirms `dsv41_sampling_stats_sum` computes the exact full-vocab softmax normalizer $Z = \sum_{v=0}^{V-1} \exp((\text{logit}_v - m)/T)$ across all `129,280` tokens before applying `top_p` / `min_p`. Retaining `materializeBf16` for `T > 0` guarantees exact sampling distributions without altering sampler semantics.

### 3.3 Memory, Swap, Vision Sidecar & Hygiene
- **Swap Growth (`v3_2d_combined`):** `asus` `58 -> 58 -> 58 MiB` (**`0.0 MiB` delta**); `msi` `73 -> 73 -> 72 MiB` (**`0.0 MiB` delta**).
- **`MemAvailable` Post-Boot / Post-Bench:** `asus` `9,966 / 9,852 MiB` (`9.73 / 9.62 GiB`); `msi` `9,876 / 9,738 MiB` (`9.64 / 9.51 GiB`, with Vision sidecar `dsv41-tf-vision` running on `10.1.1.11:18950`) — nearly `2×` above the `5.0 GiB` safety floor.
- **Prepared Cache Stability:** `44 read (96.0 GiB), 0 built, 0 written` on both ranks — zero cache invalidation.
- **License & Notice Hygiene:** `NOTICE` updated with `knapcio/ds41-fast` (MIT) and `nickharris808/certhead` (Apache-2.0); `tests/test_license_firewall.py` passed (`0` violations).

---

## 4. Silicon Review Sign-Off

The cluster is currently **live and serving** `dsv41-tf-surgical:v3-2` (`DSPARK_INT4_HEAD=1`, `CERT_HEAD=1`, `VISION=1`, `CONTEXT=524288`, `POOL_TOKENS=786432`) on `http://100.73.4.119:18402/v1` with the freshly calibrated round-cost table stored in `/cache/calib/calib-zig-f7df6981b4d053b6.json`.

**Decisions for user review before advancing to `V3-3`:**
1. Approve promoting `DSPARK_INT4_HEAD=1` + `CERT_HEAD=1` (`dsv41-tf-surgical:v3-2`) as the new active serving baseline (`+4.64%` Code, `+9.62%` Prose, `+5.14%` Structured, `0 ULP` greedy exact, `0.0 MiB` swap growth, `~9.7 GiB` free per node).
2. Confirm retiring Rank-256 SVD (`0099`, kept disabled by default) and keeping `CertHead` scoped to Phase 1 (`T = 0` greedy) with exact `materializeBf16` fallback for `T > 0`, grammar, and `logprobs`.
3. Authorize proceeding to **Milestone `V3-3`** (NVFP4/Q4/EXL3 MoE & MLA/Fused Attention / Prefill optimization per `PLAN_A_V3.md`).
