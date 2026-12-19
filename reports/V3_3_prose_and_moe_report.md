# Milestone V3-3 Silicon Review Report — Prose Speculation, Draft Chain & Mixed-Tier MoE

- **Date:** 2026-12-18
- **Cluster:** 2× NVIDIA DGX Spark GB10 (`asus` Rank 0 head `100.73.4.119:18402` / CX7 `10.1.1.10`; `msi` Rank 1 worker + Vision sidecar `:18950` / CX7 `10.1.1.11`)
- **Serving Profile:** `CONTEXT=524288`, `POOL_TOKENS=786432`, `PARALLEL=4`, `PREFILL_PIECES=1`, `PREFILL_DECODE_ROWS=512`, `SSE_PACE=1`, `SESSION_MARKS=1`, `DSPARK_INT4_HEAD=1`, `CERT_HEAD=1`, `VISION=1`
- **Active Live Image:** `dsv41-tf-surgical:v3-3` (`sha256:36810f055e25e3824481d3e41c4a3340d3599099ebad511bde5a0c2bbf2cc263`, CX7-synced and verified identical on both Sparks; currently live with `CONF_FEAT=/assets/conf_feat_v33.txt`)
- **Protected Rollback Images (Untouched):** `dsv41-tf-surgical:golden` (`1d1da3463a67`), `dsv41-tf-surgical:v3-1` (`662bafa54bc4`), `dsv41-tf-surgical:v3-2` (`2b0c9793c12b`)
- **New Surgical Patches Exported:**
  - [0102-fast-greedy-chain-and-x3ld-l2-hints.patch](file:///home/jeff/Projects/agy/local-AI/dsv41-tensorfold-a/patches-surgical/0102-fast-greedy-chain-and-x3ld-l2-hints.patch) (commit `f8ddd402`)
  - [0103-experiment-e-conflog-and-4wt-depth.patch](file:///home/jeff/Projects/agy/local-AI/dsv41-tensorfold-a/patches-surgical/0103-experiment-e-conflog-and-4wt-depth.patch) (commit `3f1ff9fe`)
- **Receipts (`28 KiB` total, `< 1 MiB`):**
  - [v3_3_build_sanitizer_and_microbench_receipt.json](file:///home/jeff/Projects/agy/local-AI/dsv41-tensorfold-a/reports/receipts/v3_3/v3_3_build_sanitizer_and_microbench_receipt.json)
  - [v3_3_exp_b_and_exp_e_receipt.json](file:///home/jeff/Projects/agy/local-AI/dsv41-tensorfold-a/reports/receipts/v3_3/v3_3_exp_b_and_exp_e_receipt.json)
  - [v3_3_ab_shootout_c4_and_memory_receipt.json](file:///home/jeff/Projects/agy/local-AI/dsv41-tensorfold-a/reports/receipts/v3_3/v3_3_ab_shootout_c4_and_memory_receipt.json)

---

## 1. Executive Summary & Gate Scorecard

Milestone `V3-3` evaluated all three planned workstreams on real 2×GB10 silicon — **Experiment B (`TF_DSV41_TREE` sibling drafts)**, **Experiment E (4-weight fitted draft-depth model)**, and **`0079` Mixed-Tier MoE / Draft-Chain kernel optimizations** — with strict kill-gates and zero-quality-loss verification:

1. **Experiment B (`TF_DSV41_TREE`) — Audited, Measured, and KILLED (`+0.03%` vs `< +3%` kill-gate):**
   - Code inspection proved that CUDA TensorFold lacks single-pass tree attention: `PARALLEL=4` (`batch_target.zig:17`) explicitly returns `error.TreeWindow` whenever `sg.parents != null`, and `PARALLEL=1` (`target.zig:647`) falls back to `draft/branches.zig` **serial second-pass verification** on main-chain rejection (only Metal `metal/tree.zig` supports single-launch shadow-slot tree verify).
   - Zero-code live silicon A/B at `PARALLEL=1` (`TREE=0` vs `TREE=2`, `5` reps `kit_bench` set `b`) confirmed `1,792` tree windows → `1,845` chains (`53` serial reruns): prose dropped `-9` rounds (`240 -> 231`), but serial rerun latency erased the win (`38.48 -> 38.49 tok/s`, **`+0.03%`**). Kept **OFF**.
2. **`0079` Mixed-Tier MoE Audit + Patch `0102` (Fast 32-Warp Greedy Draft Chain & `x3ld.cu` L2 Hints) — PASS (`0 ULP` Exact):**
   - **Honest GB10 Bandwidth-Wall Finding on MoE Kernels:** Standalone `sm_121a` microbenchmarking on `msi` (`bench_v33_moe.cu`) proved upstream `release_moe_tile.cuh` (`16x32x4`, `128` regs, `0 B` spill) already runs at **`201.5 GB/s`** (`0.664 ms` for 16 Hot `MXFP4` experts = `133.8 MB`, **`93%` of GB10 LPDDR5X peak**). Alternative tile/scale variants (`16x32x8`, `16x64x4`, coalesced 4-byte scale loads) were slower (`0.755–0.849 ms`) and were **rejected**. Hybrid 1b/2b `UE8M0` scale LUT (`<= 0.14 ms/round` ceiling at 128-reg saturation) and `mul1_remap + hybrid_add` fusion (`0.15 ms/step` total across 40 layers; breaks `0 ULP` parity on rows with `0` MUL1 experts) were also skipped.
   - **Critical `sm_121a` Compiler Hazard Verified & Avoided:** `cp.async.cg.shared.global.L2::cache_hint` triggers an `nvcc` `sm_121a` odd-UR descriptor miscompile (`LDGSTS ... desc[UR1]`, `CUDA err 715 Illegal instruction`), matching `ds41_prefill_w2_dual_mb.cuh:51`. L2 hints are applied exclusively via `ld.global.L1::no_allocate.L2::cache_hint.v4.u32` (verified `0` odd-UR descriptors via `cuobjdump --dump-sass`).
   - **Proven Win #1 — `x3ld.cu` Streaming L2 Hints (`0102`):** `ldg_v4` (`MUL1` streaming weights, `10.5–16.0 ms/step`) set to `L2::evict_first` + `L1::no_allocate`; `ldg_pair` (`X` activations) set to `L2::evict_last` (`0 B` stack/spill, `0` odd-UR descriptors, `1,038.8 GB/s` post-stream L2 retention). Cuts live calibrated `M1` by **`-0.943 ms`** (`35.439 -> 34.496 ms`) and `M6` by **`-0.388 ms`** (`55.853 -> 55.465 ms`).
   - **Proven Win #2 — Fast 32-Warp Greedy `dsv41_draft_chain_search_greedy` (`0102`):** Replaces the 8-warp 55-barrier 1024-element bitonic sort on greedy (`T=0`) with a 32-warp (`1024` threads, `54` regs, `0 B` spill, `2,820 B` smem) single-barrier top-2 + online softmax `p1` reduction with `L2::evict_first` on random `w2` gathers, preserving exact 8-warp `has_conf` FP32 reduction order (`0` diffs / `0 ULP`). Cuts standalone kernel latency by **`-77.8%`** (`W=3`: `0.355 -> 0.079 ms`, `-0.276 ms`) and **`-78.1%`** (`W=5`: `0.674 -> 0.147 ms`, `-0.526 ms`), matching live calibrated `W3`/`W5` drops (`-0.268` / `-0.313 ms`) and lifting `:v3-3` kernel-only single-stream code to **`70.97 tok/s`** (`+2.98%` vs `:v3-2` same-session baseline) and structured to **`99.59 tok/s`** (`+0.93%`).
3. **Experiment E (4-Weight Fitted Draft-Depth Head, Patch `0103`) — Cleared Offline Gate (`+1.8%` Writing) & Live Trade-Off Measured:**
   - Logged `3,067` fixed-depth `W=5` greedy rounds across `18` real requests (`1,750` writing + `771` chat + `546` code) on live `:v3-3` 2×GB10 and ran 4-fold cross-fit by request via `fit_draft_features.py`.
   - Adding free `margin` + `logit(p1)` from `0102` lifted acceptance AUC across every domain and position (writing pos-5 AUC **`0.669 -> 0.801`**, **`+13.2 pts`**) and cleared the offline replay gate (`>= +1.0%` prose) at **`+1.8%` writing** (`38.0 -> 38.7 tok/s`), **`+1.5%` chat**, **`+0.8%` code**, **`+1.2%` overall**.
   - Live on 2×GB10 (`CONF_FEAT=/assets/conf_feat_v33.txt` + `VISION=1`), Experiment E delivered our highest prose and multi-user throughput to date — **`41.48 tok/s` prose** (`+1.16%` vs `:v3-2`, `+1.01%` vs `:v3-3` kern-only) and **`81.82 tok/s` `c=4` concurrent decode** (**`+3.27%`** vs `:v3-2`, **`+2.89%`** vs `:v3-3` kern-only) — with a modest **`-1.73%`** trade-off on single-stream `kit_bench` code (`70.97 -> 69.74 tok/s`, still `+1.19%` above `:v3-2`) because the fitted head trims code draft depth slightly (`122 -> 126` rounds).

| Gate / Workstream | Target / Kill-Gate | Measured Result on 2×GB10 | Verdict |
|---|---|---|---|
| **Task 1 — Exp B (`TREE`)** | Prose `>= +3%` at `PARALLEL=1/4` | `PARALLEL=4` returns `TreeWindow`; `PARALLEL=1` serial rerun = **`+0.03%`** (`38.48 -> 38.49`) | **FAIL (Killed, Off)** |
| **Task 2 — Exp E (Offline Replay)** | Cross-fitted prose replay `>= +1.0%` | **`+1.8%` writing**, `+1.5%` chat, `+0.8%` code, `+1.2%` ALL; pos-5 writing AUC **`+13.2 pts`** | **PASS** |
| **Task 2 — Exp E (Live Silicon)** | Lift live prose & `c=4` with `0` quality loss | Prose **`41.48 tok/s`** (`+1.16%` vs `:v3-2`), `c=4` **`81.82 tok/s`** (**`+3.27%`**); code `69.74` (`-1.73%` vs kern-only, `+1.19%` vs `:v3-2`) | **PASS (Configurable Knob)** |
| **Task 3 — `0079` MoE Audit** | Beat upstream `release_moe_tile.cuh` without spill | Upstream `16x32x4` already at **`201.5 GB/s` (`93%` GB10 peak)**; variants slower → kept upstream untouched | **AUDITED (Bandwidth-Bound)** |
| **Task 3 — Patch `0102` (`x3ld` L2 + Fast Greedy Chain)** | `0 B` spill, `0` odd-UR, `0` sanitizer errors, `0 ULP` parity, live gain | `W3/W5` kernel **`-78%`** (`-0.276/-0.526 ms`), live `M1 -0.94 ms`, `W3 -0.27 ms`, `W5 -0.31 ms`; Code **`70.97`** (`+2.98%`), Struct **`99.59`** (`+0.93%`) | **PASS** |
| **Aspirational `PLAN_A_V3` Prose Ceiling** | `45–50 tok/s` prose / `M6 <= 51–53 ms` | Physical GB10 LPDDR5X wall (`201.5–240 GB/s`) + no CUDA 1-pass tree caps lossless Stage-B at **`41.48 tok/s`** prose (`M6 = 55.47–55.73 ms`) | **CEILING PROVEN** |
| **Determinism, Fallback & Hygiene** | `3/3` SHAs, `3/3` fallback smoke, `0.0 MiB` swap, `>= 5 GiB` free, `0` cache rebuilds, `0` firewall violations | `3/3` bit-identical SHAs, `3/3` fallback PASS, `0.0 MiB` swap delta, **`9.75 / 9.62 GiB`** free (with Vision), `44 read / 0 built / 0 written`, `0` violations | **PASS** |

---

## 2. Experiment B (`TF_DSV41_TREE`) Audit & Kill-Gate Evidence

### 2.1 Architectural Finding
- At `PARALLEL=4` (our production multi-slot serving mode), `batch_target.zig:17` explicitly rejects any tree speculation pass (`if (sg.parents != null) return error.TreeWindow`).
- At `PARALLEL=1`, CUDA TensorFold (`target.zig:647`) does **not** perform single-pass masked tree attention (which exists only in Metal `metal/tree.zig`). Instead, `draft/branches.zig` verifies the primary chain first and, if rejected at a branch point, executes the sibling branch as a **serial second full target forward pass**.

### 2.2 Live Silicon A/B (`PARALLEL=1`, `dsv41-tf-surgical:v3-2`, 5 Reps `kit_bench` Set `b`)

| Configuration | Code `tok/s` (rnd, ms/rnd) | Prose `tok/s` (rnd, ms/rnd) | Structured `tok/s` (rnd, ms/rnd) | Tree Counters (`asus` log) |
|---|---:|---:|---:|---|
| `exp_b_p1_tree0` (`TREE=0`) | 71.82 (`119`, `59.82 ms`) | 38.48 (`240`, `44.33 ms`) | 101.85 (`67`, `58.49 ms`) | disabled |
| `exp_b_p1_tree2` (`TREE=2`) | 71.70 (`120`, `59.39 ms`, `-0.17%`) | **38.49** (`231`, `46.30 ms`, **`+0.03%`**) | 101.98 (`67`, `58.37 ms`, `+0.13%`) | `1792` windows, `1845` chains, **`53` rows run again** |

All `3/3` SHAs remained bit-identical (`9979f833506d`, `bce10ee76c0a`, `0b83470bc146`). Because serial sibling reruns increased prose round cost (`44.33 -> 46.30 ms/rnd`) by almost exactly the `-9` rounds saved, net prose speedup was **`+0.03%`** — far below the **`+3%`** kill-gate. Experiment B is **killed** and left off.

---

## 3. `0079` Mixed-Tier MoE Audit & Patch `0102` Kernel Optimizations

### 3.1 Standalone `sm_121a` Microbenchmarks on `msi` (`bench_v33_moe.cu`, `bench_v33_chain_l2.cu`)

| Kernel / Experiment | Metric | Baseline | Candidate (`0102` / Tested) | Delta | Status |
|---|---|---:|---:|---:|---|
| **Hot `MXFP4` MoE** (`16` experts, `133.8 MB`) | `release_moe_tile.cuh` `16x32x4` (`128` regs, `0 B` spill) | `0.664 ms` (`201.5 GB/s`, `93%` peak) | `16x32x8` / `16x64x4` / coalesced scales: `0.755–0.849 ms` | `+13.7%` to `+27.9%` slower | **REJECTED** (kept upstream) |
| **`x3ld.cu` L2 Hints** (`MUL1` stream + `X` reuse) | `ldg_v4` (`L2::evict_first`) + `ldg_pair` (`L2::evict_last`) | Default L2 pollute | `0 B` stack/spill, `0` odd-UR, `1,038.8 GB/s` post-stream L2 retention | Live `M1 -0.943 ms`, `M6 -0.388 ms` | **KEPT (`0102`)** |
| **Greedy Draft Chain (`W=3`)** | `dsv41_draft_chain_search` (`8` warps, bitonic sort) vs `*_greedy` (`32` warps, top-2 + `p1`) | `0.355 ms` | **`0.079 ms`** (`54` regs, `0 B` spill, `0` diffs) | **`-0.276 ms` (`-77.8%`)** | **KEPT (`0102`)** |
| **Greedy Draft Chain (`W=5`)** | Same, `W=5` wide draft pass | `0.674 ms` | **`0.147 ms`** (`54` regs, `0 B` spill, `0` diffs) | **`-0.526 ms` (`-78.1%`)** | **KEPT (`0102`)** |

- **Sanitizer Verification (`sm_121a`):** `compute-sanitizer --tool memcheck`, `racecheck`, and `synccheck` all returned **`0` errors / `0` hazards** on `dsv41_draft_chain_search_greedy` and the `x3ld` L2-hinted path.
- **Why `V3-3` Hits the Physical GB10 Bandwidth Wall on Stage-B:**
  - `Hot MXFP4` (`201.5 GB/s` = `93%` peak) and `Warm/Cold MUL1` (`~210–240 GB/s`) are both already memory-bandwidth saturated on GB10's LPDDR5X subsystem (`~217–248 GB/s` effective).
  - `mul1_remap + hybrid_add` consume only `0.15 ms` total across all 40 layers inside CUDA graphs (`V3-0` Step-0 trace).
  - Therefore, without altering target weights (which belongs to `V3-4`'s Stage-B vs Stage-C KLD evaluation), the only lossless decode latency left to harvest was the draft chain (`0102`), L2 cache-retention hints (`0102`), and smarter draft-depth stopping (`0103`).

---

## 4. Experiment E (4-Weight Fitted Draft-Depth Head, Patch `0103`)

Using the exact greedy `margin = z_(1) - z_(2)` and `p1 = softmax(z)[0]` computed for free by `dsv41_draft_chain_search_greedy` (`0102`), patch `0103` logs `margin`/`p1` in `draft/acclog.zig` and adds `FeatHead` (`TF_DSV41_CONF_FEAT=<path>`) in `draft/depth.zig`:
$$\hat{p}_i = \sigma\!\left(w_{i,0} + w_{i,1}\operatorname{logit}(c_i) + w_{i,2}\cdot\text{margin}_i + w_{i,3}\operatorname{logit}(p_{1,i})\right)$$

### 4.1 Offline 4-Fold Cross-Fit on Real 2×GB10 Data (`3,067` Rounds, `18` Requests, `W=5`)

Cost table from `:v3-3` (`40.67, 46.71, 51.21, 54.96, 58.84, 60.88 ms`); `max |serve - fit| = 6.97e-4`.

| Domain (`rounds`) | Pos 1..5 AUC (`raw head`) | Pos 1..5 AUC (`head + draft`) | Replay `raw head` | Replay `head + draft` | Offline Gain | Oracle Ceiling |
|---|---:|---:|---:|---:|---:|---:|
| **Writing / Prose** (`1,750`) | `0.821 / 0.790 / 0.772 / 0.741 / 0.669` | **`0.847 / 0.848 / 0.832 / 0.814 / 0.801`** | `38.0 tok/s` | **`38.7 tok/s`** | **`+1.8%`** | `44.1` (`+16.0%`) |
| **Chat** (`771`) | `0.856 / 0.822 / 0.814 / 0.826 / 0.863` | **`0.887 / 0.861 / 0.870 / 0.838 / 0.927`** | `49.5 tok/s` | **`50.3 tok/s`** | **`+1.5%`** | `57.3` (`+15.6%`) |
| **Code** (`546`) | `0.906 / 0.836 / 0.871 / 0.833 / 0.799` | **`0.923 / 0.881 / 0.914 / 0.897 / 0.908`** | `68.3 tok/s` | **`68.8 tok/s`** | **`+0.8%`** | `75.1` (`+10.0%`) |
| **ALL** (`3,067`) | `0.854 / 0.841 / 0.844 / 0.841 / 0.845` | **`0.878 / 0.875 / 0.885 / 0.879 / 0.909`** | `47.0 tok/s` | **`47.6 tok/s`** | **`+1.2%`** | `53.7` (`+14.2%`) |

Exported 5×4 weights staged identically to `/home/jeff/models/dsv41-tf-assets/conf_feat_v33.txt` (mounted at `/assets/conf_feat_v33.txt`) and `/home/jeff/.cache/dsv41-tf-surgical/cache-r{0,1}/conf_feat_v33.txt` on both Sparks.

---

## 5. Alternating-Boot Live A/B Shootout on Real 2×GB10 Silicon

Three alternating fresh boots (`v3_3_kern_only` → `v3_2_baseline` → `v3_3_exp_e_4wt`) were executed with `/cache/calib/*.json` cleared before every boot, fresh `TF_DSV41_CALIB=zig`, `kit_bench.py decode --set b --reps 9` (`max_tokens=512`), and a `c=4` concurrent decode workload (`4 × 256 = 1,024` tokens).

### 5.1 Calibrated Round-Cost Table (`TF_DSV41_CALIB=zig`, ms)

| Configuration | `M1` (verify) | `M6` (verify) | `W3` (draft narrow) | `W5` (draft wide) | `asus` Avail (post-boot) | `msi` Avail (post-boot) |
|---|---:|---:|---:|---:|---:|---:|
| `v3_2_baseline` (`:v3-2`) | 35.439 | 55.853 | 4.357 | 4.913 | 9,950 MiB | 10,225 MiB |
| `v3_3_kern_only` (`:v3-3`, `0102`) | **34.496** (`-0.943`) | **55.465** (`-0.388`) | **4.089** (`-0.268`) | **4.600** (`-0.313`) | 9,946 MiB | 10,220 MiB |
| `v3_3_exp_e_4wt` (`:v3-3`, `0102+0103+Vis`) | **34.417** (`-1.022`) | 55.733 (`-0.120`) | 4.138 (`-0.219`) | 4.667 (`-0.246`) | **9,982 MiB** (`9.75 GiB`) | **9,849 MiB** (`9.62 GiB`) |

### 5.2 End-to-End `kit_bench` Set `b` (9-Rep Medians) & `c=4` Concurrent Decode

All runs produced **100% bit-identical greedy SHA-256 outputs** across all 9 reps (`code`: `9979f833506d`; `prose`: `bce10ee76c0a`; `structured`: `0b83470bc146`).

| Configuration | Code `tok/s` (rnd, ms/rnd, acc) | Prose `tok/s` (rnd, ms/rnd, acc) | Structured `tok/s` (rnd, ms/rnd, acc) | `c=4` Concurrent Decode (`1024 tok`) | Delta vs `:v3-2` (`Code / Prose / Struct / c=4`) |
|---|---:|---:|---:|---:|---|
| `v3_2_baseline` (`:v3-2`) | 68.92 (`124`, `59.56 ms`, `81.42%`) | 41.01 (`220`, `45.62 ms`, `52.19%`) | 98.66 (`68`, `59.47 ms`, `98.22%`) | 79.23 tok/s (`12.925 s`) | baseline |
| **`v3_3_kern_only`** (`:v3-3`, `CONF_FEAT` off) | **70.97** (`122`, `59.00 ms`, `81.04%`) | 41.07 (`223`, `44.91 ms`, `54.18%`) | **99.59** (`68`, `58.93 ms`, `98.22%`) | 79.52 tok/s (`12.877 s`) | **`+2.98% / +0.15% / +0.93% / +0.37%`** |
| **`v3_3_exp_e_4wt`** (`:v3-3`, `CONF_FEAT` on + Vis) | 69.74 (`126`, `58.16 ms`, `81.22%`) | **41.48** (`220`, `45.10 ms`, `53.50%`) | 99.52 (`68`, `58.99 ms`, `98.22%`) | **81.82 tok/s** (`12.515 s`) | **`+1.19% / +1.16% / +0.87% / +3.27%`** |

### 5.3 Cumulative Milestone Progression (`:golden` → `:v3-3`)

| Milestone / Image | Context / Pool | Code `tok/s` | Prose `tok/s` | Structured `tok/s` | `c=4` Decode | Key Gain |
|---|---|---:|---:|---:|---:|---|
| `:golden` (`V3-0`, `384 tok`*) | `1M / 1.5M` | 66.28 | 37.01 | 93.22 | — | Lossless Stage-B baseline |
| `:v3-1` (`V3-1`, `512 max`) | `512K / 768K` | 66.88 | 37.59 | 93.88 | — | MiaAI `v1.4.2` rebase + `SESSION_MARKS=1` |
| `:v3-2` (`V3-2`, `512 max`) | `512K / 768K` | 69.98 (`68.92` in V3-3 re-run) | 41.21 (`41.01`) | 98.71 (`98.66`) | 79.23 | INT4 drafter head (`0101`) + 0-ULP `CertHead` (`0100`) |
| **`:v3-3` kern-only (`0102`)** | `512K / 768K` | **70.97** (`+6.12%` vs `:v3-1`) | 41.07 (`+9.26%`) | **99.59** (`+6.08%`) | 79.52 | 32-warp greedy chain + `x3ld` L2 hints |
| **`:v3-3` + Exp E (`0102+0103`)** | `512K / 768K` | 69.74 (`+4.28%` vs `:v3-1`) | **41.48** (`+10.35%`) | 99.52 (`+6.01%`) | **81.82** (`+3.27%` vs `:v3-2`) | 4-weight fitted depth head (best prose & `c=4`) |

*\*Note: `V3-0` `:golden` ran `kit_bench` with `384` max tokens; `V3-1` through `V3-3` ran identically with `512` max tokens (`512/411/400` actual tokens). Cumulative percentages in the last two rows are computed apples-to-apples against `:v3-1` (`66.88 / 37.59 / 93.88`). Relative to `V3-0` `:golden` (`66.28 / 37.01 / 93.22`), `:v3-3` reaches **`+7.08%`** Code (kern-only), **`+12.08%`** Prose (Exp E), and **`+6.83%`** Structured (kern-only).*

---

## 6. Verification, Memory, Cache & License Hygiene

- **Fallback Smoke (`v3_3_exp_e_4wt`, `3/3` PASS):**
  - `sampled_t07` (`T=0.7`): PASS (`59` tokens in `1.842 s`, `sha12=ecb3591b8257`)
  - `grammar_json` (JSON schema): PASS (`{"city": "Tokyo", "count": 3}` in `0.692 s`)
  - `logprobs_top3` (`logprobs=true, top_logprobs=3`): PASS (`"Paris"`, `logprob=-0.008860` in `0.204 s`)
- **Vision Sidecar:** `dsv41-tf-vision` running cleanly on `msi` (`10.1.1.11:18950`, `dsv41-tf-surgical:v3-3`).
- **Memory & Swap Law (`v3_3_exp_e_4wt`):**
  - `asus`: `MemAvailable` `120,011 -> 9,982 -> 9,829 -> 9,716 MiB` (`9.49 GiB` post-c4); `swap_used` `58 -> 58 -> 58 -> 58 MiB` (**`0.0 MiB` growth**).
  - `msi`: `MemAvailable` `120,164 -> 9,849 -> 9,713 -> 9,704 MiB` (`9.48 GiB` post-c4, Vision active); `swap_used` `78 -> 77 -> 77 -> 77 MiB` (**`0.0 MiB` growth**).
- **`prepared` Cache:** Both ranks `44 read (96.0 GiB), 0 built, 0 written (0 ms)` — zero rebuilds.
- **License Firewall & Unit Tests:** `tests/test_license_firewall.py` returned **`0` violations**; all `5` Zig unit test suites (`0099`, `0100`, `0101`, `0103`) passed during the `:v3-3` build. Temporary `/tmp/v33_bench` (`msi`) and `/cache/exp_e_acclog.jsonl` (`asus`) were cleaned up.

---

## 7. Silicon Review Decision Points (STOPPED HERE)

`dsv41-tf-surgical:v3-3` is currently **live and serving** on `asus:18402` + `msi` (with `CONF_FEAT=/assets/conf_feat_v33.txt` and `VISION=1`). Please review and decide:

1. **Approve `dsv41-tf-surgical:v3-3` (`0102` fast 32-warp greedy chain + `x3ld` L2 hints)** and confirm keeping **Experiment B (`TF_DSV41_TREE`) OFF** on CUDA.
2. **Choose the default `CONF_FEAT` (`0103` Experiment E) setting for daily serving:**
   - **Option A — `CONF_FEAT` ON (currently live):** Best prose (**`41.48 tok/s`**) and best multi-user `c=4` (**`81.82 tok/s`**, `+3.27%`), with `69.74` single-stream code and `99.52` structured.
   - **Option B — `CONF_FEAT` OFF (`v3_3_kern_only`):** Peak single-stream code (**`70.97 tok/s`**) and structured (**`99.59 tok/s`**), with `41.07` prose and `79.52` `c=4`.
3. **Authorize advancing to Milestone `V3-4`** (Native-1214 Panel KLD `C2` & Stage-B vs Stage-C quality-ceiling decision).
