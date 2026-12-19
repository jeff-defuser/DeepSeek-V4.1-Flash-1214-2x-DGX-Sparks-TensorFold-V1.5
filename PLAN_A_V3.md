# Route A Master Plan v3.0 — `TensorFold-Surgical v2`: Upstream Hardening, Lossless Head/Drafter Breakthrough & Native-1214 Quality Benchmarking (`2× NVIDIA DGX Spark`)

- **Document Version:** `v3.0` (`2026-12-17` — builds directly on certified `S4 Golden` from [`PLAN_A_V2.md`](PLAN_A_V2.md))
- **Project Root:** `/home/jeff/Projects/agy/local-AI/dsv41-tensorfold-a/`
- **Protected Baseline (DO NOT OVERWRITE):** `dsv41-tf-surgical:golden` (`sha256:1d1da3463a6759f08c46d1749a7b54d7d5247d1b502d00204a7119ea5a90564e`, certified in [`reports/S4_golden_certification_report.md`](reports/S4_golden_certification_report.md), live on `asus:18402` + `msi` Vision `:18950`)
- **Project License:** **Apache License 2.0** (strict `0` `AGPL-3.0` firewall enforced by `tests/test_license_firewall.py`)
- **Inputs Synthesized:**
  - Local `S0–S4` reports & receipts (`dsv41-tensorfold-a/reports/S{0..4}_*_report.md`)
  - Handoff 1: `/home/jeff/Projects/fable5/DS41_FAST_HANDOFF_FOR_CARBON_NEON.md` (`knapcio/ds41-fast`, MIT, cloned at `/home/jeff/Projects/fable5/ds41-fast/`)
  - Handoff 2: `/home/jeff/Projects/fable5/SUDOINGX_HANDOFF_FOR_CARBON_NEON.md` (`sudoingx/dgx-spark-deepseek-v41`, Apache-2.0, cloned at `/home/jeff/Projects/fable5/dgx-spark-deepseek-v41/`)
  - Upstream GitHub / HF audit (`2026-12-17`): `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` (`e3eaf5b8`, v1.4.2, patches `0077..0093`, Apache-2.0), `nickharris808/certhead` (Apache-2.0), and `avifenesh/drinkme` (Apache-2.0) / `Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw` (MIT)

---

## 1. Starting Point, User Constraints & Target Objectives

### 1.1 Certified `S4 Golden` Baseline (`2026-12-17`)
- **Weights (`95.98 GiB/rank`):** Lossless `1214` `MXFP8/BF16` spine + `BF16` `lm_head` + lossless 3-layer `DSpark` (`MXFP8` dense + `MXFP4` experts + `BF16` head) + Stage-B Water-Fill routed experts (`1,283` `MXFP4` + `8,424` `3.0b MUL1` + `5,653` `2.0b MUL1`) + NVMe `FP8` Engram (`94.42 GiB/rank`).
- **Measured Silicon Performance:**
  - Verify step latency: `M=1: 36.85 ms`, `M=2: 42.6 ms`, `M=4: 51.07 ms`, `M=6: 57.5 ms` (`~4.13 ms/extra row`); 3L `DSpark` draft: `W3: 6.79 ms`, `W5: 7.38 ms`.
  - Decode (`c=1` / `c=4`): Code `T=0` `59.68` / `100.06 tok/s`; Prose `T=0` `36.66` / `79.07 tok/s`; `337`-line copy-edit `147.53 tok/s`.
  - Cold Prefill: `32K` `2,456.66 tok/s`, `128K` `2,357.8 tok/s`, `256K` `2,185.1 tok/s`; `3/3` needles through `412.8K` (`0.933s` warm TTFT at `256K`).
  - `50-min c=4` Golden Soak: `100/100` items committed (`65.64 tok/s`), `100.0%` (`801/801`) DSML validity, `0.0 MiB` swap growth, `5.84 GiB` min `MemAvailable`.
- **Two Open Gaps to Close in `v3.0`:**
  1. **Single-stream decode speed** — especially prose (`36.7 tok/s`) and per-round fixed overhead (`36.85 ms` M=1 + `6.79–7.38 ms` DSpark). Code inspection of `0080-lossless-dspark-round-graph.patch:347` confirmed that **DSpark currently calls the full `0.617 GiB` `BF16` `lm_head` every round**, meaning each speculative round reads `BF16` `lm_head` **twice** (`~3.2 ms` target + `~3.2 ms` drafter ≈ `6.4 ms/round`).
  2. **External quality benchmark** — `S3-1` KL (`0.0065` vs Stage-B, `0.0209` vs Stage-A) only measured internal parity, not distance to **native `deepseek-ai/DeepSeek-V4.1-Flash-1214`** (where `Avifenesh 2.8 bpw` scores `0.0158` native-1214 panel KLD and `sudoingx 2.8 bpw` scores `0.0168`).

### 1.2 Jeff's Operating Envelope (Widens the Design Space)
- **Context ceiling:** `256K` is sufficient for daily use; **`512K`** is the maximum needed (`1M` is NOT required).
- **Concurrency:** `c <= 4` streams maximum (`PARALLEL=4`).
- **Quality first:** Lossless `MXFP8` spine + exact target distribution remain the default. No lossy `EXPERT_TOPP` dropping, no lossy dense spine replacement unless explicitly opted into as a secondary mode after native quality proof.
- **Engine decision:** Stay on **TensorFold-Surgical** (`Zig + CUDA`). Do **not** port `ds41-fast` (structurally TP4, lossless-only, no `MUL1` kernels) and do **not** revert to `vLLM` (slower prefill, tighter UMA/context ceiling, weaker vision isolation).

### 1.3 Non-Negotiable Iron Laws & Adopted GB10 Operating Rules
1. **Zero `sudo`, zero NFS, zero laptop-WiFi bulk transfers** (all cluster staging uses `msi -> asus` over `200GbE` CX7 `10.1.1.11 -> 10.1.1.10`, and NAS archives use `msi` wired `10GbE` `enP7s7`).
2. **Unified-RAM Zero-Swap Iron Law:** `0.0 MiB` progressive swap growth across every benchmark and soak (`--memory=118g --memory-swap=118g` + vision `--memory=6g --memory-swap=6g`), `MemAvailable >= 4.0 GiB` post-boot (`>= 5.0 GiB` preferred after `512K` sizing).
3. **Zero-Spill & Clean Sanitizer Law:** Every new/modified `.cu` kernel must compile with `0 B` stack frame / `0 B` spill stores / `0 B` spill loads on `sm_121a` (`ptxas -v`) and pass `compute-sanitizer --tool memcheck/racecheck/synccheck` with `0` errors.
4. **Apache-2.0 License Firewall:** Every adapted idea or dependency must be permissive (`Apache-2.0` / `MIT` / `BSD`), credited in `dsv41-tensorfold-a/NOTICE`, and pass `tests/test_license_firewall.py`. (`nickharris808/certhead`, `MiaAI-Lab`, `sudoingx`, and `avifenesh/drinkme` are all `Apache-2.0`; `knapcio/ds41-fast` is `MIT`.)
5. **Protected Rollback Tag:** Never overwrite `dsv41-tf-surgical:golden` during development. Build candidate tags (`:v3-1`, `:v3-2`, ...) and tag the existing `S4` image as `dsv41-tf-surgical:golden-s4` before any final promotion.
6. **Adopted GB10 Operational Hygiene (from `sudoingx/FINDINGS.md`):**
   - **Never run large file copies beside an active GPU job** (`FINDINGS #6` — caused hard Spark hangs).
   - **Never drop page cache while serving** (`FINDINGS #2` — Engram hot rows live in page cache; only evict prepared weights via `POSIX_FADV_DONTNEED` pre-boot).
   - **Compare builds in one session on alternating fresh boots** (`FINDINGS #24` — boot-to-boot spread is `~1.5%` from physical memory fragmentation). Log `/proc/buddyinfo` orders `9–12` before benchmark boots; if a box has been up for days and fragmented, warn the operator to compact/reboot before quoting tight A/B deltas.
   - **Keep `CONTEXT` and `POOL_TOKENS` exact multiples of `4096`** (MiaAI changelog warning: off-grid values trigger `MissingTritonVariant` / `CudaFailed 901` in `round.zig:bucketFor`).
   - **Always quote long-context decode on real documents**, never random-token prompts (`FINDINGS #21`).
7. **Known Dead Ends — Do NOT Retry Without a New Mechanism (`sudoingx/FINDINGS.md` & `ds41-fast/docs/design-notes.md`):**
   - `EXPERT_TOPP < 1.0` pruning (already tested & rejected in `S3-5`), `INT8` activations, top-64 Markov drafting, `PIECEWISE` graphs (`-19%`), `discard.global.L2` on dense scratch (corrupted greedy output in 5/234 requests), `cudaHostRegister` for weights/KV (`3.5×` Tegra uncached penalty), Rank-256 SVD on the *target* LM head (`18.8%` cert rate — use SVD on the *drafter* head only!), unconditional 2nd full drafter pass for tree branches (`-5.0%`), `DSpark` dense at `K4`/`K3` (hurts prose acceptance), and `wo_a` at `K4`.

---

## 2. Phased Execution Milestones (`V3-0` → `V3-5`)

> **Execution Discipline:** Execute **one milestone at a time**, write `reports/V3_<N>_*_report.md` + compact JSON receipts in `reports/receipts/v3_<N>/` (`< 1 MiB` total), and stop for silicon review before advancing.

---

### Milestone `V3-0` — External Quality Baseline, Apples-to-Apples Speed & `512K` Sizing (`asus + msi`, zero code changes)

**Goal:** Establish external quality ground truth against native `1214`, measure apples-to-apples speed against `sudoingx`/`MiaAI` on the exact same prompts, verify our exact `lm_head` + `DSpark` latency split, and test `512K` context sizing.

**Tasks:**
1. **Experiment C1 — Standard Quality Suites Through Live `:golden` (`asus:18402`):**
   - Run `HumanEval+` (`164`), `MBPP+` (`378`), and `IFEval` (`541`) with `sudoingx`'s settings (`temperature=0.0`, thinking off, `max_tokens=2048`, `c=4`; ~75–95 min wall time).
   - Pair per-item results via exact McNemar test against `/home/jeff/Projects/fable5/dgx-spark-deepseek-v41/data/evals/native_1214_openrouter/{humaneval,mbpp,ifeval}_native_scored.jsonl`.
   - Record prompt-template caveat if chat formatting differs from `sudoingx`'s client; report base/plus/strict/loose scores, `p`-values, and 2048-token truncation counts.
2. **Apples-to-Apples Speed & Repeat-Question Cache Baseline on `:golden`:**
   - Run `kit_bench.py` set `b` (code, prose, structured; 64-tok warmup, 9 reps, greedy, thinking off, 384 tok) to get direct comparison numbers alongside `sudoingx v2.1` (`100.5 / 54.3 / 142.9`) and `MiaAI exact` (`80.1 / 50.8 / 131.2`).
   - Run `sudoingx`'s single-user-message repeat-question layout (`[document + Q1]` then `[document + Q2]` in one user message, no separate system prompt) at `32K` and `128K` to measure whether `:golden` currently hits `0%` prefix cache on that layout (`BENCHMARKS.md:158`).
3. **Step-0 Profiling — Exact `lm_head` & `DSpark` Latency Breakdown:**
   - Extract exact per-component timings on `:golden` (`M=1` and `M=6`): target `BF16` `lm_head`, `DSpark` `BF16` `lm_head`, `DSpark` 3L `MXFP4` experts, `DSpark` 3L `MXFP8` dense, `FP8` Markov `W2`, and `hybridMoeDecode` (`MXFP4` hot + `MXFP8` shared + `MUL1` warm/cold + glue).
4. **Experiment G — `512K` Context Sizing Test:**
   - Two-boot comparison (`CONTEXT=1048576, POOL_TOKENS=1572864` vs `CONTEXT=524288, POOL_TOKENS=786432` — both exact multiples of `4096`; regenerate `rope.bin` / AOT only if required by `CONTEXT=524288`).
   - Record `MemAvailable` on `asus` and `msi` post-boot and after a `256K` cold prompt, plus `0.0 MiB` swap growth.

**Exit Gate (`reports/V3_0_external_baseline_report.md`):**
- `C1` paired McNemar table vs native `1214` (pass reference: no suite drops `> 1.0 pt` at `p < 0.05`).
- `kit_bench` set `b` 9-rep medians + repeat-question cache baseline logged.
- Measured millisecond denominator for target `lm_head`, `DSpark` `lm_head`, `DSpark` experts, and `hybridMoeDecode`.
- Decision on adopting `CONTEXT=524288` (`>= 1.0 GiB/rank` reclaimed with `0` regressions).

---

### Milestone `V3-1` — Upstream Hardening & Smoothness Rebase (`MiaAI-Lab 0077..0093`, v1.4.2)

**Goal:** Eliminate known upstream multi-stream CUDA races and host memory leaks, gain `21.7×` better concurrent streaming smoothness, and add content-keyed image caching + `SESSION_MARKS=1`.

**Tasks (`msi` build first, `asus` untouched until validated):**
1. **Fetch & Audit `MiaAI-Lab` `0077..0093` (`ref: e3eaf5b8`, Apache-2.0):**
   - Update `upstream/UPSTREAM_PIN.json` and `upstream/patches-upstream/` to include `0077..0093` (excluding any patch that conflicts with our Apache-2.0 license firewall — verify all are Apache-2.0).
   - Priority patches to verify cleanly applied:
     - `0079` (`TensorFold#9460`): await deferred mHC coefs before `ced_stash` + per-stream `PlainBlas` workspaces (fixes token-0 loops, cache poisoning, concurrent hangs).
     - `0080` (`#215`): bound DeepSeek-V4.1 row & decode host program caches (fixes multi-hour host RAM leak).
     - `0083` & `0084`: RoCE boot barrier & bounded RoCE send-ring waits.
     - `0077` & `0078`: adaptive prefill chunking (`PREFILL_PIECES=1`, `PREFILL_DECODE_ROWS=512`), `TCP_NODELAY`, immediate cancel on disconnect, bounded SSE pacer (`SSE_PACE=1`).
     - `0081`, `0082`, `0085`, `0086`, `0087`: multi-image `bias_vl` routing, video frame budget, EXIF orientation, Anthropic thinking budget default, withhold truncated unparseable tool call, bounded vision sidecar timeouts + `/health` vision status.
     - `0088`, `0090–0093`: content-keyed image prompt caching + `SESSION_MARKS=1` multi-mark snapshots.
2. **Rebase Our 5 Surgical Patches (`patches-surgical/`):**
   - Cleanly rebase our surgical patches (`0077..0081` → renumbered `0094..0098` in `patches-surgical/`) atop MiaAI `0001..0093`.
   - Build `dsv41-tf-surgical:v3-1` on `msi` (`-Dsm=121`, `RUN_ZIG_TESTS=1`).
3. **Verification & Cluster Validation:**
   - `ptxas -v` `0`-spill audit on all `sm_121a` kernels + `compute-sanitizer` + `zig build test` + `test_license_firewall.py`.
   - Stream `:v3-1` to `asus` over CX7 (`10.1.1.11 -> 10.1.1.10`) during idle window.
   - Verify: `3/3` greedy SHA-256 bit-identical to `:golden`; `6/6` smoke checks (including multi-image + cached image turn); `C=2` interrupted prefill smoothness (`tools/smoothness.py` or equivalent); repeat-question cache test with `SESSION_MARKS=1`; `0.0 MiB` swap growth.

**Exit Gate (`reports/V3_1_upstream_rebase_report.md`):**
- `100%` `0`-spill kernels, `0` sanitizer errors, `0` license violations.
- `3/3` greedy SHA-256 identical to `:golden`; `0` speed regression on `kit_bench` set `b` (`within ±1.5%`).
- `C=2` interrupted decode freeze `< 1.0s`; multi-turn image prompt cache reuse verified; `SESSION_MARKS=1` repeat-question behavior documented.

---

### Milestone `V3-2` — Lossless Head & Lighter Drafter Breakthrough (`~5.5–6.5 ms/round` Saved, `0` Target Quality Loss)

**Goal:** Eliminate the double `BF16` `lm_head` read and lighten `DSpark` routed experts while keeping target greedy output **bit-exact** and target sampled distribution **100% unchanged**.

Execute and A/B-gate each sub-feature **individually** (build on `msi`, alternating-boot A/B on `asus + msi` against `:v3-1`):

#### `V3-2A` — Rank-256 Int8 SVD Drafter Head (Upgraded Experiment D, Part 1)
- **Design (from `ds41-fast/pack/build_svd_head.cu` & `docs/benchmarks.md:42-49`):**
  - Offline (during `prepare-rank` on `msi`), compute Rank-256 randomized SVD (`q=2` power iterations) of each rank's `BF16` `head.weight` (`[64640, 5120]`): store `U_int8 [64640, 256]` + per-row scale (`~16.5 MiB`) and `V_bf16 [256, 5120]` (`~2.5 MiB`) — **`~20–24 MiB/rank` total**.
  - Inside `DSpark` **only** (`dspark_emit.zig`), replace the full `0.617 GiB` `BF16` `head` matmul with: (1) `h @ V^T` (`[W, 256]`), (2) `U_int8` screen to find top-512 candidates per rank, (3) exact `BF16` rescore on top-512 rows, feeding the existing Markov/Gumbel/greedy draft pick.
- **Expected Gain:** Cuts `DSpark` head from `~3.1 ms` to `~0.16 ms` → **`~2.8–3.0 ms/round` saved** (`0` target quality change).
- **Gate:** Drafter top-1 agreement `>= 99.5%` vs full `BF16` drafter head; target greedy `3/3` SHA-256 identical to `:v3-1`; acceptance drop `<= 0.5 pp`; `>= 2.0 ms/round` saved at `W3` (kill if `< 1.0 ms`).

#### `V3-2B` — 3-bit `MUL1` `DSpark` Routed Experts (Experiment D, Part 2)
- **Design (from `sudoingx` README / `FINDINGS #17`):**
  - Quantize `mtp.0..2` (`3 × 128 = 384` small routed experts) from `MXFP4` to `3.0b MUL1` (`k2=6`) and dispatch them through TensorFold's existing `x3ld_epi` path inside `ROUND_GRAPH=1`.
  - **Keep `DSpark` dense projections lossless `MXFP8`** (never drop dense to `K4`/`K3`; `sudoingx` proved that hurts prose acceptance).
- **Expected Gain:** **`~1.1–1.3 ms/round` saved** (`~1.0 GiB/rank` smaller `DSpark` footprint; `0` target quality change).
- **Gate:** Target greedy `3/3` SHA-256 identical; prose & code acceptance drop `<= 1.0 pp`; `>= 0.8 ms/round` saved at `W3` (kill if `< 0.5 ms` or acceptance drops `> 1.0 pp`).

#### `V3-2C` — Per-Row INT8 Certified Exact Target LM Head (Experiment A)
- **Design (from `nickharris808/certhead` [Apache-2.0] & `ds41-fast/kernels/ds41_cert_int8_lmhead.cu`):**
  - Offline (in `prepare-rank`), per vocab row `v` (`64,640` rows/rank):
    - `scale_v = max|W_v| / 127`, `W8_v = round(W_v / scale_v)` (`int8`, `0.308 GiB/rank`), `wnorm_v = ||W_v||_2` (rounded up), and FP64-accumulated error bound `B_v = ||W_v - scale_v * W8_v||_2 * 1.001 + 6.5e-4 * ||W_v||_2 + 1e-35` (rounded up).
  - **Phase 1 (Greedy `T=0` generation & `T=0` draft verification only):**
    - Screen all `64,640` rows with `W8_v` (`c_v = scale_v * (W8_v · x)`), error `e_v = ||x|| * B_v + ||x - bf16(x)|| * wnorm_v * 1.002` (for BF16 TC screen), track `L = max_v (c_v - e_v)`, tighten `L` by rescoring the top coarse candidate first, keep all survivors with `c_v + e_v >= L` (deduped across `M` rows), fail-closed to full head on any non-finite value, and rescore survivors with the **exact same canonical BF16 dot routine** as the full head.
    - Keep full `BF16` head for `T > 0` sampling, `logprobs` / `scored_prompt`, and full-vocab readers.
  - **Phase 2 (`T > 0` top-64 nucleus certification):** Only pursue if Phase 1 clears `>= 1.0 ms` at `M=6` AND after auditing `sampling.cu` to confirm whether TensorFold's `nucleus-64` requires a full-vocab normalizer.
- **Expected Gain:** **`~1.5–1.7 ms/round` saved** at both `M=1` and `M=6` (`0 ULP` bit-exact).
- **Gate:** `0` argmax differences vs full `BF16` head across `>= 10,000` positions (including all `944` `R1` positions); `3/3` greedy SHA-256 identical; survivor histogram & fallback rate logged; `<= 0.35 GiB/rank` extra RAM; `0` spills; `0` sanitizer errors; `>= 40%` of measured Step-0 target head cost saved (kill if `M=6` saves `< 1.0 ms`).

#### `V3-2D` — Round-Cost Table Re-Calibration
- Delete stale `/cache/calib` and re-run `TF_DSV41_CALIB=zig` on the combined `:v3-2` build so the depth planner reflects the new `~5–6 ms` lighter `DSpark` and target head costs (`sudoingx FINDINGS #26`: re-measuring alone lifted code `+1.7%`).

**Exit Gate (`reports/V3_2_head_and_drafter_report.md`):**
- Target `M=1` step drops from `36.85 ms` to **`<= 35.0 ms`**, `M=6` drops from `57.5 ms` to **`<= 55.5 ms`**, and `DSpark W3/W5` drops from `6.79 / 7.38 ms` to **`<= 3.0 / 3.5 ms`** (combined **`>= 4.5 ms/round`** faster end-to-end).
- `3/3` greedy SHA-256 identical to `:golden`; `0.0 MiB` swap growth; `MemAvailable >= 5.0 GiB` (with `512K` sizing).

---

### Milestone `V3-3` — Prose Speculation & Small-M MoE Efficiency (`0` Quality Loss)

**Goal:** Lift single-stream prose throughput (`36.7 tok/s` baseline) and narrow the per-row MoE gap (`4.13 ms/row` vs `sudoingx`'s `3.16 ms/row`) without changing target weights or logits.

**Tasks (each sub-item A/B-gated independently on alternating fresh boots):**
1. **Experiment B — Sibling Drafts (`TF_DSV41_TREE`):**
   - Inspect TensorFold's existing `draft/tree.zig`, `lanes_siblings.zig`, and `draft/costs.zig` (`learn_row_costs`) inside the build container.
   - Check how `TF_DSV41_TREE` interacts with `MARKOV_FULL=2`, `DEPTH_JOINT=2`, `COPY_FIRST=1`, and whether `T > 0` verify uses shared-seed `(prefix, seed, pos)` exactness.
   - First A/B existing `TF_DSV41_TREE` values with zero code change on the `S2-5` decode matrix + `kit_bench` set `b`.
   - If `draft/costs.zig` prices sibling rows equal to chain rows, patch it to price siblings separately (`~1.46` new experts/layer vs `~3.08` for chain rows, `~2.0–2.5 ms` vs `~4.0 ms`).
   - Only if siblings pay, evaluate zero-drafter-pass Markov-only fork continuation (`ds41-fast/include/ds41_ytree_cont.hpp`).
   - **Gate:** `3/3` greedy SHA-256 identical; prose `c=1` `>= +5%` (kill if `< +3%`); code `c=1` and all `c=4` cells no worse than `-1%`; log `α`, tokens/round, rows/round, and sibling hit rate.
2. **Experiment E — 4-Weight Fitted Draft-Depth Model:**
   - Add opt-in fixed-depth round logging (`c`, top-1/top-2 margin `m_i`, top-1 prob `p1_i`, depth `d`, accepted `a`, cost table) in `sudoingx`'s format (`conflog`). Define feature extraction carefully for TensorFold's Gumbel/greedy draft path.
   - Fit `p_i = sigmoid(w0 + w1*z_i + w2*m_i + w3*logit(p1_i))` offline using `/home/jeff/Projects/fable5/dgx-spark-deepseek-v41/scripts/dspark/fit_draft_features.py` (never reuse `sudoingx`'s `.npz` weights!).
   - Wire into depth planner **only if** offline replay shows `>= +1.0%` prose gain (kill if `< +1.0%`).
3. **`0079` Mixed-Tier MoE Decode Micro-Optimizations (attacking `4.13 ms/row`):**
   - **Launch/fusion cleanup:** Fuse `mul1_remap` into `routeExact` and `hybrid_add` into `x3ld_epi.down` (eliminating `80` small launches/step in `hybridMoeDecode`).
   - **L2 cache hints (`ds41-fast` Gate 3, `0 ULP`):** Audit `release_experts.cu` and `release_proj.cu` for `L2::evict_first` on routed `MXFP4` weights and `L2::evict_last` on `MXFP8` `shared_experts` + router gate (never use `discard.global.L2` on dense scratch!).
   - **Hybrid 1-bit / 2-bit `UE8M0` Scale LUT (`ds41-fast/docs/benchmarks.md:18`, `0 ULP`):** Pack the `1,283` Hot `MXFP4` experts' `UE8M0` scales (6.48× smaller scale bytes, `+8.2%` faster MXFP4 MoE on GB10). Keep only if alternating-boot A/B shows measurable end-to-end gain.
   - **Gate:** `0` spills, `0` sanitizer errors, `3/3` greedy SHA-256 identical; keep only sub-changes that show positive net gain on alternating boots.

**Exit Gate (`reports/V3_3_prose_and_moe_report.md`):**
- Prose `c=1` decode lifted meaningfully (target **`>= 45–50 tok/s`** on `S2-5` / **`>= 52–56 tok/s`** on `kit_bench` set `b`), code `c=1` **`>= 70+ tok/s`** (`S2-5`) / **`>= 90+ tok/s`** (`kit_bench` set `b`), `M=6` verify step **`<= 51–53 ms`**, with **zero quality change** (`3/3` SHA-256 identical).

---

### Milestone `V3-4` — Native-1214 Panel KLD (`C2`) & Quality-Ceiling Decision (Stage-C / Opt-In Fast Pack)

**Goal:** Measure our exact KL divergence against native `1214` on the community's standard `246,855`-position panel, and decide with hard numbers whether Stage-B weights are already best-in-class or worth a Stage-C expert re-allocation.

**Tasks:**
1. **Experiment C2 — Native-1214 Panel KLD (`conversations_1214_panel.jsonl`):**
   - Check whether full official `1214` routed shards `03..42` are available on NAS (`/mnt/llamas/`) or need a temporary reference pass (`sudoingx/scripts/quantize/p4_kld.py` or `ds41-fast/tools/golden_teacher_1214.py` — note `golden_teacher_1214.py` runs layer-by-layer in `8.4 GB` RSS / `3.8 GB` VRAM!).
   - Write a clean adapter overlaying our Stage-B pack (`lossless MXFP8/BF16 spine + 1,283 MXFP4 + 8,424 3b MUL1 + 5,653 2b MUL1`) onto the reference scorer and produce the 8-domain KLD / p99 / Top-1 table directly beside:
     - `Avifenesh 2.8 bpw` (`0.0158` native-1214 / `0.0146` 199-conv)
     - `sudoingx 2.8 bpw` (`0.0168` / `0.0158`)
     - `Mia-AiLab v3 2.9 bpw` (`0.0225` / `0.0216`)
2. **Data-Driven Decision Gate (Pause for Jeff's Sign-Off):**
   - **Branch 1 (Already Best-in-Class):** If our Stage-B + lossless spine scores `<= 0.0150` native-1214 KLD → **freeze Stage-B weights** and proceed straight to `V3-5`.
   - **Branch 2 (Stage-C Expert Upgrade — Highest Quality Possible on 2 Sparks):** If Stage-B trails Avifenesh (`> 0.0158`) because early layers (`L0..19`, carrying 88% of KL) hold 2-bit Cold experts or unguarded super-experts, author a **Stage-C** allocation combining:
     1. Our **100% lossless `MXFP8` spine + `BF16` head**;
     2. **`per_token_share × layer_sensitivity`** allocation with explicit **super-expert protection** (`sudoingx FINDINGS #13–#14`);
     3. **SwiGLU `w2` (`down_proj`) `+1` bit staircase** (`avifenesh/drinkme`) leveraging the separate `k2_g`, `k2_u`, `k2_d` arrays our `0079` kernel already supports.
   - **Branch 3 (Experiment F — Opt-In "Fast Pack" with EXL3 K5 Dense Spine):** **DO NOT build by default.** Only consider as a secondary serving profile if Jeff explicitly wants another `~4–6 ms/round` after `V3-2 + V3-3` AND accepts the measured KLD cost on `C1 + C2`. (Skip K5 head completely if `V3-2C` `CertHead` landed!)

**Exit Gate (`reports/V3_4_native_kld_and_weights_report.md`):**
- Published comparison table of our build vs `Avifenesh`, `sudoingx`, and `Mia-AiLab` on the same native-1214 panel, plus explicit decision on Stage-B vs Stage-C.

---

### Milestone `V3-5` — Poteto Diet, Full Shootout vs `S4 Golden` & `golden-v2` Promotion (`asus + msi`)

**Goal:** Strip any rejected experimental flags, certify the final candidate head-to-head against `dsv41-tf-surgical:golden-s4`, archive cleanly to NAS, and promote.

**Tasks:**
1. **Poteto Diet & Attribution Audit:**
   - Remove any dead experimental branches/knobs that failed kill-gates in `V3-2`/`V3-3`.
   - Update `dsv41-tensorfold-a/NOTICE` with all new attributions (`MiaAI-Lab v1.4.2` Apache-2.0, `nickharris808/certhead` Apache-2.0, `knapcio/ds41-fast` MIT, `sudoingx/dgx-spark-deepseek-v41` Apache-2.0, `avifenesh/drinkme` Apache-2.0 if used).
   - Run `ptxas -v` `0`-spill audit, `compute-sanitizer`, and consolidated `pytest` (`test_license_firewall.py` + `Z3` formal proofs updated for any new invariants, e.g., `CertHead` bound/fail-closed + `512K` multiple-of-4096 invariant).
2. **Alternating-Boot Head-to-Head Shootout (`:v3-final` vs `:golden-s4`):**
   - `kit_bench.py` set `b` (code / prose / structured, 9 reps)
   - `S2-5` decode (`c=1, 2, 4`) & prefill (`2K–256K`) matrix
   - `M6-4` 20-task hard intelligence battery (target: `>= 17/20`, wall-clock **`<= 300s`** — beating `S3`'s `358.7s`!)
   - `64K–256K` needle ladder + repeat-question cache test + multi-image vision OCR + idle unload
   - `C1` suites (`HumanEval+`, `MBPP+`, `IFEval`) if any target weights changed (skipped if greedy SHA-256 is 100% bit-identical to `V3-0`'s `C1` run!)
   - Continuous `50-min c=4` Golden Soak (`>= 100/100`, `100%` DSML, `0.0 MiB` swap, `< 78°C`, `0` errors)
3. **Safe Promotion & Wired NAS Archive:**
   - Tag current `S4` image as `dsv41-tf-surgical:golden-s4` on both `asus` and `msi` (rollback safety).
   - Promote verified image to `dsv41-tf-surgical:golden` (identical SHA-256 on both Sparks), update `scripts/launch_tf_tp2.sh` and `systemd/dsv41-tf-rank{0,1}.service`, verify 3-way `switch_cluster_mode.sh` round-trip (`0.0 MiB` swap drift), and archive any new prepared/SVD/CertHead artifacts to wired `nas-lan` (`enP7s7`, GPUs stopped, `SHA256SUMS` verified).

**Exit Gate (`reports/V3_5_golden_v2_certification_report.md`):**
- Clear win over `S4 Golden` on decode speed, `M6-4` wall-clock, concurrent smoothness, and UMA margin, with `0` quality regression, `0.0 MiB` swap drift, `0` spills, and `100%` `pytest` pass.

---

## 3. Quick-Start Summary for the Next Session

| Order | Milestone | Core Focus | Expected Impact | Risk to Target Output |
|---:|---|---|---|---|
| 1 | **`V3-0`** | `C1` suites vs native + `kit_bench` + `Step-0` profile + `512K` sizing (`Exp G`) | External quality ground truth + `+1.2–1.5 GiB` UMA margin | None |
| 2 | **`V3-1`** | Rebase `MiaAI 0077..0093` (v1.4.2) | Fixes CUDA races & host RAM leak; `21.7×` smoother `C=2`; image cache + `SESSION_MARKS` | None (greedy bit-exact) |
| 3 | **`V3-2`** | Rank-256 SVD drafter head + 3b `DSpark` experts + `CertHead` (`Exp D+A`) + recalib | **`~5.5–6.5 ms/round` saved** (`~10–14%` faster decode across all domains) | None (greedy `0 ULP` exact) |
| 4 | **`V3-3`** | `TF_DSV41_TREE` siblings (`Exp B`) + 4-wt depth (`Exp E`) + `0079` MoE cleanup | **`+5–10%` prose** + tighter small-M MoE latency | None (greedy bit-exact) |
| 5 | **`V3-4`** | `C2` native-1214 panel KLD + Stage-B vs Stage-C (`drinkme`-style) decision | Proves/improves 2-Spark quality leadership | Gated by `C1+C2` & user sign-off |
| 6 | **`V3-5`** | Poteto diet, alternating-boot shootout, NAS archive & `golden` promotion | Certified daily driver with `:golden-s4` rollback | Full certification gate |

**First action for the new session:** Start at **`V3-0`** on live `http://100.73.4.119:18402/v1` (zero builds, zero cluster disruption). Do not touch `dsv41-tf-surgical:golden` until `V3-0` receipts are recorded.
