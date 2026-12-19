# Milestone `V3-1` Report — Upstream Hardening & Smoothness Rebase (`MiaAI-Lab 0077..0093`, `v1.4.2`)

- **Date:** `2026-12-17`
- **Plan Reference:** [`../PLAN_A_V3.md`](../PLAN_A_V3.md) (`v3.0`, Milestone `V3-1`)
- **Candidate Image:** `dsv41-tf-surgical:v3-1` (`sha256:662bafa54bc461556741ce2b74922d0465c80d259e95b48450c4a83dc6c9635c` — identical on `asus` & `msi`)
- **Protected Baseline (Untouched):** `dsv41-tf-surgical:golden` (`sha256:1d1da3463a6759f08c46d1749a7b54d7d5247d1b502d00204a7119ea5a90564e`) + original `cec8eccb...` / `7edf0825...` prepared caches intact for instant rollback
- **Upstream Pin:** `ashhart/TensorFold @ 83b5b7f1` + `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks @ e3eaf5b8` (`v1.4.2`, `92` Apache-2.0 patches `0001..0088, 0090..0093`) + `5` rebased surgical patches (`patches-surgical/0094..0098`)
- **Raw Receipts Directory:** [`receipts/v3_1/`](receipts/v3_1/) (`17.5 KiB` total across 4 compact JSON receipts, `< 1 MiB` git budget)

---

## 1. Executive Summary & Exit-Gate Scorecard

| Gate / Deliverable | Exit Bar | Measured Silicon Result | Verdict | Receipt |
|---|---|---|:---:|---|
| **Upstream Audit & Rebase (`0001..0093` + `0094..0098`)** | `0` AGPL violations, clean rebase, `RUN_ZIG_TESTS=1` | `92` MiaAI `v1.4.2` patches (`e3eaf5b8`) + `5` rebased surgical patches (`0094..0098`, including `prepare_rank.zig` `image_bias` wiring); `test_license_firewall.py` `3/3` PASS (`0` violations); `5/5` Zig test suites PASS | **PASS** | `v3_1_build_and_audit_receipt.json` |
| **Zero-Spill `ptxas -v` & `compute-sanitizer`** | `100%` `0`-spill on `sm_121a`, `0` sanitizer errors | **`51/51` kernels `0 B` stack / `0 B` spill stores / `0 B` spill loads**; `memcheck 0` / `racecheck 0` / `synccheck 0` errors & hazards | **PASS** | `v3_1_build_and_audit_receipt.json` |
| **CX7 Staging & `512K` Boot (`asus + msi`)** | Identical SHA-256, `44/44` prepared hits, `0 B` WiFi, `MemAvail >= 5.0 GiB` | `44/44` `verify-prepared` (`image_bias=true`, `95.98 GiB/rank`); streamed `:v3-1` (`160s`) + new `r0` cache (`149s`) over CX7 `10.1.1.11 -> 10.1.1.10`; booted `512K` in `49s` with **`10.94 / 10.84 GiB`** `MemAvailable` | **PASS** | `v3_1_build_and_audit_receipt.json` |
| **`3/3` Greedy SHA-256 & `kit_bench` Set `b` Parity** | `3/3` bit-identical to `:golden`; `0` speed regression (`within ±1.5%`) | **`3/3` exact SHA-256 match** (`58c4d5028720` / `e965c3d92eba` / `83178f830b95`, `9/9` identical); **FASTER on all 3 domains:** Code **`67.08`** (`+1.21%`), Prose **`37.50`** (`+1.33%`), Structured **`94.21`** (`+1.06%`) tok/s | **PASS** | `v3_1_kit_bench_and_sha_parity_receipt.json` |
| **`6/6` Smoke + Multi-Image `bias_vl` + `0088` Image Cache** | `6/6` PASS, `/health` vision ok, image cache reuse + idle unload | **`6/6` PASS:** `/health` `"vision":"ok","version":"1.4.2"`; thinking + parallel DSML + `64K` cache (`99.94%`, `0.72s`); **2-image `bias_vl` `2/2` OCR**, Turn 2 cached **`3,520/3,575` (`98.46%`, `8.01s → 0.90s`, `8.9×` faster)**, Turn 3 swapped-image invalidation (`cached=0`, exact new OCR), `idle: weights unloaded` (`msi 6.94 → 7.84 GiB`) | **PASS** | `v3_1_smoke_vision_and_smoothness_receipt.json` |
| **`C=2` Interrupted Prefill Smoothness (`tools/smoothness.py`)** | Max decode freeze **`< 1.0 s`** (`< 1000 ms`), `0` errors | **`interrupted_c2` max freeze = `512.7 ms` (`0.513 s`, HALF the gate!)**, P50 `30.1 ms`, P99 `373.4 ms`, `0` errors; `steady_c2` P99 `78.3 ms` (`61.3 tok/s`); `tool_stream` P99 `72.4 ms` (`343` deltas) | **PASS** | `v3_1_smoke_vision_and_smoothness_receipt.json` |
| **`SESSION_MARKS=1` Repeat-Question Cache & Zero-Swap** | Document behavior vs `V3-0` `0.0%` baseline; `0.0 MiB` swap growth | **Breakthrough (`0.0% → 97.8%–99.4%`):** `46.8K` single-user **`97.84%`** (`20.26s → 0.86s`, **`23.6×`** faster), `177.8K` single-user **`99.43%`** (`81.58s → 1.11s`, **`73.5×`** faster), `46.9K` shared-system **`97.85%`** (`20.13s → 0.87s`); **`0.0 / 0.0 MiB` swap growth** | **PASS** | `v3_1_session_marks_repeat_cache_receipt.json` |

---

## 2. Upstream Patch Rebase & Build Verification

1. **Upstream Pin Updated (`e3eaf5b8`, `v1.4.2`):**
   - Updated [`upstream/patches-upstream/`](../upstream/patches-upstream/) (`92` patches: `0001..0088` and `0090..0093`; `0089` does not exist upstream), [`upstream/UPSTREAM_PIN.json`](../upstream/UPSTREAM_PIN.json), [`upstream/Dockerfile`](../upstream/Dockerfile), [`NOTICE`](../NOTICE), and [`upstream/tools/vision/`](../upstream/tools/vision/) (`vision_encoder.py` `{"ping": true}` health check + `image_processor.py` EXIF orientation).
   - Verified priority fixes active in boot logs:
     - `0079` (`TensorFold#9460`): `plain_blas: cuBLASLt BF16 Tensor Core GEMM enabled (4x8 MiB per-stream workspaces)` + deferred mHC await before `ced_stash`.
     - `0080` (`#215`): bounded DeepSeek-V4.1 row & decode host program caches.
     - `0081`: native `moe.bias_vl` loaded on both ranks (all `40` backbone layers).
     - `0083` & `0084`: RoCE boot barrier & bounded send-ring waits.
     - `0077` & `0078`: `PREFILL_PIECES=1`, `PREFILL_DECODE_ROWS=512`, `TCP_NODELAY`, `SSE_PACE=1`.
     - `0087`, `0088`, `0090–0093`: `/health` vision status, content-keyed image prompt caching, and `SESSION_MARKS=1` multi-mark snapshots.
2. **Surgical Patches Rebased & Renumbered (`0094..0098`):**
   - `0094-hybrid-surgical-plan-and-prepared.patch` (updated `prepare_rank.zig` to read `image_opts.fromEnv()` / `--image-bias` and pass `image_bias` into both `plan.build` and `prepared.keyFor` for `0081` compatibility)
   - `0095-lossless-mxfp8-bf16-spine-rms-l2pf.patch`
   - `0096-mixed-tier-moe-decode-and-qmma-prefill.patch`
   - `0097-lossless-dspark-round-graph.patch`
   - `0098-dsv41-logprobs-and-hybrid-expert-topp.patch`
3. **Launcher Adopted `512K` Defaults & Rollback-Safe Knobs ([`scripts/launch_tf_tp2.sh`](../scripts/launch_tf_tp2.sh)):**
   - Updated defaults to `CONTEXT=524288, POOL_TOKENS=786432` (approved in `V3-0`).
   - Added optional `PREFILL_PIECES`, `PREFILL_DECODE_ROWS`, `SSE_PACE`, and `SESSION_MARKS` knobs emitted only when non-empty so rolling back to `:golden` never fails strict environment validation.
4. **Prepared Caches & CX7 Staging:**
   - Built `image_bias=true` prepared rank caches (`95.98 GiB/rank`, `44/44` files) in new hash subdirs (`96f77e1a...` on Rank 0, `d1844dcb...` on Rank 1) alongside `:golden`'s untouched `cec8eccb...` / `7edf0825...`.
   - Streamed `:v3-1` (`160s`) and `96f77e1a...` (`149s`) over 200GbE CX7 (`10.1.1.11 -> 10.1.1.10`, `0 B` WiFi, GPUs idle).

---

## 3. Greedy Bit-Exactness & `kit_bench.py` Set `b` Speed Parity

| Prompt (`384 tok`, `9` reps, idle) | `:golden` (`V3-0`) | **`:v3-1` (`512K` + `v1.4.2`)** | Delta | `9/9` Identical | Server Token SHA (`:golden` vs `:v3-1`) |
|---|---:|---:|---:|:---:|---|
| **Code** | `66.28 tok/s` | **`67.08 tok/s`** (`56.03`, `66.68–67.41`) | **`+1.21%`** | `true` | `58c4d5028720 == 58c4d5028720` (**EXACT**) |
| **Prose** | `37.01 tok/s` | **`37.50 tok/s`** (`37.08–37.60`) | **`+1.33%`** | `true` | `e965c3d92eba == e965c3d92eba` (**EXACT**) |
| **Structured** | `93.22 tok/s` | **`94.21 tok/s`** (`93.05–94.75`) | **`+1.06%`** | `true` | `83178f830b95 == 83178f830b95` (**EXACT**) |

Zero speed regression (`+1.06%` to `+1.33%` faster across all three prompts) and **`3/3` bit-identical greedy token SHA-256** to `:golden`.

---

## 4. `C=2` Interrupted Prefill Smoothness (`tools/smoothness.py`)

Measured with `MiaAI-Lab/tools/smoothness.py` (`PREFILL_PIECES=1`, `PREFILL_DECODE_ROWS=512`, `SSE_PACE=1`):

| Suite | Streams | Agg `tok/s` | P50 Gap | P95 Gap | P99 Gap | **Max Freeze** | `> 500 ms` Stalls | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`interrupted_c2`** (`+17.8K` & `3×3.1K` cold disruptors) | `2` | `27.4` | `30.1 ms` | `333.4 ms` | `373.4 ms` | **`512.7 ms` (`0.513 s`)** | `3` | **`0`** |
| **`steady_c2`** | `2` | `61.3` | `24.3 ms` | `73.4 ms` | `78.3 ms` | `287.1 ms` | `0` | **`0`** |
| **`tool_stream`** (`343` incremental tool deltas) | `1` | `39.7` | `20.0 ms` | `63.2 ms` | `72.4 ms` | `141.9 ms` | `0` | **`0`** |

Clears the `< 1.0 s` max interrupted decode freeze exit bar by nearly `2×` (`0.513 s`) with zero errors.

---

## 5. Multi-Image `bias_vl` (`0081`), Content-Keyed Image Caching (`0088`) & `SESSION_MARKS=1` (`0090–0093`)

### 5.1 Multi-Image + Patch `0088` Content-Keyed Image Prompt Caching
- **Turn 1 (Cold 2-image before 3K text, `3,534` tok):** `cached=0`, `8.01s`, exact `2/2` OCR (`V31-IMG-ALPHA-8841`, `V31-IMG-BETA-2907`).
- **Turn 2 (Multi-turn follow-up on same 2 images, `3,575` tok):** **`cached=3,520` (`98.46%` — both images + text reused!)**, **`0.90s`** (**`8.9×` faster**), exact recall (`V31-IMG-BETA-2907`).
- **Turn 3 (Swap Image B → Image C, `3,534` tok):** **`cached=0` (`0.0%`)**, `2.53s`, exact new `2/2` OCR (`V31-IMG-ALPHA-8841`, `V31-IMG-GAMMA-5519`) — proving content-keyed invalidation prevents stale KV reuse when image bytes change.
- **Vision Idle Unload:** `dsv41-tf-vision` logged `idle: weights unloaded` cleanly; `msi` `MemAvailable` recovered `6.94 → 7.84 GiB` (`0.0 MiB` swap growth). *(Implementation note: per `kv/vision_pieces.zig`, session snapshots never cut strictly inside an image span and require `>= 1024` tokens, so images placed at the very end of a short `< 1024`-tok turn fall back to the pre-image text prefix, while images followed by text or multi-turn history cache in full.)*

### 5.2 `SESSION_MARKS=1` Repeat-Question Cache (`V3-0` vs `V3-1`, Real Documents)

| Layout & Depth | `:golden` (`V3-0`, no marks) Cached / TTFT | **`:v3-1` (`SESSION_MARKS=1`) Cached / TTFT** | TTFT Speedup | Server Cache Diagnostic |
|---|---|---|---:|---|
| **Single-user `46.8K`** (`[doc + Q1]` → `[doc + Q2]`) | `0 / 46,755` (`0.0%`) / `20.26s` | **`45,744 / 46,755` (`97.84%`) / `0.860s`** | **`23.6×`** | `cache=between_marks at=46592 lost=848` |
| **Single-user `177.8K`** (`[doc + Q1]` → `[doc + Q2]`) | `0 / 177,823` (`0.0%`) / `81.58s` | **`176,816 / 177,823` (`99.43%`) / `1.110s`** | **`73.5×`** | `cache=between_marks at=177664 lost=848` |
| **Shared-system `46.9K`** (`system: doc`, `user: Q1/Q2`) | `0 / 46,881` (`0.0%`) / `20.13s` | **`45,872 / 46,881` (`97.85%`) / `0.867s`** | **`23.2×`** | `cache=between_marks at=46848 lost=976` |

**Unified-RAM Zero-Swap Telemetry (across entire `V3-1` suite including `177.8K` cached session):**
- `asus`: post-boot `10.94 GiB` → post-suite `8.88 GiB` | **`0.0 MiB` swap growth**
- `msi`: post-boot `10.84 GiB` → post-suite `7.84 GiB` | **`0.0 MiB` swap growth**

---

## 6. Live Cluster Handover State & Review Gate Before `V3-2`

- **Currently Live on `asus:18402` + `msi:18950`:** `dsv41-tf-surgical:v3-1` (`CONTEXT=524288`, `POOL_TOKENS=786432`, `PREFILL_PIECES=1`, `PREFILL_DECODE_ROWS=512`, `SSE_PACE=1`, `SESSION_MARKS=1`, `MemAvailable = 8.88 / 7.84 GiB`, `0.0 MiB` swap growth). Protected `dsv41-tf-surgical:golden` and its prepared caches remain completely untouched on both Sparks for instant rollback.
- **Ready for Silicon Review:** Approve `V3-1` exit gate to advance to **`V3-2`** (`V3-2A` Rank-256 Int8 SVD Drafter Head + `V3-2C` Per-Row INT8 Certified Exact Target LM Head + `V3-2D` Round-Cost Recalibration, skipping `V3-2B` per `V3-0` approval).
