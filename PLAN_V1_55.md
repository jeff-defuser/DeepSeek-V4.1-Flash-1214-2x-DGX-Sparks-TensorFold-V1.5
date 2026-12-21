# `PLAN_V1_55.md` — Selective TensorFold 1.4.7 Borrow Plan (Revised)

- **Repo / Stack:** `dsv41-tensorfold-a` (`TensorFold-Surgical`, `2× NVIDIA DGX Spark`: `asus` Rank 0 + `msi` Rank 1)
- **Live Baseline:** `dsv41-tf-surgical:v1.54` (`sha256:41321e0337e3…`)
- **Engine Base:** `ashhart/TensorFold@83b5b7f186570f74066f31454b43f499d54a8628` (Dec 12, 2026; between v1.4.2 and v1.4.3)
- **Current Patch Stack:** 103 MiaAI upstream patches (92 `v1.4.2` patches `0001..0088` + `0090..0093`, plus 11 `v1.5.2` cherry-picks) + 15 surgical patches (`0094..0108`) = 118 patches.
- **Upstream Reference:** `ashhart/TensorFold@v1.4.7` (tag Dec 19, 2026; Apache-2.0). There are 6,773 commits from our pinned base through `v1.4.7` (`v1.4.3..v1.4.7` alone is 6,225).
- **Rollback Images:** `:v1.54`, `:v1.53`, `:v1.52-lean`, `:v3-6-cert-t`, `:golden` (verified present on both Sparks on Dec 21). `README.md` still lists `:golden-s4`, which is not present on either host; remove that claim or restore the tag before relying on it.
- **Status:** **Promoted & Certified (`dsv41-tf-surgical:v1.55` + `TF_DSV41_CUDA_FUSE_DEC=1` live on `asus:18402` + `msi:18950`, Dec 21, 2026)** — see [`reports/V1_55_selective_147_ports_report.md`](reports/V1_55_selective_147_ports_report.md). Full `M6-4` (`max_tokens=8192`) + 30-min `c=4` soak passed on **both** `TF_DSV41_CUDA_FUSE_DEC=0` (`481.66 s`, `83.22 tok/s`) and `=1` (`459.13 s`, `85.21 tok/s`, `7/7` exact SHA-256 parity, `0` errors); `=1` is now promoted in live systemd units and `launch_tf_tp2.sh`.

---

## Hard Rules

- Keep **Stage-C `C1-A`** weights (`Native-1214 KLD = 0.015441`), `EXPERT_TOPP=""` (unpruned `1.0`), `CertHead` defaults, and `ABLIT_SCALE=0` default.
- Keep surgical patches `0094..0108` intact; do not replace them with upstream equivalents.
- Keep **0 `AGPL-3.0`** code. The license firewall test is part of the release gate; `PLAN_V1_55.md` and `hf-release/README.md` are allowlisted only because they state the ban policy. All 55 tests must pass before Phase 0 starts and after every port.
- Do **not** wholesale-rebase onto `v1.4.7`. Selective ports only. A scratch `83b5b7f` worktree with all 118 current patches applied showed only `e0e068ae2` passed `git apply --check` cleanly; all V1.55 ports need manual adaptation. Reproduce and save the apply-check matrix as a Phase 0 receipt.
- Performance and behavior changes start **default-off / opt-in** behind their env flag where upstream provides one. Bit-exact ports without an upstream flag (router glue pairing, security fixes, auditor) are gated by the staging A/B kill-gate instead.
- Keep current `:v1.54` image and both Sparks' rollback systemd units untouched. Live `:18402` switches only after all certification gates pass.
- Both Sparks are single-tenant for 128 GiB UMA: never run staging and live model containers at the same time. Stage by switching the whole cluster to the staging image with live stopped, then roll back if gates fail.
- Record every borrowed upstream commit SHA, license, and adapted patch in `upstream/UPSTREAM_PIN.json` and `NOTICE`.

---

## Current Live Baseline (Reference for A/B)

- **Topology:** Rank 0 `asus` (`10.1.1.10`, API `:18402`), Rank 1 `msi` (`10.1.1.11`, follower + vision sidecar `:18950`), TP=2 over dual 200 Gb/s CX7 RoCEv2.
- **Model:** DeepSeek-V4.1-Flash-1214, Stage-C `C1-A` hybrid (lossless MXFP8/BF16 spine + 1,520 MXFP4 hot experts + 13,840 Avifenesh `MUL1` experts), 98.5 GiB prepared weights/rank + 94.42 GiB NVMe Engram/rank.
- **Serving profile:** `CONTEXT=327680`, `POOL_TOKENS=1048576` (FP8 MLA KV pool), `PARALLEL=4`, `MAX_TOKENS=32768`, `REASONING_EFFORT=high`, DSpark drafting, CertHead (`CERT_HEAD=1`, `CERT_HEAD_SAMP=1`), `DSPARK_INT4_HEAD=1`, `MARKOV_FULL=2`, `MARKOV_FP8=1`, `ROUTER_GROUP_ROT=1`, `ADAPT_BYPASS=4`, `MODEL_STUB` + prepared-only boot + `PREPARED_VERIFY=1`.
- **Memory:** post-boot `MemAvailable` 10.01 GiB (`asus`) / 9.75 GiB (`msi`) per V1.54 report; post-battery 8.11 / 7.10 GiB. A Dec 21 live check showed ~7.17 / 6.23 GiB under traffic. Phase 0 captures a dated `/proc/meminfo` receipt; swap growth is near zero and NVRM errors are 0.
- **Observed live snapshot (Dec 20, not stored in V1.54 report):** 239 timed completions, 21.26M prompt tokens, 19.82M cached (93.2%), 294,184 generated tokens, 3 active requests, draft acceptance ~50–76% under concurrency; TTFT 2.8–4.6 s on ~100K cached prompts; 65K prefill ~947 tok/s; per-stream decode 7–32 tok/s under active 3-stream load. Phase 0 saves the raw `/metrics` and log excerpt under `reports/receipts/v1_55/`.
- **Stale note:** cluster-local `~/.local/state/dsv41-tf-surgical/measurement.toml` on `asus` is dated Nov 19 and references 1017 EAQ, not the current 1214 surgical pack. Verify and refresh it in Phase 0.

---

## Borrow Matrix (`1.4.7` → TensorFold-Surgical)

### V1.55 Active Scope (P1 Core + P2 Conditional)

| Priority | Feature | Upstream commit(s) / env | Adaptation target | Expected gain | Risk / conflict |
|---|---|---|---|---|---|
| P1 | Python vision embedding cache (concept) | `2bbecefb0` (concept, not Zig port); `VISION_EMBED_CACHE_MB=256` (`0` disables) | `upstream/tools/vision/vision_encoder.py`, `scripts/launch_tf_tp2.sh`, `systemd/dsv41-tf-rank1.service`, `UPSTREAM_PIN.json` | Skip 6.5 s ViT cold reload and re-encoding on repeated images across the 30 s idle unload | Zero Zig rebuild; must check cache **before `measure()`/`load()`**; cap at 256 MiB default to protect `msi` UMA (`6.23 GiB` under load) |
| P1 | Targeted security hardening | `76498a8d6`, `3348a20c4`, `fb9331496`, `6297d2c0f` | `server/grammar.zig`, `server/tool_schema.zig`, `deepseek_v41` loader `weight_map` guard, DSML/tokenizer/picture bounds | Prevent path traversal, parser panics, DoS, and grammar nesting bypasses | Ignore non-dsv41 families (`myelin`, `gemma4`, `inkling2`, `hy4_flash`, `tiff`); audit overlap with `0100`/`0107`/`0108`/`0116` |
| P1 | Batch-invariance auditor (test tool) | `941a8981c` (+ `f734bec0a` concepts) | Host test/auditor only (`invariance_audit.zig`) | Stronger multi-slot SHA-256 exactness proof | Test-only; do **not** enable the 16-row forward cap unless drift is observed |
| P1 | Router glue gate/up warp pairing | `064d4b6d2`; uses existing `TF_DSV41_ROUTER_GROUP_ROT=1` | `zig/kernels/cuda/deepseek_v41/router_glue.cu`, `exl3_block_exl3.zig`, contract records | Halves `router_group_rot` CTAs on Stage-C `C1-A`'s 13,840 `MUL1` experts (`group_rot_in` in `0096`); bit-exact decode win | Small 4-file diff; `router_glue.cu` already modified by `0011` and `0031`; manual port |
| P1 | Native CUDA Engram `fuse_dec` epilogue | `139772c07`, doc `1b55dfce7`; `TF_DSV41_CUDA_FUSE_DEC=0` (default off) | `zig/kernels/cuda/deepseek_v41/engram_fuse_dec.cuh`, `glue.cu`, `block_moe.zig`, `block_prefill_moe.zig`, `kernels_glue_ops.zig`, `serve_knobs*.zig` | Replaces Triton `_fuse_dec` kernel with bit-exact native CUDA on the 94.4 GiB/node NVMe Engram path (0 BF16 bit diffs) | `common/l2_policy.cuh` is **missing (404)** at `83b5b7f` (`common/cp_async.cuh` exists) — must port or inline its cache-hint helpers; overlaps `0096`/`0100`/`0107` |
| P2 | DSpark `DRAFT_AUTOSKIP` with measured round timing + exponential backoff | `280f3f70a`, `2b76edf50`; `TF_DSV41_DRAFT_AUTOSKIP` (`0`=off, `1`=auto, `2`=always-plain) | Port `autoskip.zig` state machine and hooks into custom `draft/lanes*` path | Auto mode (`1`) skips drafting on low-acceptance **single-request** (`n_requests == 1`) thinking phases and re-probes; mode `2` disables drafting under concurrency | Port only if Phase 0 shows single-stream low-acceptance thinking is a real bottleneck. Conflicts with `0014`, `0024`, `0034`, `0052`, `0102`, `0103`; isolate from `ADAPT_BYPASS=4` |

### Deferred to V1.56+ (Not in V1.55 Critical Path)

| Priority | Feature | Upstream commit(s) / env | Reason for deferral |
|---|---|---|---|
| P3 | `HeadK4` 4-bit host Markov head | `e0e068ae2` + `e1e9d267f`; `TF_DSV41_HEAD_K4=0` | Quantizes **host CPU** BF16 `dspark.markov.w1/w2` (orthogonal to `0101` `DSPARK_INT4_HEAD` LM head), saving only **90.74 MiB/rank** on 128 GiB UMA, while live profile already runs GPU-side `MARKOV_FULL=2` + `MARKOV_FP8=1` (`0070`). Revisit only if profiling shows host `markovZ` is hot. |
| P3 | Memory pressure governor + guarded prefill reservations | `b9711e1cd`, `c0c5eee63`; build-time `-Dmem-governor-budget=BYTES` (HTTP 503 + `Retry-After`) | 41-file surface overlapping custom admission `0077` and manual floors (`3.5`/`2.0` GiB). Defer unless 4-stream soak reveals OOM/pressure failures that manual floors + `0077` cannot handle. |
| P3 | Release MXFP4 dense/head + grouped FP8 decode | `5db51ad9e`; `TF_DSV41_DENSE_MXFP4`, `TF_DSV41_HEAD_FP8` | Adds extra quantization; out of scope for stock 0-ULP profile. |
| P3 | ForeSpark bucket-aware joint depth allocator | `ed96b2faa`; `TF_DSV41_FORESPARK` | Existing 4-weight depth head (`0103`) + `DEPTH_JOINT=2` already tuned; optional future experiment. |
| P3 | Attention ticket / 3840-row prefill | `15158b8c8` | Two of three changes are `world=1` (irrelevant to `TP=2`); 3840/4096-row prefill chunks increase peak transient prefill memory under tight UMA headroom. |
| P3 | Prefix index reuse / session affinity | `92c88788b`, `9abec42ec`, `184c6bffa` | Live prefix cache hit rate is already 93.2%; CoW tree is invasive. |
| P3 | Boot manifest / coalesced shard reads / prepared digest reuse | `115409e8d`, `eb530bc8f` | Low-impact boot-time optimization (~150 s load); defer to keep V1.55 focused. |
| P3 | Auto-serve tuner & tool prewarm | `e4507b582`, `35120cba4` | Standalone tuner / heavy DSML grammar integration; defer. |
| P4 | Native GIF/BMP/TIFF decoders | `a63de062b` | PIL vision sidecar already decodes these formats. |

### Explicitly Do Not Borrow

- **Stock `v1.4.7` `tensorfold-dsv41` binary:** experimental upstream DeepSeek CUDA path; cannot load Stage-C hybrid prepared/Engram packs and lacks surgical features (`CertHead`, `ABLIT`, `DSPARK_INT4_HEAD`, custom release kernels, L2PF, prepared boot).
- **`b7a217904` (Mixed `k2<=16` MTP expert grouped dispatch):** EXL3 `error.NoInstance` boot-crash fix (`Fixes #10310`) for `exllamav3 -mb 4 -hq 2` packs; falls back to `grouped` kernel when `k2 > 12`. Irrelevant to Stage-C `C1-A`'s lossless `MXFP8 + MXFP4 + BF16` 3L MTP drafter and not a speedup.
- **`1b175fa83` (`cp.async.cg` MoE staging / 64-row down tile / `EXPERT_TOPP`):** 100% TFQ-only (`TFQ MoE`, `tf_tfq6_moe_down_a8_64`); nothing applies to MXFP4/MUL1 release paths.
- **`266e0c6a5`, `5287f0bd5`, `045aec581` (Lossless KV exponent-plane compression):** BF16/FP16 KV page codec; architecturally mismatched with our live **FP8 MLA** KV pool.
- **Already covered by our patches:** RoCE boot barrier / TP transport failures (`0083`, `0084`), prepared-only serving (`0094`), replay prefill, image prompt cache (`0088`), DSML parser fixes (`0100`, `0108`, `0116`), session marks (`0090..0092`), DSpark width/temp adapt, Engram reap batch, KV clean-sync skip.
- **Unrelated backends/models:** Metal, Vulkan, NAX, LBF11, FITQ, TFQ, Qwen4, Mistral, Muse-Glimmer, NemoChonk, Inkling2, Gemma4, Hy4-Flash.
- **Myelin Day-0 CUDA auto-onboarding/self-tuning:** wrong fit for fixed prepared Stage-C weights and adds runtime compile surface.

---

## Port Integration Matrix (V1.55 Active Ports)

| Port | Primary files touched | Forbidden / known overlaps | Toggle and fallback | Rollback |
|---|---|---|---|---|
| Vision embedding cache (`2bbecefb0` concept) | `upstream/tools/vision/vision_encoder.py`, `scripts/launch_tf_tp2.sh`, `systemd/dsv41-tf-rank1.service`, `UPSTREAM_PIN.json` | `VISION_PRELOAD=1`, 30 s idle unload, fail-closed CUDA health checks, `#284` streaming loader | `VISION_EMBED_CACHE_MB=256` default (`0` disables); lookup before `measure()`/`load()` | Set `0` and restart sidecar; no engine rebuild needed |
| Targeted security hardening (`76498a8d6`, `3348a20c4`, `fb9331496`, `6297d2c0f`) | `server/grammar.zig`, `server/tool_schema.zig`, `deepseek_v41` loader `weight_map`, DSML/tokenizer/picture bounds | Existing `0100`, `0107`, `0108`, `0116` | No flag; hostile-input unit tests + staging exactness gate | Revert patch; `:v1.54` |
| Batch-invariance auditor (`941a8981c`) | Host test/auditor module (`invariance_audit.zig`) | Do not wire 16-row forward cap by default | Test-only | Revert test patch |
| Router glue warp pairing (`064d4b6d2`) | `zig/kernels/cuda/deepseek_v41/router_glue.cu`, `exl3_block_exl3.zig`, contract records | Existing `0011`, `0031`; contract launch geometry; `0096` `group_rot_in` | Uses `TF_DSV41_ROUTER_GROUP_ROT=1`; fallback `0` | Revert port patch; `:v1.54` |
| Engram `fuse_dec` (`139772c07`) | `zig/kernels/cuda/deepseek_v41/engram_fuse_dec.cuh`, `glue.cu`, `common/l2_policy.cuh` (port or inline), `block_moe.zig`, `block_prefill_moe.zig`, `kernels_glue_ops.zig`, `serve_knobs*.zig` | Surgical `0096`, `0100`, `0107`; existing Triton `_fuse_dec` path | `TF_DSV41_CUDA_FUSE_DEC=0` default off | Set flag `0`; revert port patch; `:v1.54` |
| DSpark autoskip (`280f3f70a` + `2b76edf50`, P2 conditional) | `draft/autoskip.zig`, `draft/lanes.zig`, `draft/lanes_autoskip.zig`, `draft/lane_owner.zig`, `draft/policy.zig` | Custom `0014` (`ADAPT_BYPASS`), `0024`, `0034`, `0052`, `0102`, `0103` | `TF_DSV41_DRAFT_AUTOSKIP=0` default; isolate with `ADAPT_BYPASS=0` during A/B | Set flag `0`; revert port; `:v1.54` |

---

## Phase 0 — Baseline, Staging, and Port Process

1. **Freeze live baseline and confirm test gate**
   - Confirm `.venv/bin/pytest dsv41-tensorfold-a/tests -q` passes 55/55 (0 AGPL).
   - Save a fresh `/metrics` + `/proc/meminfo` snapshot from both Sparks and check `~/.local/state/dsv41-tf-surgical/measurement.toml` on `asus` under `reports/receipts/v1_55/`.
   - Refresh `measurement.toml` with the current 1214 surgical pack: load time, `MemAvailable`, short/long/edit TTFT/decode, single-stream high-effort thinking (to decide whether P2 `DRAFT_AUTOSKIP` is needed), and a 3-stream 100K-context run.
   - Save user-facing benchmark baseline (v0.7.3 harness receipt) for A/B regression comparison.
   - Save the scratch `git apply --check` matrix for the active V1.55 upstream commits against `83b5b7f` + 118 patches.

2. **Staging lane and unit-based rollback drill**
   - Build staging image `dsv41-tf-surgical:v1.55-rcN` on `msi` (ensure sufficient `MemAvailable` before build).
   - Transfer the staging image to `asus` and verify matching image ID/digest on both nodes before any rank-0 test.
   - Back up `~/.config/systemd/user/dsv41-tf-rank{0,1}.service` on both nodes and in `reports/receipts/v1_55/`.
   - Drill rollback once before the first staging switch: restore backed-up `:v1.54` unit files → `systemctl --user daemon-reload` on both nodes → `switch_cluster_mode.sh dsv41-tf`.
   - Always stage single-tenant: stop live on both nodes, switch both to the staging image, and test. Never run staging beside live.

3. **Patch organization and pin/test wiring**
   - Do **not** modify the pinned 103-file `upstream/patches-upstream/` set or renumber surgical `0094..0108`.
   - Put new adapted upstream ports in `upstream/patches-upstream-147/`, each header noting upstream commit SHA + Apache-2.0 attribution.
   - Wire `upstream/Dockerfile`:
     - `COPY upstream/patches-upstream-147 /opt/tf-patches-147`;
     - apply order: 103 MiaAI → 15 surgical → `N` `1.4.7` ports;
     - `git apply --check` and `git apply` for every patch;
     - tighten count checks to exact equality: upstream `-eq 103`, surgical `-eq 15` (currently `-ge 15`), `1.4.7` ports `-eq N`;
     - bump `ARG IMAGE_HASH=v1.55` at promotion.
   - Update `upstream/UPSTREAM_PIN.json` and `tests/test_license_firewall.py`:
     - add `tensorfold_1_4_7_ports` (commit SHAs, patch hashes, license, count);
     - add SHA-256 pinning for `patches-surgical` (`0094..0108`);
     - enforce verification of `helpers_sha256` (including `vision_encoder.py`), `patches-surgical`, and `patches-upstream-147` in `test_license_firewall.py`;
     - add a test asserting new performance flags default off.
   - Update `NOTICE` and `README.md`.

4. **Per-port certification template (all features)**
   - Unit/host tests for the ported module (`zig build test-…` + host oracle).
   - Static checks: `.venv/bin/pytest dsv41-tensorfold-a/tests -v` (all pass, 0 AGPL, full pin/hash integrity).
   - Boot gates: both ranks ready, `0` CUDA/NVRM errors, `PREPARED_VERIFY=1` pass, `MemAvailable` within agreed margin of Phase 0 baseline, swap growth ~0.
   - Exactness: `c=1` greedy + seeded `T>0` 3/3 SHA-256 bit-identity vs `:v1.54`; drafted vs plain equal where drafting enabled; multi-slot batch-invariance check; 136K needle; vision E2E (cold reload + warm image + idle unload).
   - Performance: paired A/B on the same prompt set and hardware (cold prefill 8K/32K, short decode, 100K context TTFT/decode, 3–4 concurrent streams aggregate); record acceptance rate, `MemAvailable`, `0` kernel register spills.
   - Kill-gate: any token drift on target/draft exactness, OOM/NVRM error, `MemAvailable` below hard floor, or regression >2% single-stream / >3% aggregate rejects that port.

---

## Phase 1 — Low-Risk Quick Wins (Zero or Minimal Engine Risk)

### 1.1 Python Vision Embedding Cache (Zero Zig Rebuild)

**Borrow:** concept from `2bbecefb0`.

- Edit `upstream/tools/vision/vision_encoder.py`:
  - Add a bounded content-addressed host-RAM LRU cache keyed by SHA-256 of raw image bytes + normalized processor config (`config.json` / grid / patch / hidden dims) + model checkpoint index digest.
  - Perform the cache lookup **immediately after `fetch(r)` and before `measure(raw)` / `encode(...)`**, storing `(rows, grid, blob_bytes)` so a cache hit skips both preprocessing and `load()` (avoiding the 6.5 s ViT reload after 30 s idle unload).
  - Default capacity `VISION_EMBED_CACHE_MB=256` (`0` disables); pin entries while an active request reads them; enforce `total > limit` (`TooManyRows`) identically on hits and misses.
  - Keep cached embeddings across the 30 s idle ViT weight unload; clear only on process restart, explicit clear, or model revision change.
  - Preserve `VISION_PRELOAD=1`, `VISION_IDLE_UNLOAD_S=30`, fail-closed CUDA health checks, `#284` streaming tensor load, and `POSIX_FADV_DONTNEED`.
  - Log hit/miss/eviction/resident-bytes counters; update `UPSTREAM_PIN.json` `helpers_sha256["tools/vision/vision_encoder.py"]` and add unit tests in `tests/test_v153_vision_and_links.py`.
- Verify:
  - Repeated image (and 3-image batch) returns bit-identical rows/hash, serves in milliseconds after a 30 s idle unload without triggering `load()`, stays within 256 MiB budget, and causes 0 swap growth.

### 1.2 Targeted Security Hardening Ports

**Borrow:** `76498a8d6`, `3348a20c4`, `fb9331496`, `6297d2c0f` (dsv41 + shared server/core only).

- Port `weight_map` path-traversal and metadata-bounds validation in the `deepseek_v41` loader.
- Audit and port missing bounds/depth/nesting checks in `server/grammar.zig`, `server/tool_schema.zig`, DSML/tokenizer/template/picture parsers (skipping non-dsv41 families `myelin`, `gemma4`, `inkling2`, `hy4_flash`, `tiff`).
- Add hostile-input tests (traversal `weight_map`, deeply nested grammar, malformed DSML, oversized picture/template recursion).

### 1.3 Batch-Invariance Auditor (Test Tool)

**Borrow:** `941a8981c` (+ `f734bec0a` concepts).

- Port the host-side SHA-256 cross-batch auditor for canonical reductions and run it against 1/2/4-row and multi-slot rounds.
- Do not enable the 16-row forward cap unless the auditor exposes batch-dependent drift under 4-slot load.

---

## Phase 2 — DeepSeek CUDA Performance Ports (Staging Image)

One feature per staging build/certification cycle to isolate effects.

### 2.1 Router Glue Warp Pairing (First CUDA Port)

**Borrow:** `064d4b6d2`.

- Manually port paired gate/up rotation per warp into our modified `zig/kernels/cuda/deepseek_v41/router_glue.cu` and `exl3_block_exl3.zig`; update CUDA contract records to match the halved CTA launch geometry.
- Keep `TF_DSV41_ROUTER_GROUP_ROT=1` live default; fallback is `ROUTER_GROUP_ROT=0` plus patch revert.
- Gate: host contract + live `c=1` and `c=3` decode A/B (`--no-drafts` and DSpark baseline), bit-exact tokens, 0 spills; keep only if measurable decode gain.

### 2.2 Native CUDA Engram `fuse_dec`

**Borrow:** `139772c07` + `1b55dfce7`; env `TF_DSV41_CUDA_FUSE_DEC=0` default.

- Port or inline the required cache-hint helpers from `zig/kernels/cuda/common/l2_policy.cuh` (missing at `83b5b7f`; `common/cp_async.cuh` is present).
- Add `zig/kernels/cuda/deepseek_v41/engram_fuse_dec.cuh`, include it from `glue.cu`, and wire it into `block_moe.zig`, `block_prefill_moe.zig`, `kernels_glue_ops.zig`, and `serve_knobs*.zig` behind `TF_DSV41_CUDA_FUSE_DEC=0`.
- Add strict env validation + startup profile log.
- Gate: 0 BF16 bit diffs vs Triton `_fuse_dec` on engram-heavy prompts and 100K context; compare decode tok/s at 1 and 3 streams, Engram gate latency, and `MemAvailable`; reject on any drift or regression.

### 2.3 DSpark `DRAFT_AUTOSKIP` (Conditional on Phase 0 Single-Stream Data)

**Borrow:** `280f3f70a` + `2b76edf50`; env `TF_DSV41_DRAFT_AUTOSKIP` (`0`=off, `1`=auto, `2`=always-plain).

- Proceed only if Phase 0 shows low-acceptance single-stream high-effort thinking phases are wasting significant decode time.
- Port the autoskip state machine + exponential backoff into `draft/autoskip.zig` and `draft/lanes*`, keeping it strictly isolated from `TF_DSV41_ADAPT_BYPASS=4`.
- **Mode limitation:** mode `1` (`auto`) acts only when `n_requests == 1`. Under concurrency (`3–4` streams), only mode `2` (`always_plain`) acts, disabling drafting completely.
- Test matrix:
  - Single-stream high-effort thinking (`32K` max output): `ADAPT_BYPASS=0` + `DRAFT_AUTOSKIP=1` vs baseline `ADAPT_BYPASS=4` vs plain decode.
  - Concurrency (`3–4` streams at 100K context): baseline vs `DRAFT_AUTOSKIP=2` only as an explicit drafting-off comparison.
- Gate: zero target token drift; keep mode `1` only if single-stream decode improves; keep mode `2` only if aggregate concurrent decode improves without throughput loss.

---

## Phase 3 — V1.55 Certification and Promotion

1. **Combined staging image:** build `dsv41-tf-surgical:v1.55` from `83b5b7f` + 103 MiaAI + 15 surgical + approved `1.4.7` ports (defaulting opt-in perf flags off unless promoted by A/B receipts). Transfer to both Sparks and verify image digest parity.
2. **Static/unit gates:** `.venv/bin/pytest dsv41-tensorfold-a/tests -v` (all pass, 0 AGPL, full hash pins), Zig build + surgical/host suites, exact patch counts (`103` / `15` / `N`), identical binary SHA-256 on both Sparks.
3. **Live certification gates:**
   - Boot logs: `ARENA=pack`, `EX_STACKS=1`, `STREAM_LAZY=1`, CertHead, `ABLIT_SCALE=0`, `PREPARED_VERIFY=1`, 0 CUDA/NVRM errors.
   - Exactness: greedy `c=1` 3/3 + seeded `T>0` 3/3 SHA-256 match vs `:v1.54`; drafted=plain; 4-slot batch-invariance auditor PASS; 136,848-token needle PASS; DSML tools + vision cold/warm/cache-after-idle-unload PASS.
   - Performance/memory: paired A/B vs `:v1.54`; M6-4 `max_tokens=8192` battery >=19/20; 4-stream soak (`>=30 min`) with 0 swap growth, `MemAvailable` >=7 GiB post-boot and >=3.5 GiB live floor; `0` graph-cache capture failures.
4. **Promotion:**
   - Update systemd units and `scripts/launch_tf_tp2.sh` to `:v1.55` (and winning env defaults); bump `upstream/Dockerfile` `IMAGE_HASH=v1.55`; sync units to both nodes; `daemon-reload` + restart via `switch_cluster_mode.sh dsv41-tf`.
   - Update `README.md` (reconcile 512K/768K vs live 327680/1048576, patch counts, `:golden-s4` rollback note), `NOTICE`, `upstream/UPSTREAM_PIN.json`, `tests/test_license_firewall.py`, and save `reports/V1_55_..._report.md` + `reports/receipts/v1_55/`.
   - Keep `:v1.54` and earlier rollback images untouched. Preserve backed-up `:v1.54` unit files for unit-based rollback.

---

## Deliverables

- [x] Phase 0: 55/55 tests green (now 58/58), refreshed `measurement.toml` + `/metrics` + `/proc/meminfo` receipts, apply-check matrix receipt, staging image lane + digest parity, v1.54 unit backup + rollback drill, Dockerfile/pin/test wiring ready
- [x] Phase 1: `vision_encoder.py` embedding cache (`256 MiB` default, pre-`measure()` lookup, survives 30 s idle unload), targeted dsv41/server security hardening + hostile-input tests, batch-invariance host auditor
- [x] Phase 2: `064d4b6d2` router glue pairing, `139772c07` Engram `fuse_dec` (with `l2_policy.cuh`, default off `TF_DSV41_CUDA_FUSE_DEC=0`, A/B-tested at `=1`); P2 `DRAFT_AUTOSKIP` deferred per Phase 0 acceptance data (`72.5%` weighted acceptance, `0` low-acceptance runs)
- [x] Phase 3: `dsv41-tf-surgical:v1.55` clean build (`sha256:791e478b60fe1f16ccf2f0280a62b6054341772a35ba0a44e88afc6101234fd0`), exactness (`7/7` SHA-256 match), host invariance suite, `156,851`-token needle, vision cache post-unload E2E, docs/receipts updated, live systemd cutover (`:v1.54` units backed up). **Low-traffic certification (`TF_DSV41_CUDA_FUSE_DEC=0`) PASS:** `M6-4` (`max_tokens=8192`) `19/20` (`0` truncated, `76.63%` MTP acc) and `1,851.3 s` `c=4` soak (`110` reqs, `83.22 tok/s` agg, `73.08%` MTP acc, `65.82%` single-stream thinking probe, `0.00 MiB` swap growth, `MemAvailable` min `7.06/5.95 GiB`, `0` graph-cache capture failures, `0` new CUDA/NVRM errors). `TF_DSV41_CUDA_FUSE_DEC=0` remains default; P2 `DRAFT_AUTOSKIP` remains deferred.

---

## External Verification Record

- `opencode-go/iceman-contributor-free`: FAIL (not execution-ready) — addressed firewall allowlist, Dockerfile/pin/test wiring, metrics qualification, integration matrix, test count, staging/`IMAGE_HASH`.
- `opencode-go/subq-savant-1.4-free`: PASS (conditional) — addressed allowlist, governor build-time/503 semantics, autoskip single-request limitation, single-tenant staging, missing `:golden-s4`, unit-based rollback, vision cache persistence, path precision, HeadK4 precedence, README reconciliation.
- **Dec 21 codebase + GitHub commit audit (this revision):** dropped `b7a217904` (EXL3 MTP boot-crash fix, irrelevant to `C1-A` MTP), `1b175fa83` (100% TFQ-only), and `266e0c6a5`/`5287f0bd5` (BF16/FP16 KV codec vs live FP8 MLA pool); demoted `HeadK4` (90.74 MiB host Markov vs GPU `MARKOV_FP8=1`, orthogonal to `0101`) and `b9711e1cd`/`15158b8c8` to V1.56+ backlog; flagged missing `common/l2_policy.cuh` at `83b5b7f` for `139772c07`; tightened vision cache to pre-`measure()` lookup and `256 MiB` default; tightened Dockerfile surgical count check (`-ge 15` → `-eq 15`) and `helpers_sha256` pin test.
