# `V1.54` Full Engineering & Certification Report

**Zero-Rebuild Memory Reclaim, `#284` Streaming Vision Loader, `ABLIT_SCALE=0` Default, 11 MiaAI `v1.5.2` Upstream Cherry-Picks, and `M6-4` 20-Task Re-Evaluation (`max_tokens=8192`)**

- **Date:** 2026-12-20
- **Cluster:** `2× NVIDIA DGX Spark` (`GB10`, `128 GiB` UMA each) over dual `200 Gb/s` ConnectX-7 RoCEv2 (`asus` Rank 0 `10.1.1.10` / API `100.73.4.119:18402`, `msi` Rank 1 `10.1.1.11` / Vision sidecar `10.1.1.11:18950`)
- **Live Image:** `dsv41-tf-surgical:v1.54` (`sha256:41321e0337e3219dc0d413797bb93d845f413939049f96b07d77e517782f9ea0`)
- **Engine Base:** `ashhart/TensorFold@83b5b7f186570f74066f31454b43f499d54a8628` (Zig `0.17.0`, Apache-2.0)
- **Upstream Patches:** `103` total (`92` MiaAI `v1.4.2` `0001..0093` `@e3eaf5b8` + `11` MiaAI `v1.5.2` cherry-picks `@f8a36308`, Apache-2.0)
- **Surgical Patches:** `15` total (`0094..0108`, Apache-2.0)
- **Weights & Profile:** `Stage-C C1-A` (`KLD = 0.015441`), `EXPERT_TOPP=""` (unpruned `1.0`), `512K` context / `768K` FP8 MLA KV pool, `DSPARK_INT4_HEAD=1`, `CERT_HEAD=1`, `CERT_HEAD_SAMP=1`, `ABLIT_SCALE=0` (stock `0-ULP` default; `ABLIT_SCALE=1.0` opt-in)
- **License Audit:** `0` `AGPL-3.0` (`pytest dsv41-tensorfold-a/tests`: **55/55 passed**)
- **Primary Receipt:** [`receipts/v1_54/v1_54_m6_4_battery_max8192_receipt.json`](receipts/v1_54/v1_54_m6_4_battery_max8192_receipt.json)

---

## 1. Executive Summary

| Objective | Result | Key Measurement |
|---|---|---|
| Phase 1 memory reclaim (`v1.53`, zero rebuild) | **PASS** | `asus` `MemAvailable` `4.49 → 9.46 GiB` (`+4.97 GiB`); `msi` `3.09 → 9.18 GiB` (`+6.09 GiB`) |
| Phase 1 streaming vision loader (`#284`) | **PASS** | `30s` idle unload; cold reload `6.5s` (`0.95 GiB` GPU, `62.8 tok/s`); warm encode `536 ms` (`67.8 tok/s`) |
| Phase 1 default `ABLIT_SCALE=0` | **PASS** | Stock `0-ULP` path active; `ABLIT_PATH=/assets/ablit_piecrust_1214.bin` retained for opt-in `1.0` |
| Phase 2 `v1.54` image build (103 upstream + 15 surgical) | **PASS** | Built cleanly on `msi` (`BUILD_JOBS=8`, `RUN_ZIG_TESTS=1`), transferred over CX7, 4/4 binary SHA-256 identical |
| Phase 2 live certification gates (parity, tools, vision, `>128K`) | **PASS** | `c=1` seeded 3/3 + greedy exact match vs V1.53; `0114` cache `1600/1615`; `0115` swap cache `1104/2069`; `136,848`-tok needle exact |
| `M6-4` 20-task battery (`max_tokens=8192`) | **19/20 (95.0%)** | Up from `17/20 (85.0%)` at `2048` cap; `0/20` truncated; fixed both `code_hard_03` and `zh_tech_04` |
| Cluster stability & NVRM health | **PASS** | `0` CUDA/NVRM errors, `0` graph-cache capture failures, `MemAvailable` `>= 7.10 GiB` after full battery |

---

## 2. Phase 1 — Zero-Rebuild Memory Reclaim, Vision Streaming Loader, and `ABLIT_SCALE=0`

All five MiaAI `v1.5.2` memory-reclaim settings were already compiled into `dsv41-tf-surgical:v1.53`, so Phase 1 required zero Docker or Zig rebuild.

### 2.1 Configuration Changes

Updated across:
- [`scripts/launch_tf_tp2.sh`](../scripts/launch_tf_tp2.sh) (with opt-out defaults `ENGINE_NCCL_TRIM=1`, `ENGINE_MALLOC_TUNING=1`, `ARENA=pack`, `EX_STACKS=1`, `STREAM_LAZY=1`)
- [`systemd/dsv41-tf-rank0.service`](../systemd/dsv41-tf-rank0.service)
- [`systemd/dsv41-tf-rank1.service`](../systemd/dsv41-tf-rank1.service)

Env vars enabled on both engine containers:
- **NCCL trim:** `NCCL_MAX_NCHANNELS=4`, `NCCL_BUFFSIZE=2097152`, `NCCL_PROTO=Simple` (safe with `TF_COMM_BACKEND=roce` handling decode and `<= 1 MiB` collectives)
- **glibc malloc tuning:** `MALLOC_ARENA_MAX=2`, `MALLOC_MMAP_THRESHOLD_=131072`, `MALLOC_TRIM_THRESHOLD_=131072`
- **Engine GPU/host memory reclaim:**
  - `TF_DSV41_ARENA=pack` — verified in boot logs: `3148 boot buffers packed, 103.15 GiB in 1 mapping(s), 1.4 MiB slack, 2 freed during boot` on both ranks
  - `TF_DSV41_EX_STACKS=1` — verified in boot logs: `240 stacks read in place, 0.49 GiB not allocated` on both ranks
  - `TF_DSV41_STREAM_LAZY=1` — verified during `33K` prefill: `stream top-k scratch: 256 MiB allocated (prompt 2), held while its prompts prefill`
- **Default abliteration flipped off:** `ABLIT_SCALE` default changed from `1.0` to `0` (`TF_DSV41_ABLIT_SCALE=0`). Boot logs confirm `runtime ablit: TF_DSV41_ABLIT_SCALE=0 -> disabled (stock 0-ULP path)`. `ABLIT_PATH=/assets/ablit_piecrust_1214.bin` remains wired for one-flag `ABLIT_SCALE=1.0` opt-in.

### 2.2 Streaming Vision Loader (`#284`)

Ported MiaAI commit `3168524dad8a67fbc2915695dc103fb717d8d0de` (`#284`) into [`upstream/tools/vision/vision_encoder.py`](../upstream/tools/vision/vision_encoder.py):
- Added `_drop_page_cache(path)` using `os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)`.
- Replaced full CPU state-dict buffering in `load()` with tensor-by-tensor copy directly into pre-allocated GPU parameters (`dst.copy_(t, non_blocking=False)`), strict missing/unexpected key and shape checks, shard page-cache eviction, and `gc.collect(); torch.cuda.empty_cache()`.
- Preserved V1.53 fail-closed CUDA health tracking (`_cuda_ready`, `_cuda_error`, `_is_cuda_infra_error`, `_ping_healthy`), `VISION_PRELOAD=1`, and `VISION_IDLE_UNLOAD_S=30`.

### 2.3 Phase 1 Verification Results (`v1.53` Image)

- **Boot & logs:** Clean init for `TF_DSV41_ARENA=pack`, `TF_DSV41_EX_STACKS=1`, `CertHead` (`320.59 MiB` INT8 per rank, `0-ULP` greedy + `samp=true`), and `ABLIT_SCALE=0`. Ready in `150s` (`148.0s` engine load).
- **Vision E2E:** `/health` = `{"status": "ok", "vision": "ok"}`. Idle unload fired at `30s` (`10:13:18 → 10:13:48`). Cold reload of `assets/ocr_chart.png` took `6.5s` (`266` tensors, `0.95 GiB` GPU, `62.8 tok/s`); warm repeat encoded in `536 ms` (`67.8 tok/s`, identical output `sha=422668d820c2`). Swap on `msi` decreased slightly (`62.7 → 61.7 MiB`).
- **Baseline parity hashes (`ABLIT_SCALE=0`):**
  - Seeded `c=1` (`seed=1234`, `T=0.7`, `top_p=0.9`, `"Write four sentences about a lighthouse keeper."`, `thinking=false`, `max_tokens=160`): **3/3 identical** `753da428156168b7b545a313b901d5dea0197daad7e09d9cfa1e2691e34508f6` (`sha=466e666a51d0`, `79` tokens, `38.7–38.9 tok/s`).
  - Greedy (`"Explain briefly why RoCEv2 needs PFC or ECN for lossless RDMA."`, `max_tokens=256`): `8645b6c9a752561ec1ad910d160e7c4c1f1324dd0cc3b4730c7ef76b17225ade` (`sha=6b1597727c46`, `256` tokens, `41.7 tok/s`).

### 2.4 RAM Headroom Progression Across Phases

| State | `asus` `MemAvailable` | `msi` `MemAvailable` | `asus` SwapUsed | `msi` SwapUsed |
|---|---:|---:|---:|---:|
| Baseline (`v1.53`, before Phase 1) | `4.49 GiB` | `3.09 GiB` | `145.9 MiB` | `73.0 MiB` |
| Phase 1 (`v1.53` + reclaim, post-boot) | `9.46 GiB` (`+4.97 GiB`) | `9.18 GiB` (`+6.09 GiB`) | `145.9 MiB` | `62.9 MiB` |
| Phase 1 (after vision reload + checks) | `9.20 GiB` | `7.09 GiB` | `145.9 MiB` | `61.7 MiB` |
| Phase 2 (`v1.54`, post-boot) | **`10.01 GiB`** (`+5.52 GiB`) | **`9.75 GiB`** (`+6.66 GiB`) | `145.9 MiB` | `54.5 MiB` |
| Phase 2 (`v1.54`, post `136K` + 3-image batch) | `9.17 GiB` | `8.24 GiB` | `145.9 MiB` | `89.8 MiB` |
| Phase 2 (`v1.54`, post `M6-4` `max_tokens=8192`) | `8.11 GiB` | `7.10 GiB` | `145.9 MiB` | `82.0 MiB` |

---

## 3. Phase 2 — `V1.54` Upstream Cherry-Picks & Build

### 3.1 Cherry-Picked Upstream Patches (11 Total, Apache-2.0)

Source commit: `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks@f8a363081c04248f061b7432c17afa0036156c00`.

| Patch File | Issue / PR | Purpose | Apply Status |
|---|---|---|---|
| `0094-dsv41-0094-open-engram-before-check.patch` | `#242` / `#243` | Prevent TP2 fail-fast crash when first request resumes at `N-1` tokens | Clean |
| `0096-dsv41-0096-vision-retry-connect-after-missed-probe.patch` | `#229` | Retry vision connect independently of stale 250 ms `/health` probe cache | Clean |
| `0100-server-0100-dsml-malformed-param-recovery.patch` | `#176` | Accept DSML params omitting `string="true"\|"false"` (whole + streaming) | Clean |
| `0105-sessions-0105-idle-recency.patch` | `#245` | Preserve idle chat LRU eviction order under shared hot prefixes | Clean |
| `0108-server-0108-hide-dsml-opener-at-token-limit.patch` | `#246` | Withhold bare DSML opener at `max_tokens` + Unicode `pyLstrip` parity | Clean |
| `0109-dsv41-0109-topk-max-ept-45.patch` | `#251` | Raise CUDA index top-k `MAXEPT` from `31` (`127K`) to `45` (`184K` keys) | Clean |
| `0114-server-0114-tool-choice-none-keep-prompt-tools.patch` | `#272` / `#277` | Keep offered tools in rendered prompt on `tool_choice="none"` for cache reuse | Minimal context adjustment¹ |
| `0115-dsv41-0115-preimage-swap-snapshot.patch` | `#265` | Preserve pre-image text snapshot across image swaps | Clean |
| `0116-server-0116-dsml-nested-markup.patch` | `#266` / `#273` | Support unspaced/nested DSML blocks (whole + streaming) | Clean |
| `0117-core-0117-deliver-decode-before-finals.patch` | `#279` / `#281` | Flush active decode tokens (`deliverReady`) before joiners' `runFinals()` | Clean |
| `0118-dsv41-0118-vision-image-read-deadline.patch` | `#271` | Respect absolute image read deadline on active vision socket | Clean |

¹ **Adjustment on `0114`:** Matched `zig/src/server/chat.zig` context to the existing `prediction: []const []const u8 = &.{}` line (absent excluded reasoning-budget `requested_effort` field) and omitted the `memoKey` hunk in `zig/src/server/prompt.zig` (not present on this `v1.4.2` base). No semantic changes to `0114`.

**Explicitly excluded:**
- `0110-dsv41-0110-exl3-l2-evict-hints.patch` (overlaps surgical `0102-fast-greedy-chain-and-x3ld-l2-hints.patch`)
- `0111`, `0112`, `0113` (MiaAI `v1.5.0` — held until MiaAI issue `#282` greedy output shift is root-caused)

Dry-run `git apply --check` passed for **103/103** upstream patches and **15/15** surgical patches (`0094..0108`) with zero conflicts.

### 3.2 Build, Transfer, and Artifact Parity

The build ran on `msi` (where the cached `vllm/vllm-openai:cu135-nightly-44d15cc43dd72c1ef9eca8e37ff08704897eb7b8` base image, `841 GiB` free NVMe, and Docker build cache reside) with the cluster stopped (`117.39 GiB` `MemAvailable`), `BUILD_JOBS=8`, `RUN_ZIG_TESTS=1`, and `IMAGE_HASH=v1.54`. The resulting image was streamed over CX7 (`10.1.1.11 → 10.1.1.10`) to `asus`.

| Property | `msi` (Rank 1) | `asus` (Rank 0) | Match |
|---|---|---|---|
| Docker Image ID | `sha256:41321e0337e3219dc0d413797bb93d845f413939049f96b07d77e517782f9ea0` | `sha256:41321e0337e3219dc0d413797bb93d845f413939049f96b07d77e517782f9ea0` | Exact |
| `/opt/tensorfold/bin/tensorfold-dsv41` | `90d61a21a5cf2cbd9647ca4df3836770b2c0ffd519b9ad2add60f3b1e761a018` | `90d61a21a5cf2cbd9647ca4df3836770b2c0ffd519b9ad2add60f3b1e761a018` | Exact |
| `/opt/tensorfold/bin/tf-dsv41` | `4b1d16e14dd34c209fbdc333534ae43d364d3a6e0c7052dafcc70ac5d5da93c9` | `4b1d16e14dd34c209fbdc333534ae43d364d3a6e0c7052dafcc70ac5d5da93c9` | Exact |
| `/opt/tensorfold/share/tp_mailbox.fatbin` | `7f141ff0d67eafa1a9971d810fbe4939e0c86e4c5210fb9ce177545ee6fb0631` | `7f141ff0d67eafa1a9971d810fbe4939e0c86e4c5210fb9ce177545ee6fb0631` | Exact |
| `/opt/tensorfold/lib/libtfgrammar.so` | `95e6600ce04d258dc7278d1f4fe06455c89e17f276d821efbd51508ab138758f` | `95e6600ce04d258dc7278d1f4fe06455c89e17f276d821efbd51508ab138758f` | Exact |

Metadata updated: [`upstream/Dockerfile`](../upstream/Dockerfile), [`upstream/UPSTREAM_PIN.json`](../upstream/UPSTREAM_PIN.json), [`NOTICE`](../NOTICE), [`README.md`](../README.md), [`tests/test_license_firewall.py`](../tests/test_license_firewall.py), and [`tests/test_v3_5_z3_and_golden_v2_invariants.py`](../tests/test_v3_5_z3_and_golden_v2_invariants.py). Local pytest suite: **55 passed** (`0` `AGPL-3.0`).

### 3.3 Rollback Images Retained

| Tag | `asus` Image ID | `msi` Image ID |
|---|---|---|
| `dsv41-tf-surgical:v1.54` (live) | `41321e0337e3` | `41321e0337e3` |
| `dsv41-tf-surgical:v1.53` | `269ea65ad276` | `269ea65ad276` |
| `dsv41-tf-surgical:v1.52-lean` | `556ce751015a` | `e9ee75ed4fba` |
| `dsv41-tf-surgical:v3-6-cert-t` | `298a4f69e8ff` | `8949299875fd` |
| `dsv41-tf-surgical:golden` | `fb227164e655` | `fb227164e655` |

---

## 4. Live `V1.54` Certification Gates

Cluster deployed via `bash dsv41-tensorfold-a/scripts/switch_cluster_mode.sh dsv41-tf` (engine load `124.5s`, total switch `136s`).

| Gate | Status | Verified Evidence |
|---|---|---|
| Boot & `/health` | **PASS** | `{"status": "ok", "vision": "ok"}`; worst serving point reported as `8.11 GiB` on Rank 0; `0` CUDA/NVRM errors; `0` capture failures |
| `c=1` seeded `T>0` parity vs V1.53 | **PASS** | 3/3 identical `753da428156168b7b545a313b901d5dea0197daad7e09d9cfa1e2691e34508f6` (`79` tok, `2.15–2.48s`) |
| `c=1` greedy parity vs V1.53 | **PASS** | Exact match `8645b6c9a752561ec1ad910d160e7c4c1f1324dd0cc3b4730c7ef76b17225ade` (`256` tok, `6.36s`) |
| `tool_choice="none"` cache (`0114`) | **PASS** | `auto` (`1614` tok, `0.98s`) → `none` same msg (`cached=1600`, `0.31s`, `tool_calls=None`) → `none` new user (`cached=1600/1615`, `0.32s`, `tool_calls=None`); `/tokenize`: `auto=1639`, `none=1639`, `empty=1364` |
| Nested DSML (`0100`/`0108`/`0116`) | **PASS** | Whole (`80.9 tok/s`, `1.41s`) & stream (`85.7 tok/s`, `1.09s`) both emitted exact nested `<｜DSML｜parameter name="x" string="true">nested</｜DSML｜parameter>` (`sha=321dce36933a`) |
| Pre-image swap cache (`0115`) | **PASS** | PNG (`cached=0`, `ttft=9.55s`, `60.9 tok/s`) → JPG swap (`cached=1104/2069`, `ttft=1.50s`, `69.4 tok/s`, `1.83s` total) |
| Multi-image batch (`0118`) | **PASS** | 3-image batch (PNG+JPG+WebP, `2909` prompt tok) HTTP `200` in `4.66s` (`67.4 tok/s`); post-batch idle unload fired cleanly at `30s` (`10:46:11 → 10:46:41`) |
| Long-context `> 128K` needle (`0109`) | **PASS** | `136,848`-token prompt retrieved exact `'ZEPHYR-9482-COBALT'` (`ttft=54.2s`, `2,525 tok/s` prefill, `48.7 tok/s` decode) |
| Local pytest + Z3 proofs | **PASS** | `55 passed` |

Note on `0114` initial probe: the first probe used a `1027`-token prompt where the user message diverged right below the cache checkpoint (`cache=prompt_changed at=768 lost=768`). Repeating with a realistic `1614`-token system+tools prefix achieved **`1600/1615` cached tokens (99.1% hit rate)** across `auto → none` and a new user turn.

---

## 5. `M6-4` 20-Task Battery Re-Evaluation (`max_tokens=8192`)

To separate true capability from the legacy harness's `2048`-token thinking cap, the exact 20-task suite from [`dsv41-surgical-v3/scripts/m6_topk_intelligence_sweep.py`](../../dsv41-surgical-v3/scripts/m6_topk_intelligence_sweep.py) was re-run against live `dsv41-tf-surgical:v1.54` (`ABLIT_SCALE=0`, `temperature=0.0`, `seed=2026+idx`) with `max_tokens=8192` for all thinking tasks and `max_tokens=1024` for non-thinking tasks.

### 5.1 Aggregate Comparison

| Metric | `V3-5` Baseline (`ABLIT_SCALE=1.0`, `2048` cap) | `V1.54` (`ABLIT_SCALE=0`, `8192` cap) | Delta |
|---|---:|---:|---:|
| **Overall Score** | `17/20` (`85.0%`) | **`19/20` (`95.0%`)** | **`+2` tasks (`+10.0 pp`)** |
| Truncations (`finish_reason=length`) | `2/20` (`code_hard_03`, `zh_tech_04`) | **`0/20`** | **`-2`** |
| Wall Clock | `363.73s` | `464.02s` | `+100.29s` (extra valid CoT) |
| Total Completion Tokens | `18,544` | `24,533` | `+5,989` |
| Mean Thinking Tokens (reasoning tasks) | `1,025.4` | `1,356.3` | `+330.9` |
| Mean Completion Tokens (reasoning tasks) | `1,193.6` | `1,592.1` | `+398.5` |

### 5.2 Per-Domain Breakdown

| Domain | `V3-5` (`2048` cap) | `V1.54` (`8192` cap) | Notes |
|---|---:|---:|---|
| Coding (`coding`) | `4/5` (`80.0%`) | **`5/5` (`100.0%`)** | `code_hard_03` fixed |
| Competition Math (`math`) | `5/5` (`100.0%`) | **`5/5` (`100.0%`)** | All exact integer matches |
| Chinese Technical (`zh_tech`) | `2/4` (`50.0%`) | **`3/4` (`75.0%`)** | `zh_tech_04` fixed; `zh_tech_02` prompt ambiguity |
| Parallel DSML Tools (`dsml_tools`) | `4/4` (`100.0%`) | **`4/4` (`100.0%`)** | `75.2–82.0 tok/s` |
| Long Context (`long_context`) | `2/2` (`100.0%`) | **`2/2` (`100.0%`)** | `8K` multi-needle + `33K` beacon (`2,414 tok/s` prefill) |

### 5.3 Per-Task Results (`V1.54`, `max_tokens=8192`)

| # | Task ID | Domain | Think | `V3-5` | `V1.54` | Finish | Time (s) | Comp Tok | Est. Think Tok | Detail |
|---:|---|---|---:|---:|---:|---|---:|---:|---:|---|
| 1 | `code_hard_01` | `coding` | yes | PASS | **PASS** | `stop` | `44.72` | `2674` | `2206` | `ALL_TESTS_PASSED` |
| 2 | `code_hard_02` | `coding` | yes | PASS | **PASS** | `stop` | `38.38` | `2006` | `1545` | `ALL_TESTS_PASSED` |
| 3 | `code_hard_03` | `coding` | yes | FAIL | **PASS** | `stop` | `54.63` | `2840` | `2084` | `ALL_TESTS_PASSED` *(was truncated at 2048)* |
| 4 | `code_hard_04` | `coding` | yes | PASS | **PASS** | `stop` | `12.58` | `714` | `479` | `ALL_TESTS_PASSED` |
| 5 | `code_hard_05` | `coding` | yes | PASS | **PASS** | `stop` | `12.10` | `735` | `467` | `ALL_TESTS_PASSED` |
| 6 | `math_comp_01` | `math` | yes | PASS | **PASS** | `stop` | `9.57` | `560` | `405` | `got=338 exp=338` |
| 7 | `math_comp_02` | `math` | yes | PASS | **PASS** | `stop` | `41.26` | `2253` | `2142` | `got=2862 exp=2862` |
| 8 | `math_comp_03` | `math` | yes | PASS | **PASS** | `stop` | `26.99` | `1582` | `1347` | `got=989 exp=989` |
| 9 | `math_comp_04` | `math` | yes | PASS | **PASS** | `stop` | `41.79` | `2441` | `2200` | `got=333 exp=333` |
| 10 | `math_comp_05` | `math` | yes | PASS | **PASS** | `stop` | `11.40` | `688` | `493` | `got=261 exp=261` |
| 11 | `zh_tech_01` | `zh_tech` | yes | PASS | **PASS** | `stop` | `9.29` | `520` | `404` | `got=3 exp=3` |
| 12 | `zh_tech_02` | `zh_tech` | yes | FAIL | FAIL | `stop` | `17.44` | `943` | `856` | `got=2785280 exp=5570560` *(exact 1/2; see note)* |
| 13 | `zh_tech_03` | `zh_tech` | yes | PASS | **PASS** | `stop` | `11.32` | `559` | `469` | `got=3 exp=3` |
| 14 | `zh_tech_04` | `zh_tech` | yes | FAIL | **PASS** | `stop` | `103.35` | `5262` | `5191` | `got=17 exp=17` *(was truncated at 2048; 51.1 tok/s)* |
| 15 | `dsml_01` | `dsml_tools` | no | PASS | **PASS** | `tool_calls` | `3.65` | `241` | `0` | `asus=True msi=True rdma=True` (`79.3 tok/s`) |
| 16 | `dsml_02` | `dsml_tools` | no | PASS | **PASS** | `tool_calls` | `2.74` | `163` | `0` | `q=True r=True` (`75.2 tok/s`) |
| 17 | `dsml_03` | `dsml_tools` | no | PASS | **PASS** | `tool_calls` | `2.83` | `182` | `0` | `q=True r=True` (`80.9 tok/s`) |
| 18 | `dsml_04` | `dsml_tools` | no | PASS | **PASS** | `stop` | `0.91` | `27` | `0` | `calls=0 echoed=True` (`82.0 tok/s`) |
| 19 | `needle_8k_multi` | `long_context` | yes | PASS | **PASS** | `stop` | `5.27` | `105` | `57` | `got=2006 exp=2006` (`63.5 tok/s`) |
| 20 | `needle_33k` | `long_context` | no | PASS | **PASS** | `stop` | `13.75` | `38` | `0` | `HELIOS-QUARTZ-58203` (`2,414 tok/s` prefill, `60.6 tok/s` decode) |

### 5.4 Analysis of the Single Miss (`zh_tech_02`)

The `zh_tech_02` prompt specifies an activation matrix of shape `M=1024, H=5120` packed as symmetric INT8 (1 B/elem) plus one FP16 scale per 32 elements (2 B/group), giving `5,570,560` bytes total. Because the prompt opens with *"在双节点 TP=2 预填充场景中... 计算单个节点打包后需要发送的精确总字节数"* (asking for bytes sent by a single node in a 2-node `TP=2` prefill), the model assumed `H` was sharded across 2 ranks and computed `5,570,560 / 2 = 2,785,280` bytes cleanly with `finish_reason=stop`. That is a prompt-ambiguity mismatch rather than an arithmetic error.

### 5.5 Post-Battery Cluster Health

- **Health endpoint:** `{"status": "ok", "vision": "ok"}`
- **Memory & Swap:**
  - `asus`: `MemAvailable` `9.19 → 8.11 GiB`, Swap `145.87 → 145.87 MiB` (`0.0 MiB` growth)
  - `msi`: `MemAvailable` `8.24 → 7.10 GiB`, Swap `84.34 → 82.03 MiB` (`-2.31 MiB`)
- **Errors:** `0` CUDA/NVRM errors, `0` capture failures.

---

## 6. Operational Notes & Rollback

- **Enable runtime abliteration (opt-in):**
  ```bash
  ABLIT_SCALE=1.0 bash dsv41-tensorfold-a/scripts/launch_tf_tp2.sh restart
  ```
- **Rollback to `v1.53`:**
  ```bash
  IMAGE=dsv41-tf-surgical:v1.53 bash dsv41-tensorfold-a/scripts/launch_tf_tp2.sh restart
  ```
- **Run license firewall, Z3 proofs, and invariant tests:**
  ```bash
  /home/jeff/Projects/agy/local-AI/.venv/bin/pytest dsv41-tensorfold-a/tests -v
  ```
- **Follow-up recommendation:** Clarify whether `M×H` in `zh_tech_02` represents the per-rank or global tensor before TP sharding so future `M6-4` runs measure arithmetic rather than wording assumptions.
