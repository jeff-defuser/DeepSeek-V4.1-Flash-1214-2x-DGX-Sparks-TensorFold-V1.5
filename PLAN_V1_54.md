# `PLAN_V1_54.md` — Zero-Rebuild Memory Reclaim + `V1.54` Upstream Cherry-Pick Plan

- **Repo / Stack:** `dsv41-tensorfold-a` (`TensorFold-Surgical`, `2× NVIDIA DGX Spark`: `asus` Rank 0 + `msi` Rank 1)
- **Current Live Baseline:** `dsv41-tf-surgical:v1.53` (`ashhart/TensorFold@83b5b7f1` + MiaAI `v1.4.2` `0001..0093` + surgical `0094..0108`)
- **Upstream Reference:** `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` (`v1.4.3`–`v1.5.2`, Apache-2.0)
- **Rollback Images (keep untouched on both Sparks):** `:v1.53`, `:v1.52-lean`, `:v3-6-cert-t`, `:golden`, `:golden-s4`
- **Hard Rules:**
  - Keep `Stage-C C1-A` weights (`KLD 0.015441`), `EXPERT_TOPP=""` (unpruned `1.0`), `CertHead`, and surgical patch `0108`.
  - Keep **0 `AGPL-3.0`** code (verify with `pytest dsv41-tensorfold-a/tests -v`).
  - Do **not** include MiaAI `0110` (overlaps surgical `0102`) or `0111`–`0113` (MiaAI issue `#282` greedy output shift is still open/unexplained).
  - Flip `ABLIT_SCALE` default from `1.0` to `0` for daily agentic work (stock `0-ULP` Stage-C fidelity; keep `ABLIT_SCALE=1.0` opt-in).

---

## Phase 1 — Zero-Rebuild Memory Reclaim & Vision Streaming Loader (`v1.53` Image)

All five MiaAI `v1.5.2` memory-reclaim settings are already compiled into `dsv41-tf-surgical:v1.53` (`ashhart/TensorFold@83b5b7f1`, `cuda_model.zig`; surgical `0094` already patches `ex_stacks.zig` for hybrid Stage-C). This phase requires **zero Docker/Zig rebuild**.

### 1.1 Add the 5 Memory-Reclaim Env Vars

Add these toggles and env vars to:
1. `dsv41-tensorfold-a/scripts/launch_tf_tp2.sh`
2. `dsv41-tensorfold-a/systemd/dsv41-tf-rank0.service`
3. `dsv41-tensorfold-a/systemd/dsv41-tf-rank1.service`

Env vars to pass to both `dsv41-tf` engine containers:
- **NCCL trim (`~1.13 GiB` shmem saved/Spark):**
  - `NCCL_MAX_NCHANNELS=4`
  - `NCCL_BUFFSIZE=2097152`
  - `NCCL_PROTO=Simple` (valid because `TF_COMM_BACKEND=roce` handles decode and `<= 1 MiB` collectives)
- **glibc malloc tuning (`~1.4 GiB` heap/arenas reclaimed/Spark):**
  - `MALLOC_ARENA_MAX=2`
  - `MALLOC_MMAP_THRESHOLD_=131072`
  - `MALLOC_TRIM_THRESHOLD_=131072`
- **Engine GPU/host memory reclaim:**
  - `TF_DSV41_ARENA=pack` (packs permanent boot GPU buffers into 1 contiguous mapping)
  - `TF_DSV41_EX_STACKS=1` (reads expert `suh`/`svh` stacks in place; `~0.55 GiB` saved/Spark)
  - `TF_DSV41_STREAM_LAZY=1` (allocates `256 MiB` 1M-ctx stream top-k scratch only during streaming prefills)

In `launch_tf_tp2.sh`, expose opt-out defaults matching MiaAI's pattern (`ENGINE_NCCL_TRIM=1`, `ENGINE_MALLOC_TUNING=1`, `ARENA=pack`, `EX_STACKS=1`, `STREAM_LAZY=1`).

### 1.1b Flip `ABLIT_SCALE` Default to `0` (Stock `0-ULP` Fidelity)

Update the default from `1.0` to `0` in all three places:
- `dsv41-tensorfold-a/scripts/launch_tf_tp2.sh` (`ABLIT_SCALE="${ABLIT_SCALE:-0}"`)
- `dsv41-tensorfold-a/systemd/dsv41-tf-rank0.service` (`-e TF_DSV41_ABLIT_SCALE=0`)
- `dsv41-tensorfold-a/systemd/dsv41-tf-rank1.service` (`-e TF_DSV41_ABLIT_SCALE=0`)

Keep `ABLIT_PATH=/assets/ablit_piecrust_1214.bin` wired so `ABLIT_SCALE=1.0` remains a one-flag opt-in whenever needed.

### 1.2 Port MiaAI `#284` Streaming Vision Loader

Update `dsv41-tensorfold-a/upstream/tools/vision/vision_encoder.py` from MiaAI commit `3168524d` (`#284`) while **keeping** your V1.53 fail-closed health/503/preload error handling intact:
- Add `_drop_page_cache(path)` using `os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)`.
- In `load()`, stream tensors one-by-one from the safetensors shard directly into pre-allocated GPU parameters (`dst.copy_(t, non_blocking=False)`) with strict missing/unexpected key and shape checks, then drop shard page cache and run `gc.collect(); torch.cuda.empty_cache()`.
- Keep `VISION_PRELOAD=1` and `VISION_IDLE_UNLOAD_S=30` (do not revert to `VISION_PRELOAD=0`).

### 1.3 Deploy Phase 1 & Verify

1. Sync updated `systemd` units to `asus:~/.config/systemd/user/dsv41-tf-rank0.service` and `msi:~/.config/systemd/user/dsv41-tf-rank1.service`, reload user systemd daemons (`systemctl --user daemon-reload`), and sync `vision_encoder.py` to `msi:~/.cache/dsv41-tf-surgical/vision/vision_encoder.py`.
2. Restart the cluster (`bash dsv41-tensorfold-a/scripts/switch_cluster_mode.sh dsv41-tf` or `launch_tf_tp2.sh restart`).
3. **Verification Gates (all must PASS):**
   - **Boot logs:** Confirm `TF_DSV41_EX_STACKS`, `TF_DSV41_ARENA=pack`, `CertHead`, and `ablit` initialize cleanly with zero CUDA/NVRM errors and zero prepared-weight errors.
   - **RAM headroom:** Check `MemAvailable` and swap on both `asus` and `msi` (`free -h`, `/proc/meminfo`). Target: clear jump from `4.5–5.3 GiB` (`WATCH`) to `>= 7 GiB` (`PASS`) on both ranks, `0` NVRM errors.
   - **Vision E2E:** Confirm `/health` returns `{"status": "ok", "vision": "ok"}`, idle unload after 30 s succeeds, and post-idle-unload image request + warm image request both return HTTP `200` with accurate descriptions and zero swap growth.
   - **`c=1` SHA-256 bit-identity:** Run 3 repeats of the V1.53 idle `c=1` seeded sampling check (`seed=1234`, `T=0.7`, `top_p=0.9`, `"Write four sentences about a lighthouse keeper."`, `thinking=false`, `max_tokens=160`) and verify **3/3 SHA-256 bit-identical** outputs (record the new stock `ABLIT_SCALE=0` hash as the Phase 2 baseline).
   - **Speed sanity:** Quick `c=1` decode check confirms no throughput regression vs `~60 tok/s`.

**Phase 1 Rollback:** If `TF_DSV41_EX_STACKS=1` or `TF_DSV41_ARENA=pack` causes any boot or parity issue with Stage-C prepared weights, disable only that single flag (`EX_STACKS=0` or `ARENA=0`), re-verify, and keep the remaining flags.

---

## Phase 2 — `V1.54` Image Build (Upstream Cherry-Picks `0094`–`0118`)

Build `dsv41-tf-surgical:v1.54` by cherry-picking 11 verified, non-v1.5.0 Apache-2.0 patches from `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` (`zig/patches-upstream/`).

### 2.1 Selected Upstream Patches (11 Total)

| MiaAI Patch | Issue / PR | Purpose |
|---|---|---|
| `0094-dsv41-0094-open-engram-before-check.patch` | `#242` / `#243` | Prevent TP2 fail-fast crash when first request after restart resumes a session at `N-1` tokens |
| `0096-dsv41-0096-vision-retry-connect-after-missed-probe.patch` | `#229` | Retry vision connect independently of stale 250 ms `/health` probe cache |
| `0100-server-0100-dsml-malformed-param-recovery.patch` | `#176` | Accept DSML params omitting `string="true"\|"false"` in whole + streaming parsers |
| `0105-sessions-0105-idle-recency.patch` | `#245` | Preserve idle chat LRU eviction order when sibling agents share a hot prefix |
| `0108-server-0108-hide-dsml-opener-at-token-limit.patch` | `#246` | Withhold bare DSML opener cut at `max_tokens` + Unicode `pyLstrip` streaming parity |
| `0109-dsv41-0109-topk-max-ept-45.patch` | `#251` | Raise CUDA index top-k `MAXEPT` from `31` (`127K`) to `45` (`184K` keys) |
| `0114-server-0114-tool-choice-none-keep-prompt-tools.patch` | `#272` / `#277` | Keep offered tools in rendered prompt on `tool_choice="none"` to preserve prefix cache |
| `0115-dsv41-0115-preimage-swap-snapshot.patch` | `#265` | Preserve pre-image text snapshot on image swaps (avoids cache misses/leakage) |
| `0116-server-0116-dsml-nested-markup.patch` | `#266` / `#273` | Support unspaced `<｜DSML｜parameter>` and nested DSML blocks in whole + streaming parsers |
| `0117-core-0117-deliver-decode-before-finals.patch` | `#279` / `#281` | Flush active decode tokens (`deliverReady`) before blocking on joiners' `runFinals()` |
| `0118-dsv41-0118-vision-image-read-deadline.patch` | `#271` | Respect absolute image read deadline on active vision socket instead of failing after 3 missed pings |

**Explicitly Excluded:**
- `0110-dsv41-0110-exl3-l2-evict-hints.patch` (overlaps surgical `0102-fast-greedy-chain-and-x3ld-l2-hints.patch`).
- `0111`, `0112`, `0113` (MiaAI `v1.5.0` — hold until issue `#282` greedy output shift is root-caused).

### 2.2 Patch Placement & Conflict Check

1. Fetch the 11 `.patch` files from `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` into `dsv41-tensorfold-a/upstream/patches-upstream/` (keeping original upstream filenames for clear provenance).
2. Update `dsv41-tensorfold-a/upstream/Dockerfile`:
   - Update upstream patch count check from `test "${count}" -eq 92` to `test "${count}" -eq 103`.
3. Update `dsv41-tensorfold-a/upstream/UPSTREAM_PIN.json` and `dsv41-tensorfold-a/NOTICE` to record the cherry-picked MiaAI commits/patches (Apache-2.0).
4. Dry-run `git apply --check` across all 103 `upstream/patches-upstream/*.patch` followed by all 15 `patches-surgical/*.patch` (`0094..0108`).
   - If any hunk conflicts (most likely around `0109` launch contracts or `0115` session marks), resolve minimally in the cherry-picked patch and document the adjustment.

### 2.3 Build, Distribute & Verify `dsv41-tf-surgical:v1.54`

1. Run local pytest + license firewall + Z3 formal proofs:
   ```bash
   /home/jeff/Projects/agy/local-AI/.venv/bin/pytest dsv41-tensorfold-a/tests -v
   ```
2. Build `dsv41-tf-surgical:v1.54` cleanly via `dsv41-tensorfold-a/upstream/Dockerfile` on `asus` (preserving `:v1.53` untouched), run Zig unit tests inside the build/container (`stream_dsml_test`, `lane_review_test`, surgical tests), and transfer the image to `msi` over CX7 (`10.1.1.10 <-> 10.1.1.11`), verifying identical binary SHA-256 on both Sparks.
3. Point `scripts/launch_tf_tp2.sh`, `systemd/dsv41-tf-rank0.service`, and `systemd/dsv41-tf-rank1.service` to `dsv41-tf-surgical:v1.54`, sync systemd units, and restart.
4. **Live `V1.54` Certification Gates:**
   - **Exact parity (`c=1`):** Verify greedy bit-identity and seeded `T>0` (`seed=1234`, 3/3 SHA-256 match) against the V1.53 baseline.
   - **Agent/tool-calling checks:**
     - `tool_choice="none"` with offered tools hits prompt cache (`cached_tokens > 0`, `tool_calls=None`) (`0114`).
     - Nested/unspaced DSML tool-call parsing passes in both streaming and non-streaming modes (`0100`, `0108`, `0116`).
   - **Vision & image-swap cache check:** Pre-image text prefix stays cached across image swaps (`0115`), multi-image batch completes without `503 VisionIo` (`0118`), `/health` reports `"vision": "ok"`.
   - **Long-context (`> 128K`) & graph cache health:** Confirm `0` capture failures (`0108`), `MemAvailable >= 7 GiB` on both Sparks, `0` NVRM errors, and `0` swap growth.
5. Write `dsv41-tensorfold-a/reports/V1_54_memory_reclaim_and_upstream_cherrypicks_report.md` and update `dsv41-tensorfold-a/README.md` with the verified live metrics.

---

## Optional Follow-Up (Only If Requested)

- **20-task battery rerun:** Re-run with `max_tokens=8192+` to separate real accuracy from the harness's old `2048`-token thinking cap.
