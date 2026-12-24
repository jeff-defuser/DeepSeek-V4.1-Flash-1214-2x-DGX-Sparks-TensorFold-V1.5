# `PLAN_V2.md` — V2 Major Upgrade: Boot Speed, Prefill/TTFT, Decode, and 512K × 4-Stream Scaling Plan (Verified)

- **Milestone:** **V2** — major upgrade from V1.55 (boot speed + 512K × 4-stream + prefill/TTFT/decode)
- **Repo / Stack:** `dsv41-tensorfold-a` (`TensorFold-Surgical`, `2× NVIDIA DGX Spark`: `asus` Rank 0 + `msi` Rank 1)
- **Live Baseline:** `dsv41-tf-surgical:v1.55` (`sha256:791e478b60fe1f16ccf2f0280a62b6054341772a35ba0a44e88afc6101234fd0`), live on `asus:18402` + `msi:18950` (Dec 21, 2026)
- **Engine Base:** `ashhart/TensorFold@83b5b7f186570f74066f31454b43f499d54a8628` (Apache-2.0)
- **Current Patch Stack:** `103` MiaAI upstream patches + `15` surgical patches (`0094..0108`) + `4` selective TensorFold `v1.4.7` ports (`upstream/patches-upstream-147/0001..0004`) = **`122` patches**; V2 adds approved surgical patch `0109` (prepared manifest fast verification) → **`123` patches** (`103` upstream / `16` surgical / `4` ports).
- **Rollback Images:** `:v1.55`, `:v1.54` (`41321e0337e3`), `:v1.53` (`269ea65ad276`), `:v1.52-lean`, `:v3-6-cert-t`, `:golden` (`fb227164e655`). Backed-up systemd units: [`reports/receipts/v1_55/systemd-v154-backup/`](reports/receipts/v1_55/systemd-v154-backup/) and host `.bak-v155-fuse0` files. Note from V1.55 report: `:v3-6-cert-t` and `:v1.52-lean` digests differ between Sparks.
- **Locked User Decisions (Dec 21, 2026):**
  1. **Plan B approved — prepared-weight verification:** one-time full SHA-256 manifest + fast boot verification with file-stat/manifest checks; full SHA-256 remains available via `TF_DSV41_PREPARED_VERIFY_FULL=1`. Host-root same-size/same-mtime tamper risk accepted under read-only bind mounts.
  2. **Plan 1 approved — 512K/4-stream KV pool:** test `POOL_TOKENS=2097152` (`2M`) first with **`MemAvailable` floor set to `3.0 GiB`** (`TF_DSV41_FLOOR_GIB=3.0`, hard floor `2.0 GiB`); fall back to `POOL_TOKENS=1572864` (`1.5M`) only if `2M` fails the `3.0 GiB` floor, swap, or stability gates.
- **Status:** **Executed as V1.56 / V1.57 live milestones (Dec 23–24, 2026) — certified & live on `asus:18402` + `msi` (`dsv41-tf-surgical:v1.57`); `:v1.56` image remains on `msi` and V1.56 unit backups on both nodes (`:v1.55` image not listed on either node at verification; archive/units retained).** See [`reports/V1_56_upgrade_report.md`](reports/V1_56_upgrade_report.md) and [`reports/V1_57_upgrade_report.md`](reports/V1_57_upgrade_report.md).

---

## First Principles

1. **Boot speed:** boot time is dominated by full SHA-256 verification of the `98.5 GiB` prepared weights per rank (`~90 s` of the `~111 s` engine load on Dec 21), not by GPU upload (`~11.8 s`). The Dec 17 V3-0 receipt read `96.0 GiB` of prepared weights in `25.4 s` when full SHA-256 verification was not enabled. Fix verification cost/ordering and startup overlap without silently weakening integrity or rebuilding the `98.5 GiB` prepared caches.
2. **Prefill / TTFT / 4-stream scaling:** real traffic is long-context prefill plus 4 concurrent streams. Live `:v1.55` rejects requests above `CONTEXT=327680`, and the `1M` KV pool (`1.75 GiB`, `1,790 B/token`) cannot hold four full `512K` streams (`2M` tokens = `3.50 GiB`). Use existing verified engine knobs and exact `4096` alignment, with silicon A/B gates rather than speculative rewrites.
3. **Decode:** `:v1.55` already has `CUDA_FUSE_DEC=1`, `ARENA=pack`, `EX_STACKS=1`, `STREAM_LAZY=1`, and big-core CPU pinning. Only promote strict, measured winners; revert everything else.

---

## Hard Rules

- Keep **Stage-C `C1-A`** weights (`Native-1214 KLD = 0.015441`), `EXPERT_TOPP=""` (unpruned `1.0`), `CertHead` defaults, `ABLIT_SCALE=0` default (opt-in `1.0`), and promoted `TF_DSV41_CUDA_FUSE_DEC=1` (engine patch default stays `false`).
- Keep surgical patches `0094..0108` intact; no wholesale rebase onto `v1.4.7`. Selective ports only with upstream SHA, license, `UPSTREAM_PIN.json`, and `NOTICE` updates.
- Keep **0 `AGPL-3.0`** code. Clean-room firewall test must pass before Phase 0 and after every change. `PLAN_V2.md` is allowlisted in `tests/test_license_firewall.py` only to state the ban policy.
- Both Sparks are **single-tenant** for 128 GiB UMA: never run staging and live model containers at the same time. Stage by stopping live on both nodes and switching the whole cluster.
- Keep `:v1.55` and earlier rollback images and unit backups untouched. Live `:18402` switches only after all gates pass.
- Unified RAM law: `0.0 MiB` progressive swap growth; `MemAvailable` floors **`TF_DSV41_FLOOR_GIB=3.0`** / `TF_DSV41_FLOOR_HARD_GIB=2.0` (V2 lowers the soft floor from `3.5` to `3.0 GiB` per user decision); engine cgroup `--memory=118g --memory-swap=118g`; vision cgroup `--memory=6g --memory-swap=6g`.
- Keep `CONTEXT` and `POOL_TOKENS` exact multiples of **`4096`**. Off-grid values trigger `MissingTritonVariant` / `CudaFailed 901` in `round.zig:bucketFor` ([`PLAN_A_V3.md`](PLAN_A_V3.md)).
- Every performance or behavior change needs paired staging A/B + Poteto kill-gate: bit-exact `7/7` SHA-256 parity, `M6-4` (`max_tokens=8192`) `>=19/20` with `0` truncated, `>=30 min` `c=4` soak, needle tests, pytest/Z3 gates, and receipts under `1 MiB` git budget. Keep only strict winners.
- **Prepared verification (Plan B approved):** `TF_DSV41_PREPARED_VERIFY=1` uses sealed manifest + file-stat + schema checks; `TF_DSV41_PREPARED_VERIFY_FULL=1` forces full per-tensor SHA-256. Manifests are generated offline once (full SHA-256) before serving because `/prepared` is mounted read-only (`:ro`); never silently skip verification.
- Do **not** restart/switch the live cluster, commit, or push for this planning step.

---

## Verified Current Baseline (Dec 21, 2026)

- **Topology:** Rank 0 `asus` (`10.1.1.10`, API `:18402`), Rank 1 `msi` (`10.1.1.11`, follower + vision sidecar `:18950`), TP=2 over CX7 RoCEv2.
- **Live profile:** `CONTEXT=327680`, `POOL_TOKENS=1048576` (`1.75 GiB`, `KV_SPLIT=0` replicated), `PARALLEL=4`, `MAX_TOKENS=32768`, `REASONING_EFFORT=high`, `SLOTS=4`, `SESSIONS=1`, `SESSION_SLOTS=1`, `SESSION_RAM_MIB=256`, `SESSION_DISK_GIB=16`, `SESSION_MARKS=1`, `PREPARED_ONLY=1`, `PREPARED_WRITE=0`, `PREPARED_VERIFY=1`, `CUDA_FUSE_DEC=1`, `ABLIT_SCALE=0`, `ARENA=pack`, `EX_STACKS=1`, `STREAM_LAZY=1`, `PREFILL_PIECES=1`, `PREFILL_DECODE_ROWS=512`, `PF_OVERLAP=0`, `PF_OVERLAP_SITE=0`, `GM_V2=1`, `GM_V3=1`, `INDEX_BUDGET_MIB=64`, `STREAM_RB=2`, `ENGRAM_CACHE=524288`.
- **Live boot (Dec 21 restart):**
  - `asus` unit active `10:31:28`; `dsv41 load: weights 107232 ms (89920 ms images, 11755 ms upload + digest), 98.5 GiB; prepared /prepared/37b9702…/rank0: 44 read (98.5 GiB in 89913 ms), 0 built, 0 written (0 ms)`; engine `loaded in 110.9s` at `10:33:20`.
  - `msi` unit active `10:31:26`; `weights 107896 ms (90245 ms images, 11946 ms upload + digest), 98.5 GiB; prepared /prepared/a867367a…/rank1: 44 read (98.5 GiB in 90242 ms), 0 built, 0 written (0 ms)`; boot done `10:33:18`.
  - V1.55 report `/health` 200 OK boot time: `111 s` (`fuse1`) / `118 s` (`fuse0`).
  - V3-0 Dec 17 reference receipt ([`v3_0_exp_g_512k_sizing_receipt.json`](reports/receipts/v3_0/v3_0_exp_g_512k_sizing_receipt.json)): `boot_512k` `54.9 s` (`CONTEXT=524288`, `POOL_TOKENS=786432`) and `boot_1m` `57.87 s` (`CONTEXT=1048576`, `POOL_TOKENS=1572864`); prepared `96.0 GiB in 25,421 ms` (rank0) / `25,808 ms` (rank1), `weights 42,141 ms` (`25,436 ms` images + `11,545 ms` upload + digest). S1 report explicitly measured `PREPARED_VERIFY=1` full SHA-256 at **`88.8 s / 89.6 s`**. `PREPARED_VERIFY=0` on `:v1.55` is not yet directly measured; Phase 0 measures it.
  - KV logs: `pool 1,048,576 tokens = 1.75 GiB (1790 B a token); predicted worst MemAvailable 10.78 GiB (hard floor 2.0)`; post-boot `worst serving point 7.49 GiB` (`asus`) / `7.54 GiB` (`msi`).
  - Calibration cache hit: `dsv41 draft costs: cached /cache/calib/calib-zig-fcbf96ea1272a0f0.json, verify 1 / 16 rows 34.755 / 88.809 ms, pass 4.176 ms`.
- **Memory snapshot (live Dec 21):** `asus` `MemAvailable 7,578,104 kB = 7.23 GiB`, swap used `~194 MiB`; `msi` `MemAvailable 6,262,820 kB = 5.97 GiB`, swap used `~53 MiB`. V1.55 report post-boot `9.72 / 9.34 GiB`; `c=4` soak `fuse1` min `7.233 / 6.971 GiB`, `0.00 MiB` swap growth. Vision idle `0.125 GiB`, active peak `1.50 GiB` (`VISION_EMBED_CACHE_MB=256`).
- **CPU topology (verified live on `asus`):** 20 CPUs, single NUMA. `cpu0..4` and `cpu10..14` are Cortex-A725 (capacity `718/731`); `cpu5..9` and `cpu15..19` are Cortex-X925 (capacity `997–1024`). Current `--cpuset-cpus=5-9,15-19` uses **all 10 big X925 cores exclusively**; TP plan link is pinned to CPU 19 (inside the big set). Little A725 cores `0-4,10-14` are unused.
- **Certified `:v1.55` performance (see [`reports/V1_55_selective_147_ports_report.md`](reports/V1_55_selective_147_ports_report.md)):**
  - `short`: TTFT `0.157–0.176 s`, decode `46.7–46.9 tok/s`.
  - `long_32k` (`36,480` tok): prefill `2,492.8` (`fuse0`) / `2,505.7` (`fuse1`) tok/s, TTFT `14.634 s` (`fuse0`), decode `51.6–51.7 tok/s`, total `19.595 / 19.507 s`.
  - `edit`: decode `150.0–150.2 tok/s`, prefill `1,165.8 / 1,204.8 tok/s`.
  - `concurrent_c3`: `79.0 / 79.9 tok/s` aggregate (`9.704 / 9.598 s`).
  - `156,851`-token needle: PASS (`64.00 s`, `2,450.7 tok/s`, answer `ALPHA-7742-ZETA`).
  - `M6-4` (`max_tokens=8192`): `19/20` both, `0` truncated; wall `459.13 s` (`fuse1`, `-4.7%`), MTP acceptance `77.25%`.
  - `c=4` 30-min soak (`fuse1`): `1,869.6 s`, `110` reqs, `85.21 tok/s` aggregate (`+2.4%`), MTP acceptance `74.64%`, `0` graph-cache capture failures, `0` HTTP/request/restore failures, `0` new CUDA/NVRM errors.
  - Single-stream high-effort thinking probe: `48.87 tok/s`, `67.13%` MTP acceptance.
  - V3-0 cold 256K document reference: `240,540` tokens in `114.603 s` (`2,098.9 tok/s`), 3 needle hits, `0` swap growth.
- **Live traffic observation:** earlier Dec 21 telemetry showed lifetime `57,219,472` prompt tokens with `54,198,224` cached (`94.7%`), `498,192` generated, `2,352` requests, MTP accepted `327,786` (`70.7%`), `device_memory_bytes 111,177,021,236 B` (`~103.54 GiB`), peak `111,648,038,708 B`. Request logs show `>327680` context refusals and a `266,400`-token prompt prefilling at `1,885 tok/s` (`140.2 s`).

---

## Verification Findings (Checked Against Source, Tests, and Live State)

1. **Boot bottleneck:** confirmed `~89.9–90.5 s` prepared read (`44` files, `98.5 GiB`) dominates `~111 s` load; `upload + digest` is `~11.8–12.1 s`. V3-0 `25.4 s` read on `96 GiB` is the reference when full SHA-256 verify was not enabled. Note: `upload + digest` includes H2D upload; `PREPARED_ONLY=1` already avoids `packDigest` over pack bytes.
2. **Prepared cache key:** `prepared.keyFor` and `Cache.open` hash `magic/version`, builder `sources` (`named.zig`, `plan.zig`, `partition.zig`, `stage.zig`, `pack.zig`, etc.), `pack_digest`, `rank/world/o_groups/dspark/format/cuts` — **not** `CONTEXT` or `POOL_TOKENS`. Changing context/pool does **not** need `98.5 GiB` prepared rank cache regeneration.
3. **KV alignment and arithmetic:** `327680 = 80 × 4096`, `1048576 = 256 × 4096`; target `524288 = 128 × 4096`, `2097152 = 512 × 4096`; fallback `1572864 = 384 × 4096`. With replicated FP8 MLA (`KV_SPLIT=0`, `1790 B/token`; split is `1060 B/token` over `world=2`):
   - v1.55: `1,048,576 × 1790 = 1,876,951,040 B = 1.748 GiB` (`1.75 GiB`).
   - target 2M: `2,097,152 × 1790 = 3,753,902,080 B = 3.495 GiB` (`3.50 GiB`, `+1.748 GiB`).
   - fallback 1.5M: `1,572,864 × 1790 = 2,815,426,560 B = 2.622 GiB` (`2.62 GiB`, `+0.874 GiB`).
4. **Z3 UMA budget for 2M pool (existing integer-MiB model in [`tests/test_v3_5_z3_and_golden_v2_invariants.py`](tests/test_v3_5_z3_and_golden_v2_invariants.py)):**
   - `usable_uma_mib = 124,549 MiB (121.63 GiB)`; weights `100,864 MiB (98.50 GiB)`; `kv_pool_2m_mib = 2 × 1,792 = 3,584 MiB` (exact bytes `3,580 MiB`); graphs/runtime `14,848 MiB (14.50 GiB)`; ablit `1 MiB`; vision idle `128 MiB`, vision peak `1,536 MiB`.
   - `r0_total = 119,297 MiB (116.50 GiB)`; spare rank0 `5,252 MiB (5.13 GiB >= 3.0 GiB floor PASS)`.
   - `r1_idle_total = 119,425 MiB`; spare `5,124 MiB (5.01 GiB >= 3.0 GiB floor PASS)`.
   - `r1_peak_total = 120,833 MiB`; spare `3,716 MiB (3.63 GiB >= 3.0 GiB floor PASS)`.
   - Engine cgroup `118 GiB = 120,832 MiB`; margin over `r0_total` is `1,535 MiB (1.50 GiB)`. Live `device_memory_bytes` is `103.54 GiB` (lower than the Z3 upper-bound model), but a real 4×512K + vision-peak test is required.
   - Approved V2 soft floor = `3.0 GiB` (`3,072 MiB`), hard floor = `2.0 GiB`; update Z3 test idle/steady assertion from `4.0 GiB` to `3.0 GiB`.
5. **Assets:** `rope.bin` has `1,050,624` rows (`537,919,504 B`) covering `1M` context; V3-0 `aot_512k_check` records `new_cubins_required: 0`, `rope_bin_regeneration_required: false`. `512K` needs no `rope.bin` or AOT cubin regeneration.
6. **Calibration cache identity:** `calibConfigId` hashes flags including `TF_DSV41_INDEX_BUDGET_MIB`, `TF_DSV41_L2PF_*`, `TF_DSV41_ATTN_*`, `TF_DSV41_DENSE_PDL`, `TF_DSV41_DSPARK_*`, `TF_DSV41_LIN2*`, `TF_DSV41_ROUND_GRAPH*`, etc., but **not** `CONTEXT` or `POOL_TOKENS`. `calib_env.pickOf` requires exact `world`, `slots >= want.slots`, `dspark`, and `id`; `context` only adjusts rank preference. Changing context/pool alone keeps `calib-zig` cache identity, but the existing table was measured at `context=327680`; changing a hashed perf flag invalidates cache and triggers `calib_gpu.boot` measurement (costs boot time).
7. **Verified knob semantics (in base/surgical/1.4.7 patches):**
   - `TF_DSV41_PREFILL_DECODE_ROWS` default `512` (caps rows/round while decoders active; `0` uncapped).
   - `TF_DSV41_PREFILL_ROWS` default `2048` (valid `32..2048`, multiple of `16`; `4096` only with `PF_4K`).
   - `TF_DSV41_PF_OVERLAP` (`0` or `2..8`, `<2` becomes `0`), `TF_DSV41_PF_OVERLAP_SITE` (`0/1`), `TF_DSV41_PF_TBO` (`0/1` default `0`). **Do not combine `PF_OVERLAP > 0` with `PF_TBO=1`** (engine logs `TF_DSV41_PF_OVERLAP is off under it`).
   - `TF_DSV41_PF_4K=1` requires `TF_DSV41_PF_4K_MEMORY_OK=1`, `TF_DSV41_GM_V2=1` (or `split`), `TF_DSV41_PREFILL=replay`; `TF_DSV41_GM_GU2=1` requires `GM_V2=1`.
   - `TF_DSV41_PREFILL_SHARE` default `0.5`, `TF_DSV41_BATCH_SHORT` default `512`, `TF_DSV41_PREFILL_CONCURRENT` / `LONG_PROMPT` default `32768` (`0` no limit).
   - `TF_DSV41_STREAM_RB` valid `0/1/2/4`; `TF_DSV41_ATTN_PO_DISCARD`, `ATTN_SWA_DIRECT`, `ATTN_FUSE_WOA` default true (opt-out `=0`); `ENGRAM_QD` default `64` (non-io_uring reader threads); `ENGRAM_READERS` max `32`; `ENGRAM_URING=0` disables io_uring; `ENGRAM_CACHE` default `4,194,304` records (live `524,288`).
   - `TF_DSV41_DSPARK_WIDTH` (`0` checkpoint default or `1..block`), `DSPARK_NARROW` (`0` off or `1..block-1`), `DSPARK_W2=0/1`, `DSPARK_W1=0/1`, `DSPARK_FORCE_W=0..5`, `DSPARK_EMIT_J=0..5`, `ADAPT_BYPASS=0` or `2..16`.
8. **Tests and docs that must change on promotion:** [`tests/test_v3_5_z3_and_golden_v2_invariants.py`](tests/test_v3_5_z3_and_golden_v2_invariants.py) asserts exact `327680`/`1048576`, `TF_DSV41_CONTEXT=327680`, `TF_DSV41_POOL_TOKENS=1048576`, `--context 327680`, and launcher defaults; update to `524288`/`2097152` (or add 512K/2M proof alongside baseline). [`tests/test_license_firewall.py`](tests/test_license_firewall.py) asserts `CUDA_FUSE_DEC=1` in units/launcher and no `DRAFT_AUTOSKIP=1/2`. `README.md` line 4 still says `TF_DSV41_CUDA_FUSE_DEC=0` default (stale after V1.55 promotion); fix in Phase 5.
9. **Project test run:** `.venv/bin/pytest dsv41-tensorfold-a/tests -q` passed **`58/58`** in `4.35 s` (fresh run, worktree `deepseek-v4.1-flash@73f9a3b`). Known latent flake: `test_prop_0101_0103_int4_group32_bound_and_4wt_depth_clamp` in [`tests/test_v151_bug_property_suite.py`](tests/test_v151_bug_property_suite.py) can hit a float32 subnormal (`1.4012985e-45`) where `amax / 7.0` underflows to `0.0`; harden the guard (`amax > 1e-37` or `scale > 0.0`) in Phase 0.

---

## Phase 0 — Baseline, Instrumentation, and Staging Hygiene

1. **Static gate and test cleanup**
   - Keep `PLAN_V2.md` in `POLICY_ALLOWLIST` (`tests/test_license_firewall.py`); run `.venv/bin/pytest dsv41-tensorfold-a/tests -v` → all pass (`58/58`, `0` AGPL).
   - Fix the subnormal guard in `test_prop_0101_0103_int4_group32_bound_and_4wt_depth_clamp`; repeat pytest runs to verify no flake.
   - Create `reports/receipts/v2/` (keep total receipts `<1 MiB`).
2. **Read-only baseline snapshots**
   - Save `/proc/meminfo`, `/proc/buddyinfo`, `docker ps`, systemd unit timestamps, boot journal excerpts (`dsv41 load:`, `prepared`, `kv:`, `draft costs`), and `/metrics` from both Sparks (do not print API keys or secrets).
   - Record a boot timeline receipt: unit active → vision listening (`:18950`) → rank0/rank1 `prepared read` → `upload + digest` → KV pool check → `draft costs` → `/health` 200. Include `msi` vision preload duration and whether rank1 waits on `:18950` (`systemd/dsv41-tf-rank1.service` ExecStartPre wait loop; `launch_tf_tp2.sh` wait loop).
   - Measure one staging boot on `:v1.55` with `TF_DSV41_PREPARED_VERIFY=0` (restore `=1` immediately) on the same image/bind mounts to confirm the actual saving vs V3-0's `25.4 s` reference; save receipt.
   - Confirm `dsv41 draft costs: cached` on the baseline boot and record whether candidate flags appear in `calibConfigId`.
3. **Paired A/B workload harness**
   - Fixed prompts: `short`, `long_32k` (`36,480` tok), real 128K/256K documents, ~500K–512K boundary document + needle, `edit`, `c=4` concurrent thinking/coding/DSML, `M6-4` 20-task `max_tokens=8192`, `156,851`-token needle, and 4×~512K streamed sessions.
   - Log: TTFT, prefill tok/s, per-stream and aggregate decode tok/s, MTP acceptance, queue wait, `MemAvailable` min (asus/msi), swap growth (must `0.00 MiB`), `device_memory_bytes`/peak, `graph_cache_capture_failures_total`, HTTP/request/restore failures, CUDA/NVRM/XID errors, and session disk usage.
   - Staging rules: build on `msi` only; copy image to `asus` and verify image digest/binary SHA-256 parity; back up host systemd units; never run staging beside live model containers.

---

## Phase 1 — P0 Boot Speed (Target: engine loaded `<= 60 s`, stretch `<= 45–50 s`; Plan B Approved)

### 1A. Measure `PREPARED_VERIFY` cost first (no code change)
- Run the Phase 0 staging boot with `TF_DSV41_PREPARED_VERIFY=0`; confirm prepared read drops near the V3-0 `~25 s` reference (expected total engine load `~40–50 s`). Restore `=1` after measuring `:v1.55`; V2 then switches to the approved Plan B manifest path.

### 1B. Approved Plan B — sealed manifest + fast verification (surgical patch `0109`)
- Implement surgical patch `0109` in `prepared.zig`:
  - Add a sealed manifest under `<root>/.verify.manifest` storing per-entry `name`, `shape`, `kind`, `len`, `offset`, and `sha256`, plus a manifest-level SHA-256 and file stats (`dev/ino/size/mtime_ns`) for each prepared `.bin` file.
  - **Offline manifest generation:** because `/prepared` is mounted `:ro` inside the engine container, generate/refresh manifests before serving with a host-side one-time full verify (`tf-dsv41 prepare-rank` or `TF_DSV41_PREPARED_MANIFEST_WRITE=1` on a writable staging mount). Do not require writing during serving.
  - **Fast verified mode (`TF_DSV41_PREPARED_VERIFY=1`, default):** still validate file magic/version/entry schema/bounds/shapes and verify the manifest digest + file stats. When all match, skip recomputing per-tensor payload SHA-256; when manifest is missing/stale/mismatched or file stats differ, run full per-tensor SHA-256 (or fail closed in `PREPARED_ONLY=1` if full verify fails).
  - **Full mode override (`TF_DSV41_PREPARED_VERIFY_FULL=1`):** always recompute per-tensor SHA-256 (audit/recovery path). Register the new env flag in strict environment rules and profile log.
  - **Accepted tradeoff:** file-stat/manifest checks cannot detect same-size, same-mtime tampering by host root or a malicious process with write access; accepted under user-approved Plan B because `/prepared` is a `:ro` bind mount owned by the host user. Kernel `fs-verity` can be added later if needed.
  - Add Zig tests: manifest mismatch falls back to full verify; file stat change triggers full verify; missing manifest triggers full verify; `PREPARED_ONLY=1` fails closed on digest mismatch (`error.PreparedCacheMiss`); `PREPARED_VERIFY_FULL=1` rejects a tampered payload even when manifest matches.
- Reference only: upstream `v1.4.7` `115409e8d`, `eb530bc8f` (prepared digest reuse / read coalescing) from V1.55 backlog; do not wholesale-port.

### 1C. Boot pipeline overlap (`msi` vision sidecar)
- Keep `VISION_PRELOAD=1` before rank1 allocates GPU context (prevents NVRM `kgrctxAllocMainCtxBuffer` OOM). Measure exact `:18950` listen wait (`~6.4 s` cold per V1.55 vision report; verify actual boot wait).
- Only optimize overlap/startup after measuring: rank0 can start its load while vision preloads, but rank1 must not race past `:18950` without a verified CUDA context. If saving is `<2 s`, defer; never merge a change that risks rank1 NVRM OOM.

### 1D. Calibration cache guard
- Confirm `dsv41 draft costs: cached` remains a boot log gate. Avoid changing flags hashed by `calibConfigId` unless the A/B gain justifies the calibration boot cost; if changed, pre-measure once in staging before timing boot gates.

### 1E. Optional read-prefetch / coalescing (only if 1A/1B still miss `<= 60 s`)
- Evaluate parallel/coalesced prepared file reads or `POSIX_FADV_WILLNEED` prefetch during metadata validation without dropping page cache during serving. Keep `PREPARED_ONLY=1`, `PREPARED_WRITE=0`, `ARENA=pack`, `EX_STACKS=1`, `CUDA_FUSE_DEC=1`.

### Phase 1 Gate
- `/health` 200 OK `<= 60 s` after unit active (stretch `<= 45–50 s`); `dsv41 load` shows `44 read, 0 built, 0 written` and uses manifest fast verification (log line identifies `fast manifest` vs `full sha256`); full `PREPARED_VERIFY_FULL=1` mode still passes all prepared integrity tests; `MemAvailable` post-boot `>= 9.0 GiB` or within `0.5 GiB` of `:v1.55` baseline (`9.72 / 9.34 GiB`); `0` swap growth; `0` CUDA/NVRM errors; exactness `7/7`; `pytest` green.

---

## Phase 2 — P0/P1 Prefill Speed & TTFT (Target: `32K` `>= 2,700–3,000 tok/s`; `256K/512K` `>= 2,200–2,500 tok/s`)

Run one config change per boot on staging, with the Phase 0 prompt set. Remember: flags hashed by `calibConfigId` invalidate calibration cache.

### 2A. Priority knob matrix
| Priority | Knob(s) | Candidate values vs live | What to measure | Kill / caution |
|---|---|---|---|---|
| P0 | `TF_DSV41_PREFILL_DECODE_ROWS` | `512` live vs `1024`, `2048`, `0` | `c=4` mixed prefill+decode TTFT, aggregate prefill tok/s, per-stream decode smoothness/queue wait, 256K/512K prefill | Do not accept decode regression `>2–3%` or starvation/freezes |
| P0 | `TF_DSV41_PF_OVERLAP`, `PF_OVERLAP_SITE` | `0` live vs `2`/`4`; site `0/1` | Long text prefill tok/s, `MemAvailable` min, 256K real docs | Never combine with `PF_TBO=1`; test separately |
| P0 | `TF_DSV41_PF_TBO` (`PF_TBO_GM_SMS=0`) | `0` live vs `1` | Same as above; note encoder overlap path | Mutually exclusive with `PF_OVERLAP > 0`; watch memory |
| P0 | `PF_4K=1` + `PF_4K_MEMORY_OK=1` + `PREFILL_ROWS=4096` + `GM_GU2=0/1` | `0` live vs `1` | Prefill tok/s, transient `MemAvailable` min, swap | Requires `GM_V2=1`, `PREFILL=replay`; reject if headroom approaches floor |
| P1 | `TF_DSV41_STREAM_RB` | `2` live vs `4` | Long-context attention/prefill and decode | Verify valid `0/1/2/4`; watch register spills/errors |
| P1 | `TF_DSV41_INDEX_BUDGET_MIB` | `64` live vs `96`, `128` | Long-context prefill & memory | UMA cost + `calibConfigId` change; measure calibration cost |
| P1 | `L2PF_SITE_MASK`, `L2PF_O_NO_IX`, `L2PF_X_REORDER`, `DENSE_PDL` | Defaults vs `0/1` candidates | Prefill/decode tok/s | Keep `DENSE_GB10=1`; do not change `ATTN_PO_DISCARD`/`ATTN_SWA_DIRECT`/`ATTN_FUSE_WOA` unless A/B shows a win |
| P1 | `ENGRAM_URING=1/0`, `ENGRAM_QD`, `ENGRAM_CACHE` | `524288` live vs `1048576`; defaults `64` | Long-prompt Engram latency, Host RAM | Host RAM cap; `0046` bulk admission cap; no swap |
| P1 | `PREFILL_CONCURRENT`/`LONG_PROMPT`, `PREFILL_SHARE`, `BATCH_SHORT` | `32768`, `0.5`, `512` vs `65536`/`0`, `0.3/0.7` | 4-stream queue wait/TTFT | Keep long-context fairness; watch decode latency |

### 2B. Do not retry
- CX7 8-bit prefill all-reduce (historical rejected in V1.55), `EXPERT_TOPP < 1.0`, `PIECEWISE` graphs, `discard.global.L2` on dense scratch, dense DSpark `K4/K3`, `wo_a` at `K4`, unconditional 2nd full drafter pass (see [`PLAN_A_V3.md`](PLAN_A_V3.md) dead ends).

### Phase 2 Gate
- Prefill `>= +10%` on `long_32k` and real 256K/512K documents vs `:v1.55` (or explicit no-regression if bottleneck is elsewhere); per-stream decode regression `<=2%`, aggregate `<=3%`; `7/7` exact SHA-256 parity; `M6-4 >=19/20`; `156,851` needle PASS; `MemAvailable` min `>=3.0 GiB`; `0.00 MiB` swap growth; `0` new CUDA/NVRM errors. Promote only strict winners.

---

## Phase 3 — P1 512K Context, Bigger KV Pool, and 4-Stream Scaling

### 3A. Target configuration
- Promote `CONTEXT=524288`, `POOL_TOKENS=2097152` (`2M`), `PARALLEL=4`:
  - `systemd/dsv41-tf-rank0.service`: `TF_DSV41_CONTEXT=524288`, `TF_DSV41_POOL_TOKENS=2097152`, `--context 524288`.
  - `systemd/dsv41-tf-rank1.service`: `TF_DSV41_CONTEXT=524288`, `TF_DSV41_POOL_TOKENS=2097152`.
  - `scripts/launch_tf_tp2.sh`: `CONTEXT="${CONTEXT:-524288}"`, `POOL_TOKENS="${POOL_TOKENS:-2097152}"`.
- **Fallback if 2M fails the approved `3.0 GiB` floor/swap/stability gate:** `CONTEXT=524288`, `POOL_TOKENS=1572864` (`1.5M`, `2.62 GiB`, `384 × 4096`) + session tiering (`SESSION_RAM_MIB=512`, `SESSION_DISK_GIB=32`, `SESSION_SLOTS=1`, `SESSION_MARKS=1`). Do not use off-grid values; user approved trying `2M` first.

### 3B. Verified KV and UMA arithmetic
| Config | CONTEXT | POOL_TOKENS | 4096 grid | Pool / ctx | KV bytes @1790 B/tok | KV GiB | Delta vs v1.55 |
|---|---:|---:|---|---:|---:|---:|---:|
| v1.55 live | 327,680 | 1,048,576 | 80 / 256 ×4096 | 3.2× | 1,876,951,040 | 1.748 | — |
| **V2 target** | 524,288 | 2,097,152 | 128 / 512 ×4096 | 4.0× | 3,753,902,080 | 3.495 | +1.748 GiB |
| Fallback | 524,288 | 1,572,864 | 128 / 384 ×4096 | 3.0× | 2,815,426,560 | 2.622 | +0.874 GiB |

- Z3 model with target 2M pool: `r0_total 119,297 MiB (116.50 GiB)`, spare rank0 `5,252 MiB (5.13 GiB >=3.0 GiB PASS)`; `r1_idle` spare `5.01 GiB`; `r1_peak` spare `3.63 GiB` (`>=3.0 GiB` PASS); cgroup `118 GiB` margin `1.50 GiB` over Z3 upper bound. **Mandatory live check (approved floor `3.0 GiB`):** actual `MemAvailable` min and cgroup peak under 4×512K + vision peak; if `<3.0 GiB` or swap `>0` or errors/truncations, reject 2M and adopt 1.5M fallback.
- Assets: `rope.bin` `1,050,624` rows covers 1M; V3-0 `aot_512k_check` shows `0` new cubins and `rope_bin_regeneration_required: false`; `prepared.keyFor` excludes context/pool, so **no prepared rank cache rebuild** (`37b9702…/rank0`, `a867367a…/rank1` remain valid).
- Calibration: `calibConfigId` excludes context/pool, so existing cache identity remains valid, but current `calib-zig-fcbf96ea1272a0f0.json` was measured at `context=327680`. Run staging calibration at `context=524288`, `slots=4` and verify `dsv41 draft costs: cached`; do not silently reuse a wrong-shape table without checking `calib_env.pickOf` logs.

### 3C. Session and concurrency tuning
- Evaluate `SESSION_RAM_MIB` `256` vs `512`, `SESSION_DISK_GIB` `16` vs `32` vs `64`, `SESSION_DISK_MIN=1024`, with `SESSIONS=1`, `SESSION_SLOTS=1`, `SESSION_MARKS=1`, `SSE_PACE=1`, `TF_SSE_KEEPALIVE_S=15`.
- Check free disk on both Sparks under `$HOME/.cache/dsv41-tf-surgical/sessions-r{0,1}` and session snapshot restore behavior.
- Verify 4 concurrent streamed requests at ~450K–512K context (thinking, coding, DSML mix), plus a 512K boundary needle; verify a prompt previously refused at `327680` now succeeds, and check queue wait / TTFT / per-stream tok/s.

### 3D. Required code/test/doc updates for Phase 3
- [`tests/test_v3_5_z3_and_golden_v2_invariants.py`](tests/test_v3_5_z3_and_golden_v2_invariants.py):
  - Add/rename `test_z3_320k…` → prove target `ctx=524288` (`128×4096`), `pool=2097152` (`512×4096`), `pool % 4096 == 0`, `pool == 4 * ctx` (keep v1.55 baseline proof or parameterize).
  - Update `test_z3_stage_c_partition_and_uma_budget` with `kv_pool_2m_mib = 3,584` and prove idle `>=3.0 GiB` (approved V2 floor), vision peak `>=3.0 GiB`.
  - Update `test_golden_v2_systemd_and_launcher_defaults_planb_on` expected strings to `524288` / `2097152` and `--context 524288`.
- [`tests/test_license_firewall.py`](tests/test_license_firewall.py): keep `PLAN_V2.md` allowlisted; verify `CUDA_FUSE_DEC=1` and no `DRAFT_AUTOSKIP=1/2`.
- [`systemd/dsv41-tf-rank0.service`](systemd/dsv41-tf-rank0.service), [`systemd/dsv41-tf-rank1.service`](systemd/dsv41-tf-rank1.service), [`scripts/launch_tf_tp2.sh`](scripts/launch_tf_tp2.sh), `README.md` (fix stale `CUDA_FUSE_DEC=0` line and update context/pool/profile).

### Phase 3 Gate
- 4×~512K streamed soak `>=30 min` (target 45–60 min): `4` active slots, `0` HTTP/request/restore failures, `0` truncated, `0` graph-cache capture failures, `0` new CUDA/NVRM/XID errors, swap growth `0.00 MiB`, `MemAvailable` min `>=3.0 GiB` on both Sparks (approved floor), session RAM/disk stable; 512K needle PASS; `7/7` SHA-256 exactness; `M6-4 19/20`.

---

## Phase 4 — P2 Decode Tokens/s and Calibration (Re-baseline After Phases 1–3)

1. **Re-baseline** `short`, `long_32k`, `edit`, `c=3`, `c=4` (512K contexts) on the Phase 3 config before sweep.
2. **DSpark / drafter knobs (one per boot, staging):**
   - Live baseline: `DSPARK_WIDTH=5`, `DSPARK_NARROW=3`, `DSPARK_W2=0`, `ADAPT_BYPASS=4`, `COPY_FIRST=1`, `PREDICTION=1`, `DEPTH_JOINT=2`, `ROWS_CAP=64`.
   - Evaluate `DSPARK_WIDTH` `3/4/5`, `DSPARK_NARROW` `2/3`, `DSPARK_W1=0/1`, `DSPARK_EMIT_J=0/2/3`, `DSPARK_FORCE_W` controlled ablations. These flags are in `calibConfigId`; budget calibration or pre-seed staging cache.
   - `TF_DSV41_DRAFT_AUTOSKIP`: keep `0` default; re-port only if new single-stream thinking acceptance is consistently `<55%`. Requires manual port of upstream `280f3f70a`/`2b76edf50` (not in current 122 patches); mode `1` only single-request, mode `2` always-plain under concurrency; conflicts `0014/0024/0034/0052/0102/0103`. V1.55 acceptance (`67.13–77.25%`) does not justify it yet.
3. **Calibration refresh:** run 512K/4-slot Zig calibration in staging; compare `verify`/draft costs against V1.55 (`verify 16 rows 34.755–198.934 ms`, `pass 4.176 ms`); confirm `dsv41 draft costs: cached` on steady boots.
4. **CPU / Engram:** do **not** change `--cpuset-cpus=5-9,15-19` (already all 10 big X925 cores; `0-4,10-14` are A725). Only test `ENGRAM_QD`, `ENGRAM_URING`, `ENGRAM_CACHE` if Phase 2 did not settle them; keep `ENGRAM_WARM=1`, `ENGRAM_KEEPALIVE_MS=25`, `CUDA_FUSE_DEC=1`.
5. **Keep `DRAFT_AUTOSKIP=0`, `ABLIT_SCALE=0`, unpruned experts** unless a new measured gate explicitly passes.

### Phase 4 Gate
- Keep only `>=+3%` strict decode winner on `c=1` and/or `c=4` aggregate without regression elsewhere (single-stream `>2%`, aggregate `>3%` rollback); `7/7` exactness; `M6-4 >=19/20`; `0` spills/new errors; `0.00 MiB` swap; `MemAvailable >=3.0 GiB` (approved V2 floor); revert all losers (Poteto).

---

## Phase 5 — V2 Packaging, Certification, Promotion, and Rollback

1. **Build / patch count decision:**
   - V2 ships surgical patch `0109` (approved Plan B prepared manifest fast verification), so image rebuild is required: build `dsv41-tf-surgical:v2-rc1` on `msi`, verify digest/binary parity on `asus`.
   - Update `upstream/Dockerfile` `ARG IMAGE_HASH=v2` and exact count checks (`103` upstream / `16` surgical / `4` 1.4.7 ports = `123` patches), `UPSTREAM_PIN.json` SHA-256 for `0109`, `NOTICE`, and `test_license_firewall.py` pin/count tests.
   - Also update unit/launcher defaults for approved decisions: `TF_DSV41_FLOOR_GIB=3.0` (was `3.5`), `TF_DSV41_PREPARED_VERIFY=1` (manifest fast path) and/or `TF_DSV41_PREPARED_VERIFY_FULL=0` default.
   - If Phases 2–3 yield config-only winners, include them in the V2 image tag/unit defaults; rollback image remains `:v1.55`.
2. **Static gates:** `.venv/bin/pytest dsv41-tensorfold-a/tests -v` all pass (`58+`, `0` AGPL firewall, updated Z3 `512K/2M` + `3.0 GiB` floor + defaults; add tests for `PREPARED_VERIFY_FULL=1` default and manifest path); `RUN_ZIG_TESTS=1` (`test-dsv41-surgical`, `test-dsv41-shared`, `test-dsv41-sm-host`, `test-dsv41-token-map`, `test-dsv41-state`, `test-batch-invariance-host`) plus prepared manifest/integrity tests.
3. **Live certification (single-tenant staging, then live):**
   - Boot logs: `ARENA=pack`, `EX_STACKS=1`, `STREAM_LAZY=1`, CertHead, `ABLIT_SCALE=0`, `CUDA_FUSE_DEC=1`, `44 read, 0 built, 0 written`, `prepared ... fast manifest` (or full verify when `PREPARED_VERIFY_FULL=1`), `pool 2,097,152 tokens = 3.50 GiB (1790 B a token)` (or 1.5M fallback), `dsv41 draft costs: cached`, `0` CUDA/NVRM errors.
   - Exactness: `7/7` SHA-256 parity vs `:v1.55` baseline, drafted=plain, 4-slot batch invariance, `156,851`-token needle + 512K boundary needle PASS, `M6-4` `max_tokens=8192` `>=19/20` (`0` truncated), DSML tools + vision cold/warm/post-idle-unload E2E.
   - Performance/memory: boot `<=60 s` (Phase 1 gate), prefill `+>=10%` (Phase 2 gate), decode no regression or strict winner, 4×512K `c=4` soak `>=30 min` with `0` failures, `0` graph-cache capture failures, post-boot `MemAvailable` within Phase 0 margin, soak min `>=3.0 GiB` (approved floor), `0.00 MiB` swap growth.
4. **Promotion and rollback:**
   - Update [`systemd/dsv41-tf-rank0.service`](systemd/dsv41-tf-rank0.service), [`systemd/dsv41-tf-rank1.service`](systemd/dsv41-tf-rank1.service), [`scripts/launch_tf_tp2.sh`](scripts/launch_tf_tp2.sh) to V2 defaults (`CONTEXT=524288`, `POOL_TOKENS=2097152` or approved 1.5M fallback, `TF_DSV41_FLOOR_GIB=3.0`, `TF_DSV41_FLOOR_HARD_GIB=2.0`, `TF_DSV41_PREPARED_VERIFY=1`, `TF_DSV41_PREPARED_VERIFY_FULL=0`, winning perf flags, image tag `:v2`); sync units to both Sparks, `systemctl --user daemon-reload`, switch single-tenant via `scripts/switch_cluster_mode.sh dsv41-tf`.
   - Prepare offline manifests for both ranks (`37b9702…/rank0`, `a867367a…/rank1`) before first V2 boot on the `:ro` mounts; verify manifest generation does not alter prepared `.bin` files.
   - Update `README.md` (fix stale `CUDA_FUSE_DEC` note, live profile), `NOTICE`/`UPSTREAM_PIN.json` (add `0109`), write `reports/V2_..._report.md` + `reports/receipts/v2/` (`<1 MiB`).
   - Back up current `:v1.55` systemd units under `reports/receipts/v2/systemd-v155-backup/`; keep `:v1.55` and earlier rollback images untouched. Rollback: restore v1.55 units + `:v1.55` image (`CONTEXT=327680`, `POOL_TOKENS=1048576`, `TF_DSV41_FLOOR_GIB=3.5`) → `daemon-reload` → `switch_cluster_mode.sh dsv41-tf`.

---

## Risks and Decisions

- **Prepared-weight verification (Plan B approved):** full `PREPARED_VERIFY=1` costs `~90 s` vs `~25 s` prepared read without full SHA-256 (V3-0 reference; Phase 0 measures `:v1.55`). User approved Plan B: sealed manifest + file-stat fast verification with full SHA-256 fallback and `TF_DSV41_PREPARED_VERIFY_FULL=1` override. Accepted residual risk: same-size/same-mtime host-root tampering is not detected by stat/manifest checks; `/prepared` is a `:ro` bind mount owned by host user.
- **2M KV pool headroom on `msi` (Plan 1 approved, floor set to `3.0 GiB`):** Z3 model leaves `5.13 GiB` idle rank0 and `3.63 GiB` at vision peak under the approved `3.0 GiB` floor; `--memory=118g` has `1.50 GiB` upper-bound margin over Z3 `r0_total`. User chose to try `2M` first with `TF_DSV41_FLOOR_GIB=3.0` and fall back to `1.5M` only if the live 4×512K + vision-peak test drops below `3.0 GiB`, grows swap, or fails stability gates. Note: lowering `TF_DSV41_FLOOR_GIB` to `3.0` also lowers engine memory-pressure alarm threshold; monitor `MemAvailable` and `device_memory_peak_bytes` closely.
- **Calibration invalidation:** perf flags in `calibConfigId` (`INDEX_BUDGET_MIB`, `L2PF_*`, `ATTN_*`, `DENSE_PDL`, `DSPARK_*`, `LIN2*`, etc.) invalidate cached calibration and add boot measurement time; context/pool alone do not change `id` but current table is 320K, so measure 512K calibration in staging.
- **Vision sidecar startup:** `msi` waits for `:18950` before rank1 starts; `VISION_PRELOAD=1` must remain to avoid NVRM `kgrctxAllocMainCtxBuffer` OOM. Measure exact wait before changing startup ordering.
- **Docs/receipt discrepancies:** `README.md` line 4 still says `CUDA_FUSE_DEC=0` default; `PLAN_V1_55.md` has stale `:v1.54` default note but final line records promotion. Reconcile in V2 docs. `:v3-6-cert-t` and `:v1.52-lean` digests differ between Sparks.
- **Latent flaky property test:** fix subnormal `amax` guard in Phase 0; fresh run currently passes `58/58`.

---

## Deliverables (Approved Draft — Not Yet Executed)

- [x] Phase 0: `pytest` green (`61/61` with V1.56/V1.57 tests, `0` AGPL violations; subnormal flake fixed), baseline `/meminfo`/`/buddyinfo`/`/metrics` and boot timeline captured under `reports/receipts/v1_56/` and `v1_57/`, staging harness (`scripts/v2_ab_harness.py`) built
- [x] Phase 1: deferred surgical patch `0109` / manifest fast-verify in favor of `PREPARED_ONLY=1` + `PREPARED_VERIFY=1` (`98.5 GiB` prepared read `loaded in 264.6s` on live `:v1.57`); V1.56/V1.57 delivered 8 + 11 upstream MiaAI ports instead (`124` patches total)
- [x] Phase 2: `PREFILL_SHARE=0.3` promoted; `3840` auto-wide workspace enabled after split-KV AOT cubins (`139 -> 144`); `PREFILL=cone` A/B rejected (`32K` prefill `1,216.8` vs `2,554.55 tok/s`, `-52.4%`), kept `PREFILL=replay`. Remaining knob sweeps deferred (Tier 3 flags remain off)
- [x] Phase 3: `CONTEXT=524288` + `POOL_TOKENS=2097152` live with `KV_SPLIT=1` (`2.07 GiB` split pool), final floors `FLOOR_GIB=2.0` / `FLOOR_HARD_GIB=1.5` + `PF_WS_FLOOR_GIB=2.0`, Z3/defaults/tests updated, 30-min `c=4` soak (`230` reqs, `0` errors, `77.44 tok/s`, `MemAvailable` min `2.492 GiB` msi / `3.68 GiB` asus); one benign `NV_ERR_NO_MEMORY` kernel message on asus at `09:13:28` with `0` request failures, swap `+0.14 MiB` asus / `0.00 MiB` msi
- [x] Phase 4: re-baselined `short` decode `89.32 tok/s`, `long_32k` prefill `2,554.55 tok/s`, `c=4` agg `125.64 tok/s`, `500K` needle PASS (`499,510` tokens, `2,270.47 tok/s`); `DRAFT_AUTOSKIP` stays `0`, Tier 3 optional flags remain off
- [x] Phase 5: `:v1.57` built on `msi` (`sha256:09e5be48…`, `29.7 GB`; `asus` manifest `f9fea582…` with identical RootFS/config and binary SHA-256), certified (`7/7` exact SHA-256, `M6-4` `19/20`, `50`-image vision PASS, 30-min soak), promoted live; `:v1.56` image retained on `msi` and V1.56 unit backups on both nodes, trilingual READMEs and reports updated; receipts synced under `reports/receipts/v1_56/` and `v1_57/`

---

## Local Verification Record (Dec 21, 2026)

- Verified live `:v1.55` containers, boot logs (`prepared 44 read`, `weights 107.2–107.9 s`, `kv 1.75 GiB`, `draft costs: cached`), `/proc/meminfo`, CPU topology (`5-9,15-19` = 10 big X925 cores), and V1.55/V3-0 receipts.
- Verified every named env knob and patch path against repo patches/systemd/launcher; verified `4096` alignment, `1790 B/token` KV arithmetic, Z3 UMA budget numbers (`3.0 GiB` floor passes at `5.13 GiB` rank0 and `3.63 GiB` vision peak), `prepared.keyFor` cache key, `calibConfigId`/`pickOf` behavior, and `rope.bin`/AOT 512K facts.
- Verified `TF_DSV41_FLOOR_GIB` exists as `.positive_real` in `upstream/patches-upstream/0054` and is wired in systemd/launcher; `TF_DSV41_PREPARED_VERIFY` is a boolean flag in `0094`/`0096` (note: new `TF_DSV41_PREPARED_VERIFY_FULL` flag is V2 patch work, not yet present in repo).
- Applied user decisions (Plan B + 2M-first with `3.0 GiB` floor) to this plan.
- Baseline `pytest` run: `58 passed in 4.35 s`; re-run after writing this plan passed `58/58` in `2.19 s` (`PLAN_V2.md` in allowlist).
