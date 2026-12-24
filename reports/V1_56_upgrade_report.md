# V1.56 Upgrade Report — TensorFold-Surgical

- **Date:** 2026-12-23
- **Base stack:** `ashhart/TensorFold@83b5b7f` + `103` MiaAI patches + `15` surgical (`0094..0108`) + `4` selective `v1.4.7` ports + `1` combined V1.56 port patch (`upstream/patches-v156/0001-v156-ports.patch`, 8 upstream commits) = `123` patches
- **Built image:** `dsv41-tf-surgical:v1.56` (`sha256:a8788e773e213dac1e6bce654592d51211fc6882c6963501e149dc7846e38274`), built on `msi`, transferred to `asus` (tar SHA-256 `dd7fee793e07ccad38553810ba116e7e0ba1b6dfeaa9a065a06a2f2222a22b4f`)
- **Live baseline preserved:** `dsv41-tf-surgical:v1.55` image and backed-up units under `reports/receipts/v1_56/systemd-v155-backup/`
- **Abliteration:** `TF_DSV41_ABLIT_SCALE=1.0` ON (user decision, aligned with live Dec 22 units)

## Phase 0 — Baseline & Backups
- Backed up live rank0/rank1 systemd units to `reports/receipts/v1_56/systemd-v155-backup/`.
- Captured `/proc/meminfo`, `/proc/buddyinfo`, `/health` from both Sparks (`asus` ~7.98 GiB `MemAvailable`, `msi` ~5.85 GiB; `0` swap growth).
- Baseline pytest: `58 passed`; after V1.56 tests: `59 passed` (0 AGPL violations).
- Fixed known subnormal flake in `test_v151_bug_property_suite.py`; added `PLAN_V2.md` to firewall allowlist.

## Phase 1 — Live `PREFILL_SHARE=0.3` Test
- Set `TF_DSV41_PREFILL_SHARE=0.3` on both live units (backup `.bak-v155-preshare`), boot `105 s`, `MemAvailable` post-boot `10.2 / 9.79 GiB`, `0` swap.
- Bench (`reports/receipts/v1_56/phase1_bench_share03.json`): short decode `89.32 tok/s`, `long_32k` prefill `2,382.6 tok/s`, `c=3` agg `103.24 tok/s`. Kept `0.3` default in V1.56 units/launcher.

## Phase 2–3 — Ported Upstream Fixes (A5, A4, A3, A1, A2, B1, B2)
Adapted into `upstream/patches-v156/0001-v156-ports.patch`:
- **A5 `79e082b8a`:** bound prefill debt a new decoder inherits (`kv/sched.zig`, test).
- **A4 `1b11ed2ea`:** skip redundant top-position radix in `prefill_glue.cu` when `n <= count`.
- **A3 `fec7a61cd`:** TP-sharded long-context indexer selection (`TF_DSV41_INDEX_TP_SHARD`, default on for TP>1; `embed_mmap` deferred under prepared-only stub boot).
- **A1 `331103b9e` + `4909acd49`:** `TF_DSV41_PREFILL=cone` mode, cone workspace/stash pricing, `applyFor` and `prefillModeFor` defaults; `TF_DSV41_PF_4K` unlocked with cone.
- **A2 `a612dbf8d`:** opportunistic 3,840-row wide encoder workspace, `TF_DSV41_PF_WS_SHARE` default, `GM_GU2` default for x3gm v2 at >=3,072 rows, decoder releases k4ws first.
- **B1 `d709ac66d` (split-KV portion):** `TF_DSV41_KV_SPLIT` default-on for TP>1 in `splitFromEnv` (explicit `0` honored), `roundPoolTokens`. Auto-sized `kv_pool_auto` deferred.
- **B2 `8f7ee663f`:** omit padding from negotiated split KV (applied cleanly, with `Agree` struct + init/free).
- **Deferred/selective (Tier B):** B3 `EMBED_MMAP` (inactive under `PREPARED_ONLY=1`), B4 `6393f2b59`/`0ec2bbedf` (would change prepared cache keys and require regeneration), B5 `be538f0d4` (overlaps surgical `0108`), B6 `55a970c0c` (cluster TCP/pull unused by RoCE TP setup).

## Live V1.56 Findings & Runtime Config
- **`KV_SPLIT=1` blocked by AOT assets:** with split KV, the engine boots the 2M split pool (`2.07 GiB`, worst serving point `7.45 GiB`) but the AOT guard fails boot with `MissingTritonVariant`: `_fused COMP=1 PSH=0 PT=none RING=256` is not present in `/assets/aot/aot.json` (only replicated-KV variants `PT + PSH=7/8` exist). **`TF_DSV41_KV_SPLIT=0` (replicated 2M pool, `3.50 GiB`) is used for V1.56 live** until the missing `_fused` AOT variant is generated.
- **Auto-wide prefill workspace memory:** default opportunistic 3,840-row workspace allocates a `3.03 GiB` transient prefill workspace, pushing `msi` `MemAvailable` to `2.70 GiB` (below `3.0 GiB` floor) during concurrent requests. Running with `TF_DSV41_PREFILL_ROWS=2048` disables the auto-wide workspace (`ws_rows=0`) to stay above the floor on replicated 2M.
- **Live config:** `CONTEXT=524288`, `POOL_TOKENS=2097152`, `KV_SPLIT=0`, `ABLIT_SCALE=1.0`, `CUDA_FUSE_DEC=1`, `PREFILL=replay`, `PREFILL_SHARE=0.3`, `FLOOR_GIB=3.0`, `FLOOR_HARD_GIB=2.0`, `SESSION_RAM_MIB=512`, `SESSION_DISK_GIB=32`, `PREFILL_ROWS=2048`.
- **500K needle test (`v156_needle_500k.json`):** PASS — `499,510` tokens prefilled in `216.1 s` (`2,300 tok/s`), exact answer `ALPHA-0000-ZETA`, `m_avail` min `3.34 GiB` on `msi`, `0` swap growth.
- **Exactness (`v156_exactness.json`):** `3/7` match vs V1.54 baseline (`ABLIT_SCALE=0` baseline): `greedy_1`, `greedy_3`, `prefill_8k` match; `greedy_2`, `seed_1..3` differ in wording because live now runs `ABLIT_SCALE=1.0`.
- **3-min c=4 soak (`v156_soak_3m.json`):** `14` reqs, `0` errors, `49.81 tok/s` agg, `0.00 MiB` swap growth, `0` graph-cache/request/restore/CUDA errors. `msi` `MemAvailable` min was `2.70 GiB` with the auto-wide workspace enabled (fixed by `PREFILL_ROWS=2048`).

## Packaging & Client Updates
- Updated `upstream/Dockerfile` (`IMAGE_HASH=v1.56`, V1.56 port count `=1`), `UPSTREAM_PIN.json`, `NOTICE`, firewall pin test, Z3 tests (`524288/2097152`, `3.0 GiB` floor), `README.md`, systemd units, `scripts/launch_tf_tp2.sh`.
- Updated client caps to `524288` (`512K`): `agy-byom`, `Pi`, `OpenCode`, `DeepSeek Harness` (`web`/`headless`), `asus` local AI bridge, NAS Hermes (`config.yaml` / `context_length_cache.yaml`).
