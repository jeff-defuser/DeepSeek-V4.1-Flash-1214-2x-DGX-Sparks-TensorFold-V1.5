# V1.57 Upgrade Report — TensorFold-Surgical

- **Date:** 2026-12-24
- **Base stack:** `ashhart/TensorFold@83b5b7f` + `103` MiaAI upstream patches + `15` surgical (`0094..0108`) + `4` selective `v1.4.7` ports + `1` V1.56 port patch (`8` commits) + `1` V1.57 port patch (`11` MiaAI v1.6.1 commits `0119..0135`) = `124` patches
- **Built image:** `dsv41-tf-surgical:v1.57` (`sha256:09e5be485051ab98e2a4d223cb36619ebec69fe6c9020a3ec6246fcd57ce4c5c` on `msi`, `29.7 GB`), built on `msi`, streamed to `asus` (`zstd` tar SHA-256 `0e78f61e3c8cadd6d143862af560d13f3378739bfbe8d7b520e764ca17e83963`). **Live verification (2026-12-24):** `asus` reports manifest ID `sha256:f9fea582a0ad7d9a0f9218a5ae8e3b7b1dde876f52ae55312ad18f67390ba0c6` (`60.3 GB` in Docker/containerd snapshotter) with an identical 60-layer `RootFS` digest (`7e3777e5e84f...`), identical `Config` digest (`60f9d85f3ad8...`), and identical SHA-256 for all 7 binaries/libraries on both nodes; the manifest ID differs because the two nodes use different Docker storage drivers (`containerd` snapshotter vs `overlay2`).
- **Rollback state (live verification 2026-12-24):** `dsv41-tf-surgical:v1.56` (`a8788e773e21`) remains present on `msi`; `asus` currently lists only `:v1.57` (`f9fea582a0ad`), so a full `asus` rollback requires loading the preserved `:v1.56` tar (`dd7fee79...`) or transferring from `msi`. `:v1.55` (`791e478b60fe`) is not present in `docker images` on either node currently; V1.55 systemd unit backups remain under `reports/receipts/v1_56/systemd-v155-backup/` and node `*.bak-v155-*` files. V1.56 systemd unit backups are present on both nodes (`~/.config/systemd/user/*.bak-v156-activation`, `*.v157-cutover`) and in `reports/receipts/v1_57/systemd-v156-backup/`.
- **Final live config (`asus` rank 0 + `msi` rank 1):** `CONTEXT=524288`, `POOL_TOKENS=2097152`, `KV_SPLIT=1` (`2.07 GiB/rank` split pool), `FLOOR_GIB=2.0`, `FLOOR_HARD_GIB=1.5`, `PF_WS_FLOOR_GIB=2.0`, `PREFILL=replay`, `PREFILL_SHARE=0.3`, `PREFILL_PIECES=1`, `PREFILL_DECODE_ROWS=512` (no `PREFILL_ROWS`), `ABLIT_SCALE=1.0`, `CUDA_FUSE_DEC=1`, `SESSION_RAM_MIB=512`, `SESSION_DISK_GIB=32`, `VISION_ADAPTIVE_TOKENS=1` / `--adaptive-tokens`, `TENSORFOLD_TOOL_GRAMMAR=0`

## Phase 0–1 — Baseline, Split-KV AOT, Patch Stack

- **Phase 0 backups:** live V1.56 units and AOT backups captured under `reports/receipts/v1_57/` (`aot_split_merge.json`, `baseline_asus.txt`, `baseline_msi.txt`, `baseline_sample_ablit1.json`, `systemd-v156-backup/`, `aot-backup/`).
- **Split-KV AOT:** `aot-needs` enumerated for r0/r1 × `replay`/`cone`; exactly `5` `_fused` variants (`COMP=1 PSH=0 PT=None RING=256/4096`) compiled via `triton_fill.py`, SASS-verified `139/139` overlapping identical, merged `139 -> 144` kernels, synced to both nodes (`aot.json` SHA-256 `e198b53d...`; backup `c021c551...`).
- **V1.57 patch (`upstream/patches-v157/0001-v157-ports.patch`, SHA-256 `8107083a...`):** `0119` session `forgetDamaged` + slot growth, `0120` `Rounds.sync` piece GPU time, `0121` whole replay cancel (preserving `mode != .replay` `handTaps` for cone), `0122` 600s slow upload deadline, `0123` `schema_normalize.zig` forced tool grammar, `0124` `tool_choice:none` DSML strip, `0128` vision single-copy rows, `0131` server DSML orphan parameter recovery, `0133` Anthropic `<system-reminder>` attach, `0134` CUDA graph capture retry/backoff (`give_up=8`, `64 << (failures-1)`) merged with `0108` per-key `failed_keys`, `0135` `longpf.window` `errdefer dropForks + join`. Tier 3 (`0129/0130/0132/0131 GPU`) and Tier 4 (`0125/0126/0127`, `VISION_ON_WORKER=auto`, `SESSION_DISK=0`) remain off/deferred.
- **Tests:** worktree pytest `61 passed`, `0` AGPL firewall violations; `test-dsv41-cuda-host` `552 pass`; `test-tool-parse-host` pass; existing `test-dsv41-surgical` `126 pass`.

## Phase 2 — V1.56 Activation (Split KV + 2.0/1.5 Floors + Auto-Wide 3840)

- **Boot gates:** `pool 2,097,152 tokens = 2.07 GiB (1060 B a token, split KV)`, `split KV dedup: 8 MiB`, `split KV agree: 256 KiB`, `prefill rows 3840 (auto wide encoder workspace; 2K fallback)`, `runtime ablit scale=1.000`; `0` `MissingTritonVariant` / AOT / CUDA errors; `/health` `{"status": "ok", "vision": "ok"}`.
- **500K needle:** PASS `499510` tokens, `2258.42` tok/s, exact `ALPHA-0000-ZETA`.
- **Replay bench (`phase2_replay_bench.json`):** short decode `89.32` tok/s, `long_32k` prefill `2554.55` tok/s, `edit` decode `85.02` tok/s, `c=4` agg `125.64` tok/s.
- **3-minute clean `c=4` soak (`phase2_replay_soak_3m_clean.json`):** `202.73s`, `26` reqs, `0` errors, `83.88` agg tok/s, `MemAvailable` min `7.125` GiB asus / `6.578` GiB msi, `0.00 MiB` swap growth, `0` graph-cache/request/restore errors.
- **Note:** an earlier 3-min soak run (`phase2_replay_soak_3m.json`) was polluted by an overlapping `msi` Zig test compile that dipped `msi` `MemAvailable` to `1.892 GiB`; all stray Zig processes were terminated and the clean run passed every functional gate.

## Phase 3 — `PREFILL=cone` A/B (Rejected)

- **Cone boot:** PASS (`prefill cone`, `pool 2,097,152 = 2.07 GiB split KV`, `prefill rows 3840`, `scale=1.000`).
- **Cone bench (`phase3_cone_bench.json`) vs replay:**
  - `short` decode `84.19` vs `89.32` tok/s
  - `long_32k` prefill `1216.8` vs `2554.55` tok/s (`-52.4%`)
  - `edit` prefill `971.0` vs `1470.49` tok/s (`-34.0%`)
  - `c=4` agg `126.19` vs `125.64` tok/s
- **Decision:** cone failed the `>= +3%` prefill gate and was reverted to `PREFILL=replay` in both live units, repo units, launcher, README, and firewall test.

## Phase 4 — V1.57 Build, Cutover & Certification Gates

- **Build:** `docker build` on `msi` (`dsv41-tf-surgical:v1.57`, `09e5be485051`); `0001-v157-ports.patch` applied cleanly; all binaries/libraries verified (`tensorfold-dsv41`, `tf-dsv41`, `tf-dsv41-token-map`, `tf-dsv41-assets`, `tf-dsv41-engram-pack`, `libtfgrammar.so`, `tp_mailbox.fatbin`).
- **Vision mount fix:** `msi:~/.cache/dsv41-tf-surgical/vision/vision_encoder.py` was still V1.56 (`0bb4e678`) which caused rank1's `--adaptive-tokens` ExecStartPre wait to fail; synced V1.57 `vision_encoder.py` (`f650e67c`) and verified vision sidecar up with `--adaptive-tokens`.
- **Boot gates (live `:v1.57`):** `pool 2,097,152 = 2.07 GiB split KV`, `split KV dedup: 8 MiB`, `split KV agree: 256 KiB`, `prefill rows 3840`, `prefill replay`, `runtime ablit scale=1.000`, `ARENA=pack`, `CUDA_FUSE_DEC` native epilogue, `PREPARED_VERIFY` `98.5 GiB` read (`loaded in 264.6s`); `0` AOT/CUDA errors; `/health` `{"status": "ok", "vision": "ok"}`; idle `MemAvailable` `~9.7 GiB` asus / `~9.4 GiB` msi.
- **Exactness (`v157_exactness.json`):** `7/7` SHA-256 match against V1.56 `ABLIT_SCALE=1.0` baseline (`greedy_1..3`, `seed_1..3`, `prefill_8k`).
- **500K needle (`v157_needle_500k.json`):** PASS `499510` tokens, `2270.47` tok/s, exact `ALPHA-0000-ZETA`.
- **M6-4 (`v157_m6_4.json`, `max_tokens=8192`):** `19/20` (`95.0%`), `0` truncated.
- **50-image vision batch (`v157_vision_50img.json`):** PASS (`ok=true`, answer `50`, `10067` prompt tokens, `17.89s`) with `--adaptive-tokens`.
- **30-minute `c=4` soak (`v157_soak_30m.json`):** `1889.64s`, `230` reqs, `0` HTTP errors, `77.44` agg tok/s; `MemAvailable` min `3.68` GiB asus / `2.492` GiB msi (both `>= 2.0 GiB`); `0` graph-cache/request/restore failures; `0.00 MiB` swap growth on msi, `+0.14 MiB` on asus (16 GiB zram); one single `NVRM NV_ERR_NO_MEMORY` kernel message at `09:13:28` on asus during the first wide 3840-row workspace allocation with no request failure (all 230 requests HTTP 200).

## Rollback

1. Restore V1.56 units from `reports/receipts/v1_57/systemd-v156-backup/` (or backups on nodes `*.bak-v156-activation` / `*.v157-cutover`) to `~/.config/systemd/user/dsv41-tf-rank{0,1}.service`, run `systemctl --user daemon-reload`, restart both nodes back to `dsv41-tf-surgical:v1.56` (`a8788e773e21`). `:v1.56` is present on `msi`; load/copy it to `asus` before restarting `asus`.
2. If full AOT rollback is needed, restore `aot.json.bak-v156` (`c021c551...`) on both nodes.
3. Secondary rollback: `reports/receipts/v1_56/systemd-v155-backup/` and node `*.bak-v155-*` unit backups remain; reload `:v1.55` (`791e478b60fe`) from archive if needed (not currently listed on either node).
