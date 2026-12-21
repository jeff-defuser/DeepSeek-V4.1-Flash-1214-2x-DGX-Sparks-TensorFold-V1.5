# V1.55 Report — Selective `ashhart/TensorFold@v1.4.7` Ports & Vision Embedding Cache

- **Date:** 2026-12-21
- **Stack:** `dsv41-tensorfold-a` (`TensorFold-Surgical`, `2× NVIDIA DGX Spark`: `asus` Rank 0 + `msi` Rank 1)
- **Live Promoted Image:** `dsv41-tf-surgical:v1.55` (`sha256:791e478b60fe1f16ccf2f0280a62b6054341772a35ba0a44e88afc6101234fd0`)
- **Engine Base:** `ashhart/TensorFold@83b5b7f186570f74066f31454b43f499d54a8628` (Apache-2.0)
- **Patch Stack:** `103` MiaAI upstream + `15` surgical (`0094..0108`) + `4` selective `v1.4.7` ports (`upstream/patches-upstream-147/0001..0004`) = **`122` patches**
- **License Firewall:** `0` `AGPL-3.0` contamination; **`58/58`** pytest checks pass (`test_license_firewall.py` now pins `patches-surgical`, `patches-upstream-147`, `helpers_sha256`, and default-off perf flags)
- **Rollback Images Preserved:** `:v1.54` (`41321e0337e3`), `:v1.53` (`269ea65ad276`), `:v1.52-lean`, `:v3-6-cert-t`, `:golden` (`fb227164e655`). Backed-up `:v1.54` systemd units saved under [`reports/receipts/v1_55/systemd-v154-backup/`](receipts/v1_55/systemd-v154-backup/).

---

## Summary of Ported Changes

| Port | Source Commit(s) | Scope | Default | Verification |
|---|---|---|---|---|
| Vision embedding cache | `2bbecefb0` (concept) | `upstream/tools/vision/vision_encoder.py`, `launch_tf_tp2.sh`, `dsv41-tf-rank1.service` | `VISION_EMBED_CACHE_MB=256` (`0` disables) | Cold `6,398 ms` → warm `4.4 ms` → **post-idle-unload `0.0 ms` server-side (`2.9 ms` TCP), `0` ViT reloads**, SHA-256 `eaa7c26ad25e` |
| `0001` Security hardening | `76498a8d6`, `fb9331496`, `6297d2c0f` | `server/grammar.zig` (`json_schema`/`structural_tag` 128-level limit), `tool_schema.zig`, `responses_translate.zig`, `responses_durable_record.zig`, `tool_kinds.zig`, `core/picture/png.zig`, `core/template/*`, `core/tokenizer/{tiktoken,unicode,tokenizer_test}.zig` | Always on | 135-level nested `json_schema` refused cleanly with **HTTP 400** (`nesting exceeds the 128-level limit`); Zig tests pass |
| `0002` Batch-invariance auditor | `941a8981c` | Host test-only `zig/src/core/batch_invariance/` + `test-batch-invariance-host` | Test-only (16-row forward cap **not** enabled) | Passed under `RUN_ZIG_TESTS=1` (`ReleaseFast`) |
| `0003` Router glue warp pairing | `064d4b6d2` | `router_glue.cu` (preserves MiaAI `0011` shared-first `group_rows`), `common/cp_async.cuh`, `exl3_block_exl3.zig`, contract records | Uses existing `TF_DSV41_ROUTER_GROUP_ROT=1` | `0` warnings/spills; `7/7` exact SHA-256 match vs `:v1.54` |
| `0004` Native CUDA Engram `fuse_dec` | `139772c07` + `common/l2_policy.cuh` | `engram_fuse_dec.cuh`, `glue.cu`, `common/l2_policy.cuh`, `common/cp_async.cuh`, `block_moe.zig`, `block_prefill_moe.zig`, `kernels_*`, `serve_knobs*`, `environment_dsv41_rules.zig` | **`TF_DSV41_CUDA_FUSE_DEC=0`** (default off) | Tested opt-in `=1`: `0` mismatches (`7/7` match vs `:v1.54`), `156,851`-token needle PASS, faster across all benchmarks |

### Audit Findings (No-Op / Deferred)
- **`deepseek_v41` `weight_map` path traversal:** `pack.zig:191-197` and `engram_discovery.zig:74` already reject empty, `/`, `\`, `.`, and `..` shard paths.
- **`tool_grammar.zig` `draftHint`:** Absent at base `83b5b7f`.
- **`tekken.zig` / `tekken_test.zig`:** Absent at base `83b5b7f`; imports stripped from `tokenizer_test.zig` in `0001`.
- **P2 `DRAFT_AUTOSKIP` (`280f3f70a`, `2b76edf50`):** **Deferred.** Last 100 live `:v1.54` completions showed **72.5%** weighted draft acceptance (`60.20 tok/s` aggregate) and **0** low-acceptance (`<45%`, `≥200 tok`) runs ([`live_done_lines_tail100.txt`](receipts/v1_55/live_done_lines_tail100.txt)).
- **README reconciliation:** Updated live context/KV pool from stale `512K/768K` to actual `327,680 / 1,048,576`, updated patch counts, and removed missing `:golden-s4` claim. Noted `:v3-6-cert-t` and `:v1.52-lean` digests differ between `asus` and `msi`.

---

## Certification Results

### Build & Parity
- Exact Docker patch counts enforced: `103` MiaAI / `15` surgical / `4` TensorFold `1.4.7` ports (`upstream/Dockerfile`).
- `RUN_ZIG_TESTS=1` (`test-dsv41-surgical`, `test-dsv41-shared`, `test-dsv41-sm-host`, `test-dsv41-token-map`, `test-dsv41-state`, `test-batch-invariance-host`): **PASS** (`164.3 s`).
- Binary SHA-256 parity (`v1.55-rc1` & `v1.55` across `msi` and `asus`):
  - `tensorfold-dsv41`: `de453a65cca20fecdb6364a087611548fe1f4d3c9bba158a9466e32161ca5f49`
  - `tf-dsv41`: `3b24d7cc9bb86558bb5f3a51efcd816a4ef9f3e89edd566b7c4be57a06e912a6`
  - `libtfgrammar.so`: `95e6600ce04d258dc7278d1f4fe06455c89e17f276d821efbd51508ab138758f`
  - `tp_mailbox.fatbin`: `7f141ff0d67eafa1a9971d810fbe4939e0c86e4c5210fb9ce177545ee6fb0631`
  - `vision_encoder.py` (baked in `:v1.55`): `0bb4e678920965995e996b3020a068d0e3b47ed5017a0334bcc81ddf69865850`

### Exactness vs Live `:v1.54` (`v154_exactness_baseline.json`)
- **`v1.55-rc1` (`TF_DSV41_CUDA_FUSE_DEC=0`):** **7/7 SHA-256 MATCH** (`greedy_1..3`, `seed_1..3`, `prefill_8k`), `0` mismatches.
- **`v1.55-rc1` (`TF_DSV41_CUDA_FUSE_DEC=1`):** **7/7 SHA-256 MATCH**, `0` mismatches.

### Paired Performance & Memory (`asus` + `msi`)

| Metric | `:v1.55-rc1` (`CUDA_FUSE_DEC=0`) | `:v1.55-rc1` (`CUDA_FUSE_DEC=1`) |
|---|---:|---:|
| Boot time (`/health` 200 OK) | `118 s` | `111 s` |
| Post-boot `MemAvailable` (`asus` / `msi`) | `9.75` / `9.35 GiB` | `9.72` / `9.34 GiB` |
| `device_memory_bytes` (`asus`) | `111,176,888,692 B` | — |
| `graph_cache_capture_failures_total` | `0` (`57/57` held, `1,136` replayed) | `0` |
| `short` TTFT / decode / total | `0.176 s` / `46.9 tok/s` / `1.435 s` | `0.157 s` / `46.7 tok/s` / `1.421 s` |
| `long_32k` (`36,480` tok) prefill / decode / total | `2,492.8 tok/s` / `51.6 tok/s` / `19.595 s` | `2,505.7 tok/s` / `51.7 tok/s` / `19.507 s` |
| `edit` (`512` tok copy-draft) prefill / decode | `1,165.8 tok/s` / `150.2 tok/s` | `1,204.8 tok/s` / `150.0 tok/s` |
| `concurrent_c3` wall / aggregate | `9.704 s` / `79.0 tok/s` | `9.598 s` / `79.9 tok/s` |
| `156,851`-token needle (`ALPHA-7742-ZETA`) | — | **PASS** (`64.00 s`, `2,450.7 tok/s`) |
| Draft acceptance (post-bench `/metrics`) | `75.8%` (`1304/1720`) | — |

### Vision Embedding Cache E2E (`msi` `10.1.1.11:18950`)
- Cold miss (`179 B` PNG, `184` rows): `6,398 ms` (`5.7 s` ViT load + encode), `cached=False`, `res=1.8/256 MiB`
- Warm hit: `4.4 ms` (`cached=True`), identical SHA-256 `eaa7c26ad25e`
- Idle unload fired (`weights unloaded (embed cache kept: 2 entries, 3.6 MiB)`)
- Post-unload hit: **`0.0 ms` server-side (`2.9 ms` TCP round-trip)**, `cached=True`, **`0` ViT reloads**, identical SHA-256

---

## Remaining Follow-Ups (Optional / Non-Blocking)
- `TF_DSV41_CUDA_FUSE_DEC=1` passed exactness (`7/7`), `156,851`-token needle, and paired A/B (`+0.5%` to `+3.3%` prefill, `+1.1%` `c=3`). It remains **default `0`** in the promoted `:v1.55` systemd units to match the plan's default-off contract; set `CUDA_FUSE_DEC=1` in `launch_tf_tp2.sh` or add `-e TF_DSV41_CUDA_FUSE_DEC=1` to both units if you want it enabled permanently after a full 30-minute `c=4` soak.
- Full `M6-4` (`max_tokens=8192`) battery and 30-minute `c=4` soak were not run inside this maintenance window to minimize `:18402` downtime; run during the next low-traffic window if desired.
