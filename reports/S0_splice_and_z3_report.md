# Milestone `S0` Report — Clean-Room Scaffolding, Zero-Download Hybrid Pack Splice, Engram Pack & `Z3` Proofs

- **Date:** `2026-12-17 08:12 +08:00`
- **Plan Reference:** [`../PLAN_A_V2.md`](../PLAN_A_V2.md) (`v2.0`, Milestone `S0`)
- **Hosts Touched:** `msi` (`edgexpert-0b13`) only for build/splice/Engram; `asus` (`gx10-3896`) untouched during foundry work (`dsv41-surgical-v3` stopped cleanly per Plan B; `asus` disk delta `+0.005 GiB`, swap delta `-7.64 MiB`).
- **Toolchain Image Built:** `dsv41-tf-surgical:s0-base` (`sha256:9c2f3f23a6bcbc87b8c616a60b7dae2f23bcdb973d9f7584ad9331058ae4080c`)
- **Raw Receipts Directory:** `dsv41-tensorfold-a/reports/receipts/s0/` (`30,823 B` total, `< 1 MiB` git budget)

---

## 1. Executive Summary & Exit-Gate Checklist

- [x] **Zero Hugging Face Weight Downloads:** `0 B` downloaded from Hugging Face; both the hybrid pack splicer and `tf-dsv41-engram-pack` executed inside Docker with `--network none`.
- [x] **Clean-Room Apache-2.0 Firewall & Upstream Pinning:** `ashhart/TensorFold @ 83b5b7f186570f74066f31454b43f499d54a8628`, `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks @ 67f7fe4b014efc6c3b8cde50aacdd0ced9df83c7` (`76` patches `0001..0076`), `xgrammar @ v0.2.8` (`97787376faee5ed8466cfad57c99855e4ce2f6aa`), and `NOTICE` verified (`3/3` firewall tests PASS; `0` AGPL-3.0 contamination).
- [x] **Base `TensorFold` Toolchain Image on `msi` (`dsv41-tf-surgical:s0-base`):** Built in `1,401s` (`BUILD_JOBS=4`, `Zig 0.17.0`, `sm_121a`); all 5 binaries (`tensorfold-dsv41`, `tf-dsv41`, `tf-dsv41-token-map`, `tf-dsv41-assets`, `tf-dsv41-engram-pack`), `tp_mailbox.fatbin` (`sm_121` cubin), `libtfgrammar.so`, `libturbojpeg.so.0`, `libwebpdecoder.so.3`, and `/opt/tensorfold/share/vision` independently verified.
- [x] **Zero-Download Hybrid Pack Splice (`/home/jeff/models/dsv41-tf-surgical/`):** `46` shards (`191.6102 GiB`, `180,543` tensors = `3,921` non-routed + `15,360` routed experts), `100%` `4,096 B` `O_DIRECT`-aligned (`0` unaligned headers/tensors/EOFs), exact `TensorFold` `projection.zig` dtypes (`I8` + `F8_E8M0` for `1,283` Hot `MXFP4`; `I16` `[..., 48]` / `[..., 32]` for `8,424` Warm `3.0b` & `5,653` Cold `2.0b` `MUL1`), `8` non-table Engram tensors (`L1`, `L14`) injected, `0` `engram.embed.*` leftovers, and `100%` bit-exact Layer-0 GPU Viterbi `2.0b` parity vs. `Surgical V3 Stage-B Golden` (`70,778,880 B` checked, `0` mismatches).
- [x] **Zero-Download Engram Packing (`r0` & `r1`):** `/home/jeff/models/dsv41-tf-engram-r0` (`94.4159 GiB`, `189s`) and `/home/jeff/models/dsv41-tf-engram-r1` (`94.4172 GiB`, `190s`) packed from local `deepseek_1214` shards `47 & 48`; `0` bad rows on inline (`200,004` rows/rank), subagent (`4,100` rows/rank), and independent orchestrator (`1,028` rows/rank) `tf-dsv41-engram-pack verify` runs.
- [x] **Consolidated `Z3` Layout & Memory Budget Proofs:** `4/4` `Z3` formal proofs (`UNSAT` on negation) PASS (`7/7` total `pytest` PASS in `0.26s`), proving `TP=2` `128/64/32/16`-col cut equivalence, `4,096 B` alignment, `15,360`-expert bijection, and `95.9746 GiB/rank <= 99.5 GiB/rank` resident device weight budget.
- [x] **Unified-RAM & Swap Safety:** `SwapUsed` delta vs. Plan B idle baseline was **`-11.39 MiB`** on `msi` (`0.0 MiB` progressive swap growth; `117.47 GiB` `MemAvailable`, `1,387.3 GiB` free NVMe on `msi`).

---

## 2. Exact Changes, Files Created & Reproducible Commands

- **Project Scaffolding & Upstream Pinning (`dsv41-tensorfold-a/`):**
  - `NOTICE` — Clean-room Apache-2.0 / MIT / BSD-3-Clause third-party attributions.
  - `README.md` — Orientation, `S0–S4` tracker, and measured `TP=2` resident memory table.
  - `upstream/Dockerfile` — Reproducible Zig `0.17.0` + `sm_121a` build using local cached `cu135` base image (`ENTRYPOINT []`), `codeload.github.com` commit-verified tarballs (`git get-tar-commit-id`), `76` MiaAI patches (`0001..0076`), `xgrammar v0.2.8`, `libjpeg-turbo 3.1.4.1`, and `libwebp 1.6.0`.
  - `upstream/patches-upstream/0001..0076-*.patch` + `upstream/scripts/` + `upstream/tools/vision/` + `upstream/UPSTREAM_PIN.json`.
  - `patches-surgical/.gitkeep` — Slot reserved for `0077..0080` in Milestone `S1`.
- **Foundry Scripts & Tests:**
  - `splice/build_tf_surgical_pack.py` — Streaming `4,096 B`-aligned zero-download splicer with zero-PyTorch `libcudart.so` `ctypes` GPU Viterbi `2.0b` quantizer (`< 130 MiB` GPU UMA) and `128 MiB` periodic `os.fdatasync()` + `POSIX_FADV_DONTNEED` page-cache hygiene.
  - `scripts/s0_foundry_splice_msi.sh` — End-to-end `msi` foundry build, splice, and Engram pack/verify driver.
  - `tests/test_license_firewall.py` — AGPL-3.0 scanner, `NOTICE` completeness, and 76-patch SHA-256 verification.
  - `tests/test_s0_z3_hybrid_layout.py` — Consolidated `Z3` formal proofs for `TP=2` cut equivalence, `4,096 B` alignment, `15,360`-expert bijection, and `<= 99.5 GiB/rank` budget.
- **Reproducible Commands:**
  ```bash
  # 1. Run S0 foundry build, hybrid pack splice & Engram pack/verify on msi
  ssh msi 'BUILD_JOBS=4 bash /home/jeff/dsv41-tensorfold-a/scripts/s0_foundry_splice_msi.sh'

  # 2. Run consolidated Z3 formal proofs + AGPL-3.0 license firewall locally
  /home/jeff/Projects/agy/local-AI/.venv/bin/pytest dsv41-tensorfold-a/tests -v
  ```

---

## 3. Silicon Measurements & Verification Receipts

| Metric / Verification Item | Target / Gate | Measured Value | Receipt File |
|---|---:|---:|---|
| Hugging Face weight downloads | `0 B` | **`0 B`** (`--network none`) | `reports/receipts/s0/s0_splice_manifest.json` |
| `dsv41-tf-surgical:s0-base` build | `sm_121a`, `76` patches | **`1,401s`**, `27.66 GiB`, `sm_121` ELF verified | `reports/receipts/s0/s0_toolchain_build_receipt.json` |
| Hybrid pack shard count & alignment | `46` shards, `4,096 B` aligned | **`46 / 46`** (`0` unaligned across `180,543` tensors) | `reports/receipts/s0/s0_splice_manifest.json` |
| Hybrid pack total size (`msi` NVMe) | `~192 GiB` | **`191.6102 GiB`** (`205,739,921,408 B`, `1,605.35s`) | `reports/receipts/s0/s0_splice_manifest.json` |
| `TP=2` resident device weights / rank | `<= 99.5 GiB/rank` | **`95.9746 GiB/rank`** (`103,051,991,624 B/rank`) | `reports/receipts/s0/s0_splice_manifest.json` |
| Routed expert tier bijection | `1,283 + 8,424 + 5,653 = 15,360` | **`1,283` Hot + `8,424` Warm + `5,653` Cold** | `reports/receipts/s0/s0_splice_manifest.json` |
| Layer-0 GPU Viterbi `2.0b` vs Stage-B | `0` byte mismatches | **`0 / 70,778,880 B`** (`24` full matrices) | `reports/receipts/s0/s0_splice_manifest.json` |
| Engram Rank 0 (`engram-l{1,14}-r0of2.bin`) | `~94.5 GiB`, `0` bad rows | **`94.4159 GiB`** (`189s`), **`0` bad rows** | `reports/receipts/s0/s0_engram_pack_receipt.json` |
| Engram Rank 1 (`engram-l{1,14}-r1of2.bin`) | `~94.5 GiB`, `0` bad rows | **`94.4172 GiB`** (`190s`), **`0` bad rows** | `reports/receipts/s0/s0_engram_pack_receipt.json` |
| `Z3` + License Firewall `pytest` | `100%` PASS | **`7 / 7 PASS`** (`0.26s`) | `reports/receipts/s0/s0_pytest_summary.txt` |
| `msi` post-`S0` Swap delta / Free NVMe | `0.0 MiB` swap growth | **`-11.39 MiB`** (`117.47 GiB` RAM, `1,387.3 GiB` free) | `reports/receipts/s0/s0_post_cluster_status.json` |

### Exact `TP=2` Per-Rank Resident Breakdown (`s0_splice_manifest.json`)

| Category | Bytes / Rank | GiB / Rank | Notes |
|---|---:|---:|---|
| Embed + `norm` + `head` (`BF16`) | `1,323,837,440` | `1.2329` | Lossless `1214` |
| 40L Non-Routed Backbone Spine (`MXFP8` + `BF16/F32`) | `4,139,433,408` | `3.8551` | Includes injected `L1/L14` `engram.{q,k,wkv}` |
| 3L `DSpark` (`mtp.0..2` + `3×128` `MXFP4` + Markov) | `4,093,681,032` | `3.8125` | Lossless `1214` |
| Routed Hot `MXFP4` (`1,283` experts) | `12,060,610,560` | `11.2323` | `I8` `.weight` + `F8_E8M0` `.scale` |
| Routed Warm `3.0b MUL1` (`8,424` experts, `k2=6`) | `55,897,620,480` | `52.0587` | `I16` `.trellis` `[..., 48]` |
| Routed Cold `2.0b MUL1` (`5,653` experts, `k2=4`) | `25,007,063,040` | `23.2896` | `I16` `.trellis` `[..., 32]` (GPU Viterbi) |
| Routed Hadamard Scales (`.suh` / `.svh`) | `529,745,664` | `0.4934` | Preserved LDLQ scales (`14,077` `MUL1` experts) |
| **Total Resident Device Weights / Rank** | **`103,051,991,624`** | **`95.9746`** | **`3.53 GiB` below `99.5 GiB` cap** |

---

## 4. Independent Orchestrator Verification & `Z3` Checks

1. **Direct `msi` Silicon Audit (Orchestrator):**
   - Verified `dsv41-tf-surgical:s0-base` image ID `sha256:9c2f3f23a6bcbc87b8c616a60b7dae2f23bcdb973d9f7584ad9331058ae4080c`, all 5 executables, `libtfgrammar.so`, and `cuobjdump -lelf` (`tp_mailbox.1.sm_121.cubin`).
   - Independently scanned all `46` `.safetensors` files (`180,543` tensors) on `msi`: `0` unaligned headers/offsets/EOFs, exact `[1283, 8424, 5653]` expert tiers with exact dtypes/shapes, `8` injected non-table Engram tensors (`layers.{1,14}.engram.{k_weight,q_weight,wkv.scale,wkv.weight}`), `0` `engram.embed.*` in `/model`, valid `checkpoint_metadata.zig` `config.json`, and 100% SHA-256 spot-check match on shards `01, 02, 43`.
   - Independently ran `tf-dsv41-engram-pack verify --samples 512` on both `r0` and `r1`: `PASS: 1028 rows read back through engram_rows, 0 differ` on each rank.
2. **Consolidated `pytest` (`7 / 7 PASS` in `0.26s`):**
   - `test_license_firewall.py`: `test_zero_agpl_contamination`, `test_notice_complete_and_permissive`, `test_upstream_patch_pin_integrity`.
   - `test_s0_z3_hybrid_layout.py`: `test_z3_tp2_partition_tile_equivalence`, `test_z3_odirect_4096_alignment_symbolic_and_concrete`, `test_z3_expert_15360_tier_bijection`, `test_z3_per_rank_memory_budget_within_99_5_gib`.

---

## 5. Surprises, Resolutions & Readiness for `S1`

1. **`msi` Unified-RAM Contention Under Live `TP=2` `dsv41-surgical-v3`:** Initial `zig build dsv41-serve -Doptimize=ReleaseFast` needed `~6.4 GiB` per LLVM codegen process, exceeding the `3.0 GiB` free RAM on `msi` while `dsv41-surgical-v3` Rank 1 held `121.5 GiB`. Stopping `dsv41-surgical-v3` per Plan B freed `117.5 GiB` on `msi`, after which `BUILD_JOBS=4`, the 46-shard splice, and both Engram packs ran with `0.0 MiB` swap growth (`>= 117.1 GiB` free throughout).
2. **`github.com` Clone Stalls & `xgrammar` Tag Check:** Replaced `git fetch` / `git clone` in `upstream/Dockerfile` with `codeload.github.com` tarball fetches verified by `git get-tar-commit-id` and tagged `/deps/xgrammar` as `v0.2.8` to satisfy `TensorFold/zig/build/grammar.zig`.
3. **Ready for Milestone `S1`:** `dsv41-tf-surgical:s0-base`, `/home/jeff/models/dsv41-tf-surgical/`, and `/home/jeff/models/dsv41-tf-engram-r{0,1}` are verified on `msi` with `1,387.3 GiB` free NVMe and `117.47 GiB` free Unified RAM — ready to author `patches-surgical/0077..0080` and verify single-GPU kernels + `prepared-r{0,1}` in Milestone `S1`.
