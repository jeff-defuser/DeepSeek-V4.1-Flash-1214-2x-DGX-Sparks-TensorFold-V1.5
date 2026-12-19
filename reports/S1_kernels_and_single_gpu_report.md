# Milestone `S1` Report — `TensorFold-Surgical` Zig/CUDA Patches (`0077..0080`), Single-GPU Verification & Pre-Built Rank Caches

- **Date:** `2026-12-17 12:35 +08:00`
- **Plan Reference:** [`../PLAN_A_V2.md`](../PLAN_A_V2.md) (`v2.0`, Milestone `S1`)
- **Hosts Touched:** `msi` (`edgexpert-0b13`) ONLY. `asus` (`gx10-3896`, running user's `qwen4-35b-fp8` personal file jobs) remained **100% untouched** (`asus` disk delta `-0.001 GiB`, container uptime uninterrupted).
- **Engine Image Built:** `dsv41-tf-surgical:v2` (`sha256:9391d1b0e5290b7b438c185dfedd3cb15935f9235b74b4b28a55d32adf240bf6`)
- **Raw Receipts Directory:** `dsv41-tensorfold-a/reports/receipts/s1/` (`~30 KiB` total, `< 1 MiB` git budget)

---

## 1. Executive Summary & Exit-Gate Checklist

- [x] **Surgical Patch Series (`0077..0080`, Apache-2.0) & `zig build test` PASS:** Built `dsv41-tf-surgical:v2` from clean `upstream/Dockerfile` (`TF_REF=83b5b7f186570f74066f31454b43f499d54a8628`, `76` upstream + `4` surgical patches, `-Dsm=121`, `RUN_ZIG_TESTS=1`). All Zig test targets (`test-dsv41-surgical`, `test-dsv41-shared`, `test-dsv41-sm-host`, `test-dsv41-token-map`, `test-dsv41-state`) exited `0`.
- [x] **`0`-Spill PTXAS Gate (`sm_121a`):** **`50 / 50`** kernels across `release_proj.cu` (9), `release_glue.cu` (2), `release_experts.cu` (12), and `x3ld_epi.cu` (27) compiled with **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** (including eliminating an upstream `4 B` spill in `tf_dsv41_rel_down_prompt` via `__launch_bounds__(128, 2)`).
- [x] **`compute-sanitizer` Gate:** `memcheck` **`0` errors**, `racecheck` **`0` hazards (`0` errors, `0` warnings)**, `synccheck` **`0` errors** across `MXFP8/BF16` spine + mixed-tier MoE decode/prefill harnesses (including NaN-poisoned all-Hot / Mixed / all-MUL1 edge cases).
- [x] **`64 MiB` Cold-L2 Microbenchmark Gate (`>= 165 GB/s`):** Skinny `MXFP8` spine decode (`M = 1, 4, 6, 16`) measured **`170.68–218.09 GB/s`** (`min = 170.68 GB/s >= 165 GB/s`, `72.7–92.9%` of GB10's `234.74 GB/s` pure read peak). Mixed-tier MoE (`23 Hot MXFP4 + 256 Warm 3b + 105 Cold 2b + MXFP8 shared`) outperformed `Surgical V3` by **`1.05×–1.26×`** at `M = 4..24` decode and **`2.41×`** at `M = 1024` prefill (`17.367 ms` vs. `41.886 ms`).
- [x] **Real-Weight `2L+L2 Hybrid Backbone + 3L Lossless DSpark` Numerical Fidelity (`cos >= 0.9999`):** Tested `23` organs using real `TP=2` Rank-0 weights from `/home/jeff/models/dsv41-tf-surgical/` + `dsv41-tf-engram-r0/` against an independent pure-PyTorch/NumPy FP32 reference: **`min_cosine = 0.9999985`**, **`0` NaN/Inf**.
- [x] **Offline Pre-Built Rank Caches, `< 100 MiB` Header Stub & `sm_121` Triton AOT `/assets`:**
  - `/home/jeff/models/dsv41-tf-prepared-r0` (`95.98 GiB`, `44` files) & `/home/jeff/models/dsv41-tf-prepared-r1` (`95.98 GiB`, `44` files) + `/home/jeff/models/dsv41-tf-model-stub` (`37.88 MiB`, `46` header-only shards).
  - Verified `TF_DSV41_PREPARED_ONLY=1` + `TF_DSV41_PREPARED_VERIFY=1` against `dsv41-tf-model-stub` on both ranks: **`44 / 44` hits, `0` misses, `0` SHA-256 errors** (`88.8s` / `89.6s` full SHA-256 verification).
  - `/home/jeff/models/dsv41-tf-assets` (`526.82 MiB`): `engram-token-map.bin` (`517,680 B`), `rope.bin` (`537,919,504 B`, `1,050,624` rows for `1M` context), `sigs.json` (`88` kernels), and **`139 / 139` `sm_121` Triton AOT cubins (`0` failed)** for exact unpruned `S2` settings (`EXPERT_TOPP=""`).
- [x] **Clean-Room License Firewall & Unified-RAM Safety:** Full `pytest` suite (**`12 / 12` PASS**); `msi` `SwapUsed` delta **`-2.64 MiB`** (`117.35 GiB` `MemAvailable`, `1,181.1 GiB` free NVMe); `asus` completely untouched.

---

## 2. Exact Changes, Patches & Verification Scripts Created

- **Clean-Room Apache-2.0 Surgical Patch Series (`dsv41-tensorfold-a/patches-surgical/`):**
  1. [`0077-hybrid-surgical-plan-and-prepared.patch`](../patches-surgical/0077-hybrid-surgical-plan-and-prepared.patch) (`60,175 B`, sha256 `82de2e4d...`) — Keeps `Config.format == .exl3` at `TF_TP_WORLD=2`, loads `tf_dsv41_rel_v1` on `sm_121a`, adds per-projection `.fp8_block`/`.bf16` fallback (`wo_a` slicing, `head` BF16, `dspark.main_proj` MXFP8), adds `HybridExperts` (`hot_ids`/`mul1_ids`, `hot_slot_of`/`mul1_slot_of`) on backbone `L0..39` + pure `.mxfp4` on DSpark `L40..42`, adds `TF_DSV41_PREPARED_ONLY=1` `<1 ms` `pack_digest.hex` fast-boot + header-only stub loader + `POSIX_FADV_DONTNEED`, and adds offline `tf-dsv41 prepare-rank` / `verify-prepared` CLI.
  2. [`0078-lossless-mxfp8-bf16-spine-rms-l2pf.patch`](../patches-surgical/0078-lossless-mxfp8-bf16-spine-rms-l2pf.patch) (`19,032 B`, sha256 `1fcac67e...`) — Per-projection `e.w.release.contains(w)` dispatch in `block.zig`, `block_prefill.zig`, `block_moe.zig`, and `dspark_emit.zig`; wires `r1` `RMS_FOLD` (`norm != null`) directly to `tf_dsv41_rel_rms_actq`; skips `kit_logits` for `BF16` `head`; enables `L2PF` `.weight` spans for `{w}.w`/`.s` + release `shared.0.{w1,w3}`.
  3. [`0079-mixed-tier-moe-decode-and-qmma-prefill.patch`](../patches-surgical/0079-mixed-tier-moe-decode-and-qmma-prefill.patch) (`39,208 B`, sha256 `a05794ea...`) — Eliminates upstream `4 B` spill in `tf_dsv41_rel_down_prompt` via `__launch_bounds__(128, 2)`; adds zero-spill `tf_dsv41_rel_mul1_remap`, `tf_dsv41_rel_hybrid_add`, and `tf_dsv41_rel_hybrid_combine` (with NaN-safe `w != 0.0f` guard); wires 100% `ROUND_GRAPH=1`-capturable mixed-tier decode (`MXFP4` hot + `MXFP8` shared + `MUL1` `k2 ∈ {4, 6}` `x3ld_epi`) and prefill (`64×64` `MXFP4` + `128×256` `MXFP8` + `gm2pf`/`x3gm`).
  4. [`0080-lossless-dspark-round-graph.patch`](../patches-surgical/0080-lossless-dspark-round-graph.patch) (`17,797 B`, sha256 `4c50bac8...`) — Wires 3-layer lossless `DSpark` (`L40..42` + `main_proj` + `head`) inside `ROUND_GRAPH=1`, updates `aot_needs.zig` for surgical hybrid `Widths`, adds missing `prediction` enum variant in `engine_capabilities.zig`, and adds 5 surgical unit tests (`surgical_test.zig`).
- **Verification Harness & Test Suite:**
  - [`scripts/s1_verify_and_microbench_msi.py`](../scripts/s1_verify_and_microbench_msi.py) — PTXAS `0`-spill audit, `compute-sanitizer` runner, `64 MiB` cold-L2 microbenchmark suite, and real-weight `23`-organ FP32 fidelity verifier.
  - [`tests/test_s1_surgical_patches_and_receipts.py`](../tests/test_s1_surgical_patches_and_receipts.py) — Programmatic enforcement of all `S1` exit gates.

---

## 3. Silicon Measurements & Verification Receipts

### 3.1 `64 MiB` Cold-L2 `MXFP8` Spine & Mixed-Tier MoE Microbenchmarks (`msi` GB10)

| Kernel / Workload | Shape / Config | Measured Latency / Throughput | Reference / Gate | Receipt |
|---|---|---:|---:|---|
| GB10 Pure Read Peak (`64 MiB`) | Streaming global read | **`234.74 GB/s`** | Hardware ceiling | `s1_cold_l2_microbench_receipt.json` |
| `MXFP8` `wq_a` (`M=1..16`, `s=4`) | `[1280, 5120]` | **`178.9–184.2 GB/s`** (`35.6–36.7 µs`) | `>= 165 GB/s` (**PASS**) | `s1_cold_l2_microbench_receipt.json` |
| `MXFP8` `wq_b_rank` (`M=1..16`, `s=1`) | `[16384, 1280]` | **`214.0–218.1 GB/s`** (`96.3–98.1 µs`) | `>= 165 GB/s` (**PASS**) | `s1_cold_l2_microbench_receipt.json` |
| `MXFP8` `wo_b_rank` (`M=1..16`, `s=1`) | `[5120, 4096]` | **`209.6–213.9 GB/s`** (`98.1–100.2 µs`) | `>= 165 GB/s` (**PASS**) | `s1_cold_l2_microbench_receipt.json` |
| `MXFP8` `shared_w1_rank` (`M=1..16`, `s=4`) | `[1152, 5120]` | **`170.7–181.2 GB/s`** (`32.6–34.6 µs`) | `>= 165 GB/s` (**PASS**) | `s1_cold_l2_microbench_receipt.json` |
| `MXFP8` `shared_w2_rank` (`M=1..16`, `s=1`) | `[5120, 1152]` | **`176.2–187.1 GB/s`** (`31.6–33.5 µs`) | `>= 165 GB/s` (**PASS**) | `s1_cold_l2_microbench_receipt.json` |
| `MXFP8` Prompt GEMM (`M=2048`) | `wo_b_rank [5120, 4096]` | **`91.20 TFLOP/s`** (`941.9 µs`) | Native `sm_121a` MMA | `s1_cold_l2_microbench_receipt.json` |
| Mixed-Tier MoE Decode (`M=4`, incl. shared) | `23 Hot / 256 3b / 105 2b` | **`958.4 µs`** (`38.3 ms` 40L) | V3 `1,003.3 µs` (**`1.05×`**) | `s1_cold_l2_microbench_receipt.json` |
| Mixed-Tier MoE Decode (`M=16`, incl. shared) | `23 Hot / 256 3b / 105 2b` | **`2,574.3 µs`** (`103.0 ms` 40L) | V3 `2,971.7 µs` (**`1.15×`**) | `s1_cold_l2_microbench_receipt.json` |
| Mixed-Tier MoE Decode (`M=24`, incl. shared) | `23 Hot / 256 3b / 105 2b` | **`3,359.6 µs`** (`134.4 ms` 40L) | V3 `4,243.3 µs` (**`1.26×`**) | `s1_cold_l2_microbench_receipt.json` |
| Mixed-Tier MoE Prefill (`M=1024, k=6`) | `384` active + shared | **`17.367 ms`** (`694.7 ms` 40L) | V3 `41.886 ms` (**`2.41×`**) | `s1_cold_l2_microbench_receipt.json` |

### 3.2 Real-Weight `2L+L2 Hybrid Backbone + 3L Lossless DSpark` Fidelity (`23` Organs)

| Organ Group (Real `dsv41-tf-surgical` Rank-0 Weights) | Precision / Format | Cosine vs. FP32 Ref | NaN / Inf |
|---|---|---:|---:|
| Backbone `L0` CSA2 (`wq_a`, `wkv`, `wq_b`, `wo_a`, `wo_b`) | Lossless `MXFP8` (`rms_actq` + `fp8`) | `0.9999986 – 0.9999988` | `0` |
| Backbone `L0` Hybrid MoE + Shared (`23` Hot + `361` MUL1 `k2∈{4,6}`) | `MXFP4 + 3b/2b MUL1 + MXFP8` | **`1.0000000`** | `0` |
| Backbone `L1` Engram `wkv` + Hybrid MoE (`27` Hot + `357` MUL1) | `MXFP8 + MXFP4 + 3b/2b MUL1` | **`0.9999987 / 0.9999999`** | `0` |
| Backbone `L2` Compressor (`wkv`, `wgate`) & Indexer (`wk`, `wq_b`) | `BF16` + `MXFP8` | `0.9999985 – 0.9999987` | `0` |
| 3L Lossless `DSpark` (`main_proj`, `mtp.0..2` CSA2 + `128` `MXFP4` MoE) | `MXFP8 + MXFP4 + MXFP8` shared | `0.9999986 – 1.0000000` | `0` |
| `BF16` `head` (`64,640` Rank-0 vocab rows → FP32 logits) | `BF16 → FP32` | **`1.0000000`** | `0` |
| **Global Minimum Across All `23` Organs** | **Hard Gate `>= 0.9999`** | **`0.9999985`** (**PASS**) | **`0`** |

### 3.3 Pre-Built Prepared Caches, Header Stub & Triton AOT Assets (`msi` NVMe)

| Artifact Path on `msi` | Size | Contents & Independent Verification |
|---|---:|---|
| `/home/jeff/models/dsv41-tf-prepared-r0` | **`95.98 GiB`** | `44` `.bin` layer images + `pack_digest.hex`; `PREPARED_ONLY=1` + `VERIFY=1` `44/44` hits, `0` misses, `0` SHA-256 errors |
| `/home/jeff/models/dsv41-tf-prepared-r1` | **`95.98 GiB`** | `44` `.bin` layer images + `pack_digest.hex`; `PREPARED_ONLY=1` + `VERIFY=1` `44/44` hits, `0` misses, `0` SHA-256 errors |
| `/home/jeff/models/dsv41-tf-model-stub` | **`37.88 MiB`** | `46` header-only `.safetensors` + `config.json` + `tokenizer*.json` + `encoding/` + `surgical_tiers.json` (`< 100 MiB` gate PASS) |
| `/home/jeff/models/dsv41-tf-assets` | **`526.82 MiB`** | `engram-token-map.bin` (`517,680 B`), `rope.bin` (`537,919,504 B`, `1M` ctx), `sigs.json` (`88` kernels), `aot/cubins/*.cubin` (**`139 / 139`**, `0` failed) |

---

## 4. Independent Orchestrator Audit & `pytest` Summary

- Directly verified identical SHA-256 of `patches-surgical/0077..0080` between local workspace and `msi`.
- Directly verified `dsv41-tf-surgical:v2` digest (`sha256:9391d1b0...0bf6`), all 5 TensorFold executables, `libtfgrammar.so`, and `tp_mailbox.fatbin` on `msi`.
- Directly inspected `dsv41-tf-prepared-r0` (`44` `.bin`), `dsv41-tf-prepared-r1` (`44` `.bin`), `dsv41-tf-model-stub` (`46` header-only shards, `37.88 MiB`), and `dsv41-tf-assets/aot/cubins/` (`139` cubins + `aot.json` `139` kernels) on `msi`.
- Verified `asus` (`qwen4-35b-fp8` Up 5h, disk delta `-0.001 GiB`) remained 100% untouched, and `msi` maintained `117.35 GiB` `MemAvailable`, `SwapUsed = 43.4 MiB` (`-2.64 MiB` vs. post-`S0`), and `1,181.1 GiB` free NVMe.
- Local `pytest` suite (`test_license_firewall.py` + `test_s0_z3_hybrid_layout.py` + `test_s1_surgical_patches_and_receipts.py`): **`12 / 12 PASS`**.

---

## 5. Readiness for Milestone `S2` (Dual-Node `TP=2` Bring-Up on `asus:18402`)

Everything needed for zero-`sudo`, zero-NFS CX7 staging (`dsv41-tf-surgical:v2`, `dsv41-tf-engram-r0`, `dsv41-tf-prepared-r0`, `dsv41-tf-model-stub`, and `dsv41-tf-assets`) is verified and ready on `msi`. Milestone `S2` is the first stage that touches `asus` (reclaiming retired `stage-a-rank0` + `:m5`/`:m6`, streaming Rank-0 artifacts over CX7, and starting `TP=2` `dsv41-tf` across `asus + msi`), so we pause here until the user finishes his `Qwen4 35B` personal file jobs on `asus`.
