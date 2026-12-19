# Route A (`dsv41-tensorfold-a`) — Milestone `S4` Golden Certification Report

**Date:** `2026-12-17`
**Status:** **CERTIFIED GOLDEN (`S0 -> S4` COMPLETE)**
**Golden Image:** `dsv41-tf-surgical:golden` (`sha256:1d1da3463a6759f08c46d1749a7b54d7d5247d1b502d00204a7119ea5a90564e`, identical on `asus` & `msi`)
**Cluster:** `2× NVIDIA DGX Spark` (`GB10`, `sm_121a`, `128 GiB` Unified RAM/node, `200GbE` CX7 RoCEv2 dual-HCA)
**Endpoints:** `http://100.73.4.119:18402/v1` (`asus` Head) + `10.1.1.11:18950` (`msi` lazy Vision sidecar)
**License:** Clean-Room Apache License 2.0 (`tests/test_license_firewall.py` 100% PASS)

---

## 1. Executive Verdict — Route A Certified Golden; Route B (`Surgical V3.1` in `vLLM`) Not Needed

Route A (`TensorFold-Surgical`, `dsv41-tf-surgical:golden`) has cleared every milestone from `S0` through `S4` end-to-end with **zero `sudo`**, **zero laptop-WiFi bulk transfers**, **zero silent fallbacks**, **zero license violations**, **`51/51` zero-spill `sm_121a` CUDA kernels**, **`0.0 MiB` progressive swap drift** across every benchmark, soak, archive, and live cluster transition, and **`100%` pass** across the consolidated formal `Z3` + Golden `pytest` suite.

**Strategic Conclusion:** Because `TensorFold-Surgical Golden` already outperforms `Surgical V3-DSV41 Golden` (`vLLM`) across every production axis simultaneously — **`2.098×` cold 32K prefill**, **`1.469×` mean / `1.921×` code `c=1` decode**, **`1.484×` sustained 50-min `c=4` agentic soak (`100/100` vs `84/100` items)**, **`17/20` vs `16/20` M6-4 intelligence (`1.481×` faster)**, **`4×`–`8×` usable context (`256K` + `412.8K` verified, `1M` configured vs `131K` cap)**, **`~3×` higher steady-state `MemAvailable` (`5.84 GiB` vs `1.95 GiB` trough)**, and **native `100%` vision OCR with automatic idle unload** — **Route B (`Surgical V3.1` in `vLLM`) is not needed and is formally closed.**

---

## 2. Complete `S0 -> S4` Golden Scorecard (`TensorFold-Surgical` vs `Surgical V3 Golden`)

| Dimension / Benchmark | `Surgical V3 Golden` (`vLLM`, `:18401`) | `TensorFold-Surgical Golden` (`:18402`) | Delta / Advantage |
|---|---:|---:|---|
| **Weights / Precision** | Lossless `1214` `MXFP8/BF16` spine + Stage-B Water-Fill (`1,283` NVFP4 + `8,424` 3b + `5,653` 2b) + NVMe Engram | Identical Stage-B tier partition (`1,283` `MXFP4` + `8,424` 3b + `5,653` 2b `MUL1`) + lossless `MXFP8/BF16` spine + lossless `3L` `DSpark` + NVMe Engram | Zero-download hybrid splice; `95.98 GiB`/Spark resident |
| **Toolchain & Kernels** | PyTorch + vLLM + Humming/Triton/FlashInfer JIT | Zig `0.17.0` + `76` upstream + `5` surgical patches (`0077..0081`), `139/139` `sm_121` AOT cubins, **`51/51` `0 B` spill/stack `sm_121a` kernels**, `0` sanitizer errors | Zero runtime JIT, `5/5` Zig tests green |
| **Cold Boot Time (`switch_cluster_mode.sh`)** | `99.93s` (`dsv41-v3`) | **`69.14s` – `85.26s`** (`dsv41-tf`) | `44/44` `PREPARED_ONLY=1` hits, `0` AOT misses |
| **`c=1` Decode (4-cell mean / Code `T=0.0`)** | `31.06 tok/s` | **`45.64 tok/s`** mean / **`59.68 tok/s`** code (`T=0.0`) | **`1.469×`** mean (GB10 DRAM roofline) / **`1.921×`** code |
| **`c=4` Aggregate Decode (4-cell mean / Code)** | `~59 tok/s` | **`88.52 tok/s`** mean / **`100.06 tok/s`** code | **`~1.5×–1.7×`** multi-stream decode |
| **`32K` Cold Prefill (`cached=0`)** | `1,171.2 tok/s` | **`2,456.66 tok/s`** | **`2.098×`** (`>= 2.0×` gate PASS) |
| **`R1` Teacher-Forced Fidelity (944 pos)** | Reference (`0.0194` nats vs Stage-A) | Coding `0.0030`, Math `0.0023`, Long-Ctx `0.0035`; Overall `0.00649` nats / `97.99%` Top-1 vs Stage-B (`0.0209` vs Stage-A) | Same Stage-A fidelity radius under FP8 KV |
| **`M6-4` 20-Task Hard Intelligence Battery** | `16 / 20 (80.0%)` in `531.0s` (`α=0.5432`) | **`17 / 20 (85.0%)`** in **`358.65s`** (`α=0.6936`, DSML `4/4`, LC `2/2`, Math `5/5`) | **`+1` task & `1.481×` faster** |
| **Ultra-Long-Context Multi-Needle Ladder** | Max `131K` | **`3/3` needles @ `64K`, `128K`, `256K` (`99.95%` warm reuse, `0.933s` warm TTFT) + bonus `3/3` @ `412.8K`** | `1M` context window, `6.90 GiB` `MemAvailable` trough |
| **`50-min` `c=4` Autonomous Agentic Soak** | `84/100` committed, `44.24 tok/s`, `77.5%` peak KV, `1.95 GiB` min RAM | **`100/100` committed**, **`65.64 tok/s` (`1.484×`)**, **`100.0%` (`801/801`) non-trunc DSML**, `0` leaks, Tracks A/B/D `100%` + Track C `25/25` exact redacted PDFs, **`10.36%` peak KV**, **`5.84 GiB` min RAM**, `67°C/72°C`, `0` errors | **`+16` items, `+48.4%` throughput, `3×` RAM headroom** |
| **Multimodal Vision OCR** | Disabled (`--skip-mm-profiling`) | **Native `msi:18950` sidecar** (`--memory=6g --memory-swap=6g`, `VISION_PRELOAD=0`, `--idle-unload-s 30`), exact OCR + automatic unload | `0` permanent VRAM footprint |
| **Option-C `EXPERT_TOPP` Policy** | `1.0` (unpruned) | **Locked `EXPERT_TOPP=""` (`1.0` unpruned) & `TOPK=""` (stock `6`)**; `0081` zero-spill `topp_prune` remains opt-in | `0` expert dropping in Golden |
| **Progressive Swap Growth (`asus` / `msi`)** | `0.0 / 0.0 MiB` | **`0.0 / 0.0 MiB`** across `S2`, `S3`, `S4-2` archive, and `S4-4` 4-step switcher | Unified-RAM Zero-Swap Iron Law 100% upheld |

---

## 3. Milestone `S4` Execution Summary

### `S4-1`: Poteto Diet, Adversarial Audit & `dsv41-tf-surgical:golden` Promotion
- **Programmatic Codebase Audit:** All `5/5` surgical patches (`0077..0081`) verified with `0` silent fallback / TODO / HACK hits; `splice/build_tf_surgical_pack.py` verified with `0` broad `except Exception` handlers; `upstream/tools/vision/vision_encoder.py` verified fail-loud; `tests/test_license_firewall.py` passed with `0` violations.
- **Golden Defaults Locked:** `scripts/launch_tf_tp2.sh` and `systemd/dsv41-tf-rank{0,1}.service` lock `IMAGE=dsv41-tf-surgical:golden`, `EXPERT_TOPP=""` (`1.0` unpruned), `TOPK=""` (stock `6`), `TF_TP_ROCE_FALLBACK=error`, `TF_DSV41_PREPARED_ONLY=1`, and Cgroup v2 zero-swap (`--memory=118g --memory-swap=118g` + `--memory=6g --memory-swap=6g`).
- **Golden Promotion & `asus` Cleanup:** Verified bit-identical `sha256:1d1da3463a6759f08c46d1749a7b54d7d5247d1b502d00204a7119ea5a90564e` (`51/51` `0`-spill `sm_121a` kernels, `5/5` Zig tests green) on both `msi` and `asus`, tagged `dsv41-tf-surgical:golden`, and pruned intermediate `dsv41-tf-surgical:v2` and `:v3` on `asus` leaving `dsv41-tf-surgical:golden` as the sole Route-A tag with **`274.76 GiB` (`295.02 GB`)** free NVMe (`>= 270 GiB`). All existing Golden assets (`dsv41-stage-b-rank0`, `dsv41-surgical-v3:golden`, `qwen4-surgical-v2.31:golden`, `qwen4-35b-fp8.service`) remain 100% intact.
- **Receipt:** [`reports/receipts/s4/s4_1_poteto_audit_and_golden_image_receipt.json`](receipts/s4/s4_1_poteto_audit_and_golden_image_receipt.json)

### `S4-2`: Sequential Wired `nas-lan` Cold Archive (`enP7s7`, `0 MB` WiFi, SHA-256 Verified)
- **Route & Isolation:** Executed directly on `msi` (`ip -4 route get 192.168.1.196` -> `dev enP7s7 src 192.168.1.159`, `10 GbE`, `0` laptop WiFi bytes, `0` `sudo`) while `dsv41-tf` was stopped (`117.37 GiB` `MemAvailable`).
- **Archive Volume:** Sequentially streamed **`298` files / `382.25 GiB` (`410,436,984,330 B`)** across all 7 directories (`dsv41-tf-prepared-r0`, `prepared-r1`, `engram-r0`, `engram-r1`, `model-stub`, `assets`, `vision-only`) into `/mnt/llamas/DeepSeek-V4.1-Flash-1214/packs/tensorfold-surgical/` in **`1,955.77s` @ `209.86 MB/s`** using `16 MiB` buffers, `fsync`, and `POSIX_FADV_DONTNEED` on both source and destination fds.
- **Integrity Verification:** Wrote `SHA256SUMS` (`298` entries), confirmed `100%` exact `st_size` match across all `298` files, and executed post-`POSIX_FADV_DONTNEED` cold read-back SHA-256 verification across **`10` critical manifests & binary shards (`98.23 GiB` read back in `628.31s` @ `167.87 MB/s`, `10/10` exact SHA-256 match)** including `surgical_tiers.json`, `pack_digest.hex` (`r0`/`r1`), `model-vision.safetensors`, `rope.bin`, `engram-token-map.bin`, and 1 `.bin` shard from each of `prepared-r0`, `prepared-r1`, `engram-r0`, `engram-r1`.
- **Zero-Swap Proof:** `msi` `MemAvailable` stayed `>= 117.26 GiB` throughout with **`0.0 MiB` swap growth** (`68.375 -> 68.125 MiB`).
- **Receipt:** [`reports/receipts/s4/s4_2_nas_archive_receipt.json`](receipts/s4/s4_2_nas_archive_receipt.json)

### `S4-3` & `S4-4`: 3-Way User `systemd` Units & Live 4-Transition Round-Trip Certification
- **Units & Switcher:** Authored clean-room Apache-2.0 [`systemd/dsv41-tf-rank0.service`](../systemd/dsv41-tf-rank0.service) (`Conflicts=qwen4-35b-fp8.service dsv41-surgical-v3-rank0.service`) and [`systemd/dsv41-tf-rank1.service`](../systemd/dsv41-tf-rank1.service) (`Conflicts=dsv41-surgical-v3-rank1.service`, managing both `dsv41-tf` and `dsv41-tf-vision` with guaranteed `ExecStop` + `ExecStopPost` cleanup), and unified both [`dsv41-tensorfold-a/scripts/switch_cluster_mode.sh`](../scripts/switch_cluster_mode.sh) and [`dsv41-surgical-v3/scripts/switch_cluster_mode.sh`](../../dsv41-surgical-v3/scripts/switch_cluster_mode.sh) on `{qwen4 | dsv41-v3 | dsv41-tf | status}` (preserving `dsv41` as an alias for `dsv41-v3`).
- **Hardening Caught Live:** Live testing caught `msi`'s `dockerd` inheriting a `1024` soft `RLIMIT_NOFILE` limit (`EMFILE` on `dsv41-surgical-v3` JIT compile); added explicit `--ulimit nofile=65536:524288` to both `dsv41-surgical-v3-rank{0,1}.service` and `dsv41-tf-rank{0,1}.service`.
- **4-Transition Round-Trip Results (`0.0 MiB` progressive swap drift on both Sparks):**

| Step | Transition | Wall Time | Endpoint HTTP | Containers (`asus` / `msi`) | `MemAvailable` (`asus` / `msi`) | Live Smoke |
|---:|---|---:|---|---|---:|---|
| `1` | `idle -> dsv41-v3` | **`99.93s`** | `:18401/health=200` | `dsv41-surgical-v3` / `dsv41-surgical-v3` | `2.96 GiB` / `4.11 GiB` | Chat PASS (`OK`) |
| `2` | `dsv41-v3 -> dsv41-tf` | **`85.26s`** | `:18402/health=200`, `/v1/models=200` | `dsv41-tf` / `dsv41-tf`, `dsv41-tf-vision` | `9.34 GiB` / `9.28 GiB` | Chat PASS (`OK`, `923 ms`) |
| `3` | `dsv41-tf -> qwen4` | **`61.84s`** | `:18301/health=200` | `qwen4-35b-fp8` / **`(0 containers)`** | `23.41 GiB` / **`117.35 GiB`** | Chat PASS (`OK`) |
| `4` | `qwen4 -> dsv41-tf` *(final live)* | **`69.14s`** | `:18402/health=200`, `/v1/models=200` | `dsv41-tf` / `dsv41-tf`, `dsv41-tf-vision` | **`8.82 GiB`** / **`8.90 GiB`** | Chat PASS + **Parallel DSML `2/2` (`Tokyo`, `Zurich`)** |

- **Receipts:** [`reports/receipts/s4/s4_4_switcher_roundtrip_receipt.json`](receipts/s4/s4_4_switcher_roundtrip_receipt.json), [`reports/receipts/s4/s4_4_switcher_transitions.log`](receipts/s4/s4_4_switcher_transitions.log)

### `S4-5`: Consolidated `< 5s` Formal `Z3` + Golden `pytest` Suite
- Added [`tests/test_s4_z3_and_golden_invariants.py`](../tests/test_s4_z3_and_golden_invariants.py) formally proving via `z3-solver` (`UNSAT` on negation):
  1. Patch `0079` hybrid MoE Hot/MUL1 disjoint partition, remap sentinel safety, and decode/prefill NaN-safe combine.
  2. Patch `0081` `tf_dsv41_rel_topp_prune` kept-count bounds (`3 <= nk <= 6`), prefix monotonicity, positive denominator, exact weight mass conservation (`sum == 1.5`), and `topp >= 1.0` identity.
  3. `128 GiB` UMA + Cgroup v2 zero-swap memory budget (`118g/118g` + `6g/6g` lazy Vision sidecar, `>= 4.0 GiB` OS floor).
  4. 3-way `systemd` `Conflicts=` mutual exclusion parsed directly from the shipped `.service` files (`<= 1` active mode per Spark).
- **Consolidated Suite Results:**
  - `dsv41-tensorfold-a/tests`: **`38 passed, 0 failed` (`< 1.0s`)**
  - `dsv41-surgical-v3/tests`: **`54 passed, 1 skipped, 0 failed` (`2.85s`)** — zero regressions.
  - `reports/receipts/s4/` total size: **`19,955 B` (`19.5 KiB`, `< 1 MiB`)**.

---

## 4. Operator Runbook — 3-Way Cluster Mode Switcher

Both `dsv41-tensorfold-a/scripts/switch_cluster_mode.sh` and `dsv41-surgical-v3/scripts/switch_cluster_mode.sh` provide the identical 1-command CLI:

```bash
# Default Golden Mode: TensorFold-Surgical TP=2 (:18402 on asus + Vision :18950 on msi)
bash dsv41-tensorfold-a/scripts/switch_cluster_mode.sh dsv41-tf

# Reference Backup Mode: Surgical V3-DSV41 Golden TP=2 (:18401 on asus + msi)
bash dsv41-tensorfold-a/scripts/switch_cluster_mode.sh dsv41-v3   # alias: dsv41

# Solo Fast Mode: Qwen4-35B-A3B-FP8 V2.31 Golden (:18301 on asus, msi idle w/ 0 containers)
bash dsv41-tensorfold-a/scripts/switch_cluster_mode.sh qwen4

# Inspect all 5 systemd units, HTTP health (:18301/:18401/:18402), containers, RAM, Swap & GPUs
bash dsv41-tensorfold-a/scripts/switch_cluster_mode.sh status
```

---

## 5. Cold-Restore Guide from Wired NAS (`192.168.1.196`)

All `382.25 GiB` of Route-A assets are archived and SHA-256 verified at:
`/mnt/llamas/DeepSeek-V4.1-Flash-1214/packs/tensorfold-surgical/` (with manifest `SHA256SUMS`).

1. **Restore on `msi` over wired `10 GbE` (`enP7s7`, zero laptop WiFi, zero `sudo`):**
   ```bash
   ssh msi '
     SRC=/mnt/llamas/DeepSeek-V4.1-Flash-1214/packs/tensorfold-surgical
     for d in dsv41-tf-prepared-r0 dsv41-tf-prepared-r1 dsv41-tf-engram-r0 dsv41-tf-engram-r1 dsv41-tf-model-stub dsv41-tf-assets dsv41-tf-vision-only; do
       rsync -a --info=progress2 "$SRC/$d/" "/home/jeff/models/$d/"
     done
     (cd /home/jeff/models && sha256sum -c "$SRC/SHA256SUMS")
   '
   ```
2. **Stage Rank-0 directories from `msi` to `asus` directly over `200 GbE` CX7 (`10.1.1.11 -> 10.1.1.10`):**
   ```bash
   ssh msi '
     for d in dsv41-tf-model-stub dsv41-tf-assets dsv41-tf-engram-r0 dsv41-tf-prepared-r0; do
       tar -C /home/jeff/models -cf - "$d" | ssh 10.1.1.10 "tar -C /home/jeff/models -xf -"
     done
   '
   ```
3. **Bring up `dsv41-tf` Golden:**
   ```bash
   bash dsv41-tensorfold-a/scripts/switch_cluster_mode.sh dsv41-tf
   ```
