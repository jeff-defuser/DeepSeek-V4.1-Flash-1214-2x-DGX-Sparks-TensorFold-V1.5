> [!IMPORTANT]
> **Superseded by [`PLAN_A_V2.md`](PLAN_A_V2.md) (`v2.0`, `2026-12-16`):** Per Jeff's decision, `v1.0` Phases `A0–A2` (downloading and evaluating MiaAI's lossy-spine `2.92 bpw` EXL3 checkpoint) are skipped. Route A now starts directly at **`TensorFold-Surgical`** (100% lossless `1214` spine + Stage-B Water-Fill experts built from `msi`'s local assets with `0 B` weight downloads, zero `sudo`, and zero NFS) under Milestones **`S0 → S4`** in [`PLAN_A_V2.md`](PLAN_A_V2.md).

# Route A Master Plan — `TensorFold` Native Zig Engine Evaluation & `TensorFold-Surgical` Lossless-Spine Hybrid on `2× NVIDIA DGX Spark`

- **Document Version:** `v1.0` (`2026-12-16`)
- **Project Root:** `dsv41-tensorfold-a/` (sibling to `dsv41-surgical-v3/` inside `local-AI`)
- **Target Model:** [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (`rev: 1589ebaad349c28fa53ee02584ff0b48c1728522`, MIT)
- **Candidate Upstream Stack:** [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) (`83b5b7f1`, Zig `0.17.0`, `Apache-2.0`) + [`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) (`patches-upstream/0001..0076`, `Apache-2.0`)
- **Reference Baseline to Beat:** **`Surgical V3-DSV41 Golden`** (`dsv41-surgical-v3:golden`, `:18401`, certified in [`../dsv41-surgical-v3/reports/M7_golden_certification_report.md`](../dsv41-surgical-v3/reports/M7_golden_certification_report.md))
- **Project License:** **Apache License 2.0** (100% clean-room free of `AGPL-3.0`)

---

## 1. Mission, Strategy & Two-Phase Decision Architecture

We are evaluating **Route A (`TensorFold` native Zig + CUDA/RoCE engine)** head-to-head against our certified **`Surgical V3-DSV41 Golden`** (`vLLM 0.35` custom engine), prior to executing **Route B (`Surgical V3.1` inside `vLLM`)**, to select our daily-driver production engine on twin NVIDIA DGX Sparks (`asus + msi`, `GB10 sm_121a`, dual-rail `200GbE ConnectX-7`).

### Why MiaAI / `TensorFold` Is Currently ~2.0–2.6× Faster Than `Surgical V3`

Cross-referencing our `M6-1` CUPTI hardware trace (`../dsv41-surgical-v3/reports/receipts/m6/m6_1_xray_m6_cupti.json`) against `TensorFold` and MiaAI's 76 patches isolates **7 concrete factors**:

1. **Two Quality-for-Speed Shortcuts in MiaAI's Default Recipe (Must Be Controlled / Eliminated):**
   - **Quantized Non-Routed Spine (`~1.4 GiB/step` less LPDDR5x read traffic):** `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` quantizes MLA attention (`5.0 bpw`), shared experts (`5.0 bpw`), `lm_head` & sparse indexers (`6.0 bpw`), and the 3-layer `DSpark` drafter (`4.0 bpw`) into EXL3 `mul1`. By contrast, `Surgical V3` keeps 100% of the `~3.70 GiB/rank` non-routed spine & `DSpark` byte-identical to upstream `1214` (`MXFP8` + `BF16` + `MXFP4`).
   - **Default `EXPERT_TOPP=0.85` Lossy Runtime Expert Pruning (`scripts/config.sh:107`, patches `0031` & `0054`):** Drops the lowest-weight ~15% of router probability mass on Target and selectively on `DSpark`, cutting 25–35% of cold expert reads at `c=2..4` at the expense of tool-call/reasoning fidelity.
2. **Five Pure Systems & Kernel Engineering Wins (Zero Quality Penalty):**
   - **One-Shot GPU RDMA Mailbox (`tp_mailbox.fatbin` / `roce_bulk.cu`, `TF_TP_ROCE_FAST=1`) + `KV_SPLIT=0` Replicated MLA KV:** Eliminates `vLLM`'s `94` NCCL Ring `AllReduce/AllGather` calls/step (`11.87 ms/step` in our `M6` trace → `~1.5–2.0 ms/step`) and removes 8 KV exchanges per round.
   - **Zero-Python Whole-Round CUDA Graph (`ROUND_GRAPH=1`) & Deep Kernel Fusion:** Captures Target + graphed 2-rank full-vocab FP8 Markov-Gumbel `DSpark` (`0047`, `0070`) in a single round graph, fusing paired `gate+up` shared `rot_in` (`0061`), `SwiGLU` epilogues (`0031`), `wo_a+wo_b+rot` (`0033`), deferred `ALL4 mHC` (`0059`), and short-context sparse-indexer skip (`0050`), while avoiding PyTorch's `17.23 ms/step` SM80 WMMA BF16 fallback kernels.
   - **GB10 24 MiB L2 Cache Pacer & Eviction Hints (`L2PF=1`, `0022/0030/0031/0053`):** Prefetches upcoming `O / F / X / HEAD` weights into GB10's 24 MiB L2 cache at `150 GB/s` on a side stream while marking transient activation writes `L2::evict_first`.
   - **Zero-Cost `CopyDrafter` (`COPY_FIRST=1`, `0071`) + `W=3 → J=2` Multi-Stream Draft Compaction (`0058`):** Skips the 3-layer `DSpark` neural pass entirely on priced suffix/n-gram copy hits (doubling code/JSON/DSML speed) and trims low-survival tail draft rows *before* 40-layer Target MoE verification at `c >= 3`.
   - **Native `sm_121` `FP8 QMMA.16832` (`BM=128, BN=128`) Prefill (`0026`, `0032`) & `2,200 MHz` Clock Ceiling:** Fuses Hadamard rotation + E4M3 quantization directly into `QMMA.16832` Tensor Cores (`~3,016 tok/s` prefill vs. our `INT8` `[P, K]` `CHUNK_M=1024` `1,171 tok/s`) and runs at `2,200 MHz` vs. our `1,989 MHz` (`+10.6%`).

### Two-Phase Strategy with an Objective Go / No-Go Quality Gate

- **Phase A-I (`Milestones A0 → A2`, ~1 Day): Fair Unpruned Shootout (`EXPERT_TOPP=1.0`).**
  Stand up `TensorFold` + MiaAI `2.92 bpw` cleanly on port `:18402` without disturbing `Surgical V3 Golden` (`:18401`) or `Qwen4-V2.31` (`:18301`). Force **`EXPERT_TOPP=1.0` (`TF_DSV41_EXPERT_TOPP` unset, zero expert dropping)**, separate clock effects (`1,989 MHz` vs. `2,200 MHz`), and run the **exact same `M6-4` 20-task hard intelligence sweep + `M7-4` 50-minute `c=4` 4-track Cryptographic Oracle soak** used to certify `Surgical V3 Golden`.
- **Hard Decision Gate After `A2`:**
  - **Outcome 1 (Direct Promotion to `A4`):** If unpruned `TensorFold` (`EXPERT_TOPP=1.0`) matches or beats `Surgical V3 Golden` on objective accuracy (`>= 16/20` on `M6-4`, `100.0%` Oracle compliance & `100.0%` non-truncated DSML JSON validity on `M7-4`) while delivering `~2×` faster wall-clock completion and `1M` context, `cal_v3.1`'s `5b/6b` spine is empirically validated — skip heavy Zig weight-format surgery (`A3`) and proceed directly to `A4` hardening.
  - **Outcome 2 (Execute `Milestone A3` — `TensorFold-Surgical` Hybrid):** If `A2` exposes reasoning, competition-math, long-context, or multi-turn DSML degradation compared to `Surgical V3 Golden`, execute `A3`: graft our **100% lossless upstream `1214` `MXFP8/BF16` spine + lossless `DSpark` + Stage-B Water-Fill (`MXFP4 + 3b + 2b`) routed experts** onto `TensorFold`'s native Zig + RDMA + `L2PF` + `CopyDrafter` runtime.

---

## 2. Pre-Verified Source Audit & Cluster Guardrails

### 2.1 Critical Trap #1 — Protecting `asus` (`387 GiB` Free NVMe) from `ENOSPC`

- **Verified Post-`M7` Disk State (`2026-12-16`):**
  - **`asus` (`gx10-3896`, 1 TB NVMe):** Only **`~387 GiB` free** (currently storing `Qwen4-V2.31`, `dsv41-stage-b-rank0` `96.95 GiB`, and `engram-rank0` `94.42 GiB`).
  - **`msi` (`edgexpert-0b13`, 4 TB NVMe):** **`~1.8 TiB` free**, and **already holds** verified raw `deepseek_1214` shards `47 & 48` (`/home/jeff/models/dsv41-raw/deepseek_1214/model-0004{7,8}-of-00048.safetensors`), plus cold backups on `nas-lan` (`192.168.1.196:/volume1/Llamas/DeepSeek-V4.1-Flash-1214/`).
- **Why Stock MiaAI `./scripts/prepare.sh` Must NEVER Run on `asus`:**
  Stock `prepare.sh` downloads `199 GiB` EXL3 weights + `189 GiB` raw Engram shards + `2 × 94.5 GiB` packed Engram outputs (`~577 GiB` peak) onto the head node, which would immediately exhaust `asus`'s `387 GiB` free space.
- **Mandatory Foundry & Storage Rule for Route A:**
  1. **100% Foundry Execution on `msi`:** All Docker image builds, `199 GiB` EXL3 downloads (`hf-mirror.com` over wired `enP7s7`, **`0 MB` over laptop WiFi**), `tf-dsv41-engram-pack` runs (reusing local `/home/jeff/models/dsv41-raw/deepseek_1214` — **`0 B` Engram re-download!**), and Triton AOT compilation run exclusively on `msi`.
  2. **Minimal `asus` NVMe Footprint (`<= 96 GiB` written to `asus`, retaining `>= 290 GiB` free):**
     Source audit of `zig/src/families/deepseek_v41/cuda_weights.zig` (`Weights.upload`) confirms `TensorFold` uploads `/model` (`~99.5 GiB`/rank) **100% into unified GPU RAM at startup** and never reads `/model` during live token generation; only `/engram` (`engram-l{1,14}-r*of2.bin`, `94.5 GiB`/rank) is accessed at runtime via local NVMe `io_uring` + `O_DIRECT`.
     - Therefore, during `A0–A2` evaluation, copy **only** one rank's packed `94.5 GiB` TensorFold Engram directory + `~1 GiB` `/assets` onto `asus` local NVMe (`asus` retains **`~291 GiB` free**!).
     - Run **Rank 0 (`tensorfold-dsv41 serve` on `:18402` + `dsv41-vision` sidecar) on `msi`** (where `/model` is local NVMe) and **Rank 1 (`tf-dsv41 follow`) on `asus`** mounting `/model` read-only over CX7 (`10.1.1.11`, `24.5 GB/s` link — loaded once at boot in seconds, zero runtime network traffic, and Vision sidecar RAM stays on `msi`!).

### 2.2 Pre-Verified `TensorFold` Codebase Feasibility for `Milestone A3` (`TensorFold-Surgical`)

Direct inspection of `ashhart/TensorFold @ 83b5b7f1` (`zig/src/families/deepseek_v41/` and `zig/kernels/cuda/deepseek_v41/`) confirmed that we do **not** need to write new `MXFP8` or `MXFP4` kernels from scratch for `A3`:

- **`release_proj.cu` & `release_dense.zig` (`tf_dsv41_rel_fp8` / `tf_dsv41_rel_bf16`):** Native `sm_121a` `FP8 × FP8` (`E4M3` + `32×32 UE8M0` block scales — exact upstream `1214` `MXFP8` format!) and `BF16 × BF16` kernels for decode (`16×64`), mid (`64×64`), and prompt (`128×256`) already exist in `TensorFold`.
- **`release_experts.cu` & `release_moe.cuh`:** Native `sm_121a` `MXFP4` (`E2M1 + UE8M0`) routed/DSpark expert kernels already exist in `TensorFold`.
- **`exl3_experts.cu`, `x3ld_epi.cu`, & `pfdense.cuh` (`0026`):** Native `sm_121a` `MUL1` (`k2 = 4, 5, 6, 8` → `2.0b, 2.5b, 3.0b, 4.0b`) expert decode & `FP8 QMMA.16832` prefill kernels already exist, and `cuda_weights.zig:admitExpertWidths(lo, hi)` already models variable expert bitwidth ranges.
- **Why Upstream Blocked Release Format on 2 Sparks (`cuda_format.zig:12-25`):** `release_world = 4` only existed because 100% unquantized `MXFP4` across all `15,360` experts totals `288 GiB` (`72 GiB × 4`). Combining **`release_dense` lossless `MXFP8/BF16` spine (`~5.04 GiB/rank`) + lossless `DSpark` (`~3.69 GiB/rank`)** with **Water-Filled `MXFP4 + 3b + 2b MUL1` routed experts (`~90.7 GiB/rank`)** totals **`~99.4 GiB/rank`** — fitting cleanly inside `2× DGX Spark` (`TF_TP_WORLD=2`) with `> 15 GiB/rank` headroom for the `1.5M` FP8 KV pool and whole-round CUDA graphs!

### 2.3 Non-Negotiable Operational & License Guardrails

1. **Zero Disruption to Existing Engines:** Never modify `dsv41-surgical-v3/` (`:18401`) or `qwen4-35b-fp8.service` (`:18301`). Route A uses port **`:18402`**, container names `dsv41-tf-rank{0,1}` / `dsv41-tf-vision`, and isolated cache directories (`~/.cache/dsv41-tensorfold-a/`).
2. **Clean-Room `Apache-2.0` License Firewall:** Verify every file and third-party notice (`TensorFold` `Apache-2.0`, MiaAI recipe/patches `Apache-2.0`, `ExLlamaV3` `MIT`, `xgrammar` `Apache-2.0`, `DeepSeek-V4.1-Flash-1214` `MIT`). Zero `AGPL-3.0` code anywhere; record attributions in `dsv41-tensorfold-a/NOTICE`.
3. **Zero-Swap Unified-RAM Iron Law:** `0.0 MiB` progressive swap growth across boot, `256K` prefill, and `50-min` `c=4` soak; `MemAvailable >= 3.0 GiB` steady-state floor enforced by `memguard` on both Sparks.
4. **Matched Hardware Ruler:** Always record GPU clock (`1,989 MHz` matched baseline vs. `2,200 MHz` unlocked/locked ceiling), power (`W`), temperature (`°C`), `MemAvailable`, and `SwapUsed` on **both** `asus` and `msi`.

---

## 3. Directory Layout (`dsv41-tensorfold-a/`)

```text
local-AI/dsv41-tensorfold-a/
├── PLAN_A.md                      # This authoritative engineering & verification plan
├── README.md                      # Quick orientation, milestone tracker & switcher commands
├── NOTICE                         # Apache-2.0 / MIT / BSD-3-Clause clean-room attributions
├── upstream/                      # Pinned MiaAI v1214 scripts + patches-upstream (0001..0076)
│   ├── Dockerfile                 # Reproducible Zig 0.17.0 + sm_121a AOT build
│   └── patches-upstream/          # Exact pinned Apache-2.0 patch series onto TensorFold @ 83b5b7f1
├── patches-surgical/              # (Milestone A3, if triggered) 0077+ hybrid lossless-spine + stage-b patches
├── splice/                        # (Milestone A3, if triggered) build_tf_surgical_pack.py
├── scripts/
│   ├── a0_foundry_prepare_msi.sh  # msi-only image build, hf-mirror download, zero-redownload Engram pack & CX7 sync
│   ├── launch_tf_tp2.sh           # Non-destructive dual-node launcher (:18402, CPU pinning, clock & EXPERT_TOPP controls)
│   ├── a1_ablation_matrix.py      # 2x2 controlled (EXPERT_TOPP in {1.0, 0.85}) x (clock in {1989, 2200} MHz) benchmark
│   └── a2_run_shootout.py         # Wrapper running M6-4 20-task sweep, 128K/256K needle & M7-4 50m c=4 Oracle soak
├── systemd/
│   ├── dsv41-tf-rank0.service     # User systemd unit for Rank 0 (:18402)
│   └── dsv41-tf-rank1.service     # User systemd unit for Rank 1
├── tests/                         # License firewall, config/shard assertions, and (A3) Z3 + cosine fidelity tests
└── reports/
    ├── A0_prep_report.md
    ├── A1_bringup_ablation_report.md
    ├── A2_shootout_vs_surgical_v3_report.md
    ├── A3_tf_surgical_hybrid_report.md   # (If A3 is triggered)
    ├── A4_final_route_a_report.md
    └── receipts/                         # Compact raw JSON/log telemetry receipts (< 1 MiB git budget)
```

---

## 4. Phased Execution Milestones & Exit Gates (`A0` → `A4`)

> **Execution Discipline:** Execute **one Milestone at a time**, write `reports/A<N>_*_report.md` + compact JSON receipts in `reports/receipts/a<N>/`, and review silicon numbers before advancing to `A<N+1>`.

### Milestone `A0` — `msi` Foundry Build, Zero-Redownload Engram Pack & Safe `asus` Staging
- **Where:** Active build/download/pack on **`msi` ONLY** (`asus` live production service stays **100% untouched and online**; **`0 MB` model traffic over laptop WiFi**).
- **Tasks:**
  1. Pin `ashhart/TensorFold @ 83b5b7f186570f74066f31454b43f499d54a8628` and MiaAI `v1214` patches `0001..0076` inside `dsv41-tensorfold-a/upstream/` with full `NOTICE` attribution and a `pytest` `AGPL-3.0` license firewall check.
  2. Build `dsv41-tensorfold-a:v1214` (`ARM64`, `-Dsm=121`, `Zig 0.17.0`, `tp_mailbox.fatbin`, `libtfgrammar.so`) on `msi` (`nvcr.io/nvidia/pytorch:26.07-py3` or verified CUDA 13.x base).
  3. Download `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` (`199 GiB`, 41 shards) directly on `msi` via `https://hf-mirror.com` (`enP7s7` wired LAN) into `/home/jeff/models/dsv41-tf-exl3-290/`, verifying 100% LFS SHA-256 digests (and optionally archiving to `nas-lan` `/mnt/llamas/DeepSeek-V4.1-Flash-1214/`).
  4. **Zero-Download Engram Packing on `msi`:** Run `tf-dsv41-engram-pack` directly against `msi`'s existing `/home/jeff/models/dsv41-raw/deepseek_1214` (`model-00047-of-00048.safetensors` & `model-00048-of-00048.safetensors`) to produce:
     - `/home/jeff/models/dsv41-tf-engram-r0` (`engram-l{1,14}-r0of2.bin`, `~94.5 GiB`)
     - `/home/jeff/models/dsv41-tf-engram-r1` (`engram-l{1,14}-r1of2.bin`, `~94.5 GiB`)
  5. **Generate AOT Assets for Both Pruning Modes:** Run `generate_assets.sh` (`engram-token-map.bin`, `rope.bin`, `sm_121` Triton AOT cubins) covering **both** `EXPERT_TOPP=""` (unpruned `1.0`) and `EXPERT_TOPP=0.85` so `A1` A/B runs require zero AOT recompilation.
  6. **Safe CX7 Sync to `asus` (Read-Only Impact on Live Service):** Stream only `dsv41-tensorfold-a:v1214` Docker image, `dsv41-tf-engram-r1` (`94.5 GiB`), and `/assets` (`~1 GiB`) over CX7 (`10.1.1.11 → 10.1.1.10`) and configure read-only CX7 NFS/mount of `/home/jeff/models/dsv41-tf-exl3-290` from `msi` to `asus` for boot-time weight upload.
- **Exit Gate (`A0_prep_report.md`):** Identical Docker image `sha256` on `msi` & `asus`; `41/41` EXL3 shard SHA-256 verified; `0 B` Engram re-downloaded; **`asus` free NVMe `>= 280 GiB`**; `asus` active service completely undisturbed (`0.0 MiB` swap delta).

---

### Milestone `A1` — Dual-Node `TP=2` Bring-Up (`:18402`) & `2×2` (`EXPERT_TOPP` × Clock) Controlled Ablation
- **Where:** `msi` (Rank 0 Head + `dsv41-tf-vision` on `:18402`) + `asus` (Rank 1 Worker) during scheduled test window (cleanly pausing `dsv41-surgical-v3` or `qwen4` via `switch_cluster_mode.sh`).
- **Tasks:**
  1. Launch `TensorFold` `TP=2` on `:18402` with `--cpuset-cpus="5-9,15-19"`, dual-HCA RoCEv2 (`rocep1s0f1,roceP2p1s0f1`, GID 3, `TF_TP_ROCE_FAST=1`), `CONTEXT=1048576`, `POOL_TOKENS=1572864` (`1.5M` FP8 MLA KV, `KV_SPLIT=0`), `PARALLEL=4`, `SESSION_SLOTS=1` (multi-slot prefix cache), `DRAFTS=1` (`DSpark`), `COPY_DRAFTER=1`, `COPY_FIRST=1`, and `VISION=1`.
  2. **5-Point Functional & Fidelity Smoke Gate (at `EXPERT_TOPP=""` / `1.0`):**
     - `1214` `<think>` reasoning + `tokenize_prompt` grounding-token parity (`0073`);
     - Parallel DSML tool calls (`2/2` valid JSON) + literal `<parameter name=` in Python/XML code **non-misfire** test;
     - `3/3` `temperature=0` greedy SHA-256 determinism across consecutive runs;
     - `40K`-token multi-turn prefix cache hit rate (`>= 99%` cached, `< 1.0s` warm TTFT);
     - `dsv41-tf-vision` single-image OCR & post-vision `MemAvailable` recovery check (`0074`, `0076`).
  3. **Controlled `2×2` Physics Ablation Matrix (`scripts/a1_ablation_matrix.py`):**
     Measure `c=1, 2, 4` decode (`T=0` & `T=0.7` prose + code), `2K / 8K / 32K / 128K` prefill TTFT, GPU temp/power, `MemAvailable`, and `SwapUsed` across:
     - **Arm 1 (Strict Apples-to-Apples vs. `Surgical V3`):** **`EXPERT_TOPP=1.0` (unpruned) @ `1,989 MHz`**
     - **Arm 2 (Unpruned High-Clock):** **`EXPERT_TOPP=1.0` (unpruned) @ `2,200 MHz`** (`nvidia-smi -lgc 0,2200`, verify `< 78°C` & `0` thermal throttling)
     - **Arm 3 (Pruned Matched-Clock):** `EXPERT_TOPP=0.85` @ `1,989 MHz`
     - **Arm 4 (MiaAI Stock Config):** `EXPERT_TOPP=0.85` @ `2,200 MHz`
- **Exit Gate (`A1_bringup_ablation_report.md`):** `5/5` functional checks PASS; exact attribution of speed gains across `(engine architecture, clock +10.6%, expert pruning 0.85)`; `0.0 MiB` swap growth on both Sparks; `MemAvailable >= 4.0 GiB` post-boot on both nodes.

---

### Milestone `A2` — Head-to-Head Blind Quality & Wall-Clock Shootout vs. `Surgical V3 Golden`
- **Configuration Tested:** Primary candidate is **Unpruned `TensorFold` (`EXPERT_TOPP=1.0`)** at the thermally safe clock validated in `A1` (plus an extra 20-task pass at `EXPERT_TOPP=0.85` to quantify pruning damage on hard tasks).
- **4 Standardized Benchmarks (Identical Prompts, Harnesses & Oracles to `Surgical V3` `M5–M7`):**
  1. **Teacher-Forced `941`-Position `R1` Top-20 Logprob / Top-1 Probe** (if `/v1/completions` / `logprobs` supported; otherwise exact `tools/exact.py` + token-agreement probe against `r1_stage_b_dspark.json.gz`).
  2. **`M6-4` 20-Task Hard Multi-Domain Intelligence & Wall-Clock Battery (`../dsv41-surgical-v3/scripts/m6_topk_intelligence_sweep.py`):**
     - `5` execution-graded hard algorithms, `5` competition math, `4` Chinese systems calculations, `4` parallel/escape/no-misfire DSML tool calls, `2` `8K` 3-needle sum & `33K` beacon tasks.
     - **Reference Bar to Beat (`Surgical V3 Golden`):** **`16 / 20 (80.0%)` in `531.0s`** (`DSML 4/4`, `Long-Ctx 2/2`; `k=8` Deep-Math `5/5`).
  3. **Ultra-Long-Context Ladder (`64K → 128K → 256K` Needle-in-a-Haystack & Multi-Turn Prefix Reuse):**
     - Verify `3/3` exact needle recall up to `256K` tokens (beyond `Surgical V3`'s current `145K` KV pool) with `0.0 MiB` swap growth and `MemAvailable >= 2.5 GiB` trough.
  4. **`M7-4` Continuous `50-Minute` Dual-Node `c=4` Autonomous Agentic Soak (`../dsv41-surgical-v3/scripts/m7_run_golden_soak.py` pointed at `:18402`):**
     - Runs identical `Tracks A/B/C/D` (`W0` strict-typing SWE + latent bugs, `W1` dirty multi-format SQLite ETL quarantine, `W2` HTML PII redaction + PyMuPDF, `W3` bilingual EN/ZH ops forensics) with `15s` dual-node SSH telemetry.
     - **Reference Bar to Beat (`Surgical V3 Golden`):** **`84 / 100` items committed in `50.22 min`**, **`100.0%` Cryptographic Oracle compliance (`0` leaks, `0` violations)**, **`100.000%` (`577/577`) non-truncated DSML tool-call JSON validity**, **`44.24 tok/s` sustained system output incl. sandbox**, **`0.0 MiB` progressive swap growth**, **`0` HTTP/container errors**.

#### Hard Go / No-Go Decision Gate After `A2`
- **GATE PASS (`A2` Unpruned Quality >= `Surgical V3 Golden`):**
  If `EXPERT_TOPP=1.0` achieves **`>= 16/20` on `M6-4`**, **`100.0%` Oracle compliance & `100.0%` DSML validity on `M7-4`** with **higher items completed (`> 84/100`) / faster wall-clock time**, and **`3/3` `256K` needle recall**:
  → **Skip `Milestone A3`** (no spine surgery required) and proceed directly to **`Milestone A4`**!
- **GATE TRIGGER FOR `A3` (`A2` Shows Spine / Drafter Quality Regression):**
  If `EXPERT_TOPP=1.0` scores `< 16/20` on `M6-4` or drops below `100.0%` Oracle / DSML compliance on `M7-4`:
  → Execute **`Milestone A3` (`TensorFold-Surgical` Lossless-Spine Hybrid)** to eliminate the `5b/6b` spine & `4b` drafter quantization error while keeping `TensorFold`'s engine speed!

---

### Milestone `A3` *(Conditional on `A2` Gate)* — `TensorFold-Surgical`: Lossless `1214` Spine + Stage-B Water-Fill Experts on `TensorFold`
- **Goal:** Build the world's first **100% Lossless-Spine (`MXFP8 + BF16 + MXFP4 DSpark`) + Stage-B Water-Fill (`MXFP4 + 3b + 2b`) checkpoint running natively inside `TensorFold` at `TF_TP_WORLD=2` (`EXPERT_TOPP=1.0`)**.
- **Exact Memory Budget per Spark (`TP=2`):**
  - Lossless `1214` `BF16` Embed + `lm_head` + ViT: `1.30 GiB/rank`
  - Lossless `1214` `MXFP8` (`32×32` `E4M3 + UE8M0`) CSA2 attention + shared experts + compressors + indexers: `3.74 GiB/rank`
  - Lossless `1214` `MXFP4 + MXFP8` 3-layer `DSpark` drafter: `3.69 GiB/rank`
  - Stage-B 5-Domain Water-Fill 40L Routed Experts (`1,283` lossless `MXFP4` hot + `8,424` `3.0b MUL1` warm + `5,653` `2.0b MUL1` cold, reusing `../dsv41-surgical-v3/reports/receipts/m5/stage_b_waterfill_plan_receipt.json`): `~90.70 GiB/rank`
  - **Total Resident Weights:** **`~99.43 GiB/rank`** (leaving **`~22.2 GiB/rank`** unified RAM for `1.5M` FP8 KV `2.62 GiB` + whole-round CUDA graphs + OS safety floor!).
- **Tasks (`msi` Foundry First, Then `TP=2`):**
  1. **Splicer (`splice/build_tf_surgical_pack.py` on `msi`):** Assemble the hybrid checkpoint from `msi`'s local `/home/jeff/models/dsv41-raw/deepseek_1214` + `dsv41-stage-b` tensors matching `TensorFold`'s `names.zig` naming contract.
  2. **Engine Patches (`patches-surgical/0077..0080`, `Apache-2.0`):**
     - `0077-hybrid-tp2-format-gate.patch`: Update `cuda_format.zig` & `cuda_weights.zig` to admit mixed `release_dense` (`MXFP8`/`BF16` spine & `DSpark`) + `MUL1`/`MXFP4` routed experts at `TF_TP_WORLD=2` while keeping `L2PF`, `ROUND_GRAPH`, `COPY_DRAFTER`, and `DSpark` active.
     - `0078-mixed-tier-moe-dispatch.patch`: Wire per-expert tier routing (`MXFP4` hot experts → `release_experts.cu` or `NVFP4` decode; `3b/2b MUL1` warm/cold experts → `exl3_experts.cu` / `x3ld_epi.cu` + `pfdense` FP8 `QMMA.16832` prefill) with `0` register spills verified by `cuobjdump -sass`.
  3. **Verification:**
     - Single-GPU `msi` layer fidelity (`cos >= 0.9999`), `compute-sanitizer` (`memcheck/racecheck/synccheck` `0` errors), and `Z3` layout/alignment proofs.
     - Re-run `A2`'s full 20-task hard battery + `50-minute` `c=4` Oracle soak across `msi + asus` to prove **`Surgical V3` lossless-spine quality + `TensorFold` `2×` speed & `1M` context**.
- **Exit Gate (`A3_tf_surgical_hybrid_report.md`):** `0` spills, `0` sanitizer errors, `M6-4` accuracy `>= Surgical V3 Golden` (`>= 16/20`), `100.0%` `M7-4` Oracle & DSML compliance, and `>= 1.7×` wall-clock speedup over `Surgical V3 Golden`.

---

### Milestone `A4` — 3-Way `systemd` Cluster Mode Switcher & Frozen Route-A Baseline for Route-B Comparison
- **Tasks:**
  1. Author clean user `systemd` units (`dsv41-tf-rank0.service`, `dsv41-tf-rank1.service`) and extend the cluster switcher (`{qwen4 | dsv41-v3 | dsv41-tf | status}`) so Jeff can switch cleanly in 1 command between:
     - **`qwen4`** (`1× Spark` `Qwen4-V2.31 Golden` on `:18301`, `msi` idle)
     - **`dsv41-v3`** (`2× Spark` `Surgical V3-DSV41 Golden` on `:18401`)
     - **`dsv41-tf`** (`2× Spark` Route-A Winning `TensorFold` Build on `:18402`)
  2. Live-test full circular transitions (`dsv41-v3 → dsv41-tf → qwen4 → dsv41-v3`), verifying `0` orphan containers (`dsv41-tf-vision` included), `0` leaked GPU memory, and `0.0 MiB` swap drift.
  3. Write `reports/A4_final_route_a_report.md` freezing Route A's complete scorecard (accuracy, 50-min `c=4` soak throughput, TTFT `2K..256K`, `MemAvailable`, thermals, and maintenance complexity) as the target benchmark for **Route B (`Surgical V3.1`: `vLLM 0.35 + sparknet one-shot RoCE + fused SM121 kernels + CopyDrafter + FP8 QMMA prefill`)**.

---

## 5. Final Daily-Driver Selection Matrix (Route A vs. Route B)

Once both **Route A** and **Route B** complete, we pick our permanent daily working horse strictly on measured silicon receipts:

| Selection Criterion | Weight / Rule | Measured Proof Required |
|---|---|---|
| **1. Multi-Turn Agentic & Reasoning Accuracy** | **Hard Veto Gate** | `M6-4` 20-task score (`coding`, `math`, `zh_tech`, `dsml`) + `M7-4` Cryptographic Oracle compliance (`100.0%` required) & DSML JSON validity (`100.0%` required) |
| **2. End-to-End Task Stopwatch Wall-Clock** | **Primary Speed Metric** | Total minutes to complete the 20-task hard battery + total items committed in the `50-min` `c=4` 4-track SWE/ETL/PDF/Forensics soak |
| **3. Context Horizon & Multimodal Workflow** | **Daily UX Factor** | Verified `128K–1M` context usability, disk-backed cross-session prefix caching, and multi-image / video latency |
| **4. Thermal / Unified-RAM Stability & Maintainability** | **Operations Gate** | `0.0 MiB` swap growth, `>= 3.0 GiB` free RAM margin, `< 78°C` sustained thermals, 1-command `systemd` switching, and patch maintenance surface |
