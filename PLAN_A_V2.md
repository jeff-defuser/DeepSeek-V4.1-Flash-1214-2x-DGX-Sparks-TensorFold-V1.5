# Route A Master Plan v2.0 — Direct `TensorFold-Surgical`: Lossless-Spine Hybrid (`MXFP8/BF16` + `MXFP4/3b/2b` Water-Fill) on Native Zig `TensorFold` (`2× NVIDIA DGX Spark`)

- **Document Version:** `v2.0` (`2026-12-16` — supersedes [`PLAN_A.md`](PLAN_A.md) `v1.0`, skipping `A0–A2` stock `2.92 bpw` evaluation and starting directly at **`TensorFold-Surgical`**)
- **Project Root:** `dsv41-tensorfold-a/` (sibling to `dsv41-surgical-v3/` inside `local-AI`)
- **Target Model:** [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (`rev: 1589ebaad349c28fa53ee02584ff0b48c1728522`, MIT)
- **Upstream Engine Base:** [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) (`83b5b7f186570f74066f31454b43f499d54a8628`, Zig `0.17.0`, `Apache-2.0`) + [`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) (`zig/patches-upstream/0001..0076`, `Apache-2.0`)
- **Reference Baseline to Beat:** **`Surgical V3-DSV41 Golden`** (`dsv41-surgical-v3:golden`, `asus:18401`, certified in [`../dsv41-surgical-v3/reports/M7_golden_certification_report.md`](../dsv41-surgical-v3/reports/M7_golden_certification_report.md))
- **Project License:** **Apache License 2.0** (100% clean-room free of `AGPL-3.0`)

---

## 1. Mission, Strategic Pivot (`v2.0`) & Reference Baseline

### Why `v2.0` Skips `v1.0` Phases `A0–A2` and Builds `TensorFold-Surgical` Directly

Plan A `v1.0` proposed downloading `199 GiB` of MiaAI's quantized-spine `2.92 bpw` EXL3 checkpoint (`5.0 bpw` MLA attention & shared experts, `6.0 bpw` `lm_head` & sparse indexers, `4.0 bpw` 3-layer `DSpark` drafter) and spending 1–2 days benchmarking it before deciding whether to build a lossless-spine hybrid.

Under **Plan A `v2.0`**, we skip `A0–A2` completely and go straight to **`TensorFold-Surgical`**:

1. **Zero Quality Shortcuts:** Keep **100% of the non-routed `1214` backbone spine (`MXFP8` `32×32` `E4M3+UE8M0` + `BF16/F32`), `BF16` `lm_head` & Vision tower, lossless 3-layer `DSpark` (`MXFP4 + MXFP8`), and NVMe `FP8` Engram tables byte-identical to upstream `deepseek-ai/DeepSeek-V4.1-Flash-1214`**, paired with our certified **Stage-B 5-Domain Water-Fill routed experts (`1,283` lossless `MXFP4` Hot + `8,424` `3.0b MUL1` Warm + `5,653` `2.0b MUL1` Cold)** and **`EXPERT_TOPP = 1.0`** (`num_experts_per_tok = 6`, optional `8`, zero runtime expert dropping).
2. **Zero Model Weight Downloads (`0 B` from Hugging Face):** Every raw ingredient for `TensorFold-Surgical` is **already verified present locally on `msi`** (`/home/jeff/models/dsv41-raw/`). We avoid downloading `199 GiB` of throwaway weights altogether.
3. **Keep All 5 Pure Systems & Kernel Wins from `TensorFold` + MiaAI `0001..0076`:**
   - **One-Shot GPU RDMA Mailbox (`tp_mailbox.fatbin` / `TF_TP_ROCE_FAST=1`) + `KV_SPLIT=0` Replicated MLA KV:** Eliminates `Surgical V3`'s `94` NCCL Ring calls/step (`88` `AllReduce` + `6` `AllGather` = `11.87 ms/step` in [`../dsv41-surgical-v3/reports/receipts/m6/m6_1_xray_m6_cupti.json`](../dsv41-surgical-v3/reports/receipts/m6/m6_1_xray_m6_cupti.json) → `~1.5–2.0 ms/step`).
   - **Zero-Python Whole-Round CUDA Graph (`ROUND_GRAPH=1`) & Deep Kernel Fusion:** Captures 40L Target + 3L lossless `DSpark` + graphed 2-rank full-vocab `FP8` Markov-Gumbel (`0047`, `0070`) in a single round graph, eliminating `Surgical V3`'s `17.23 ms/step` PyTorch SM80 WMMA BF16 fallback GEMMs and `3.37 ms/step` Breakable-CG dispatch gaps.
   - **GB10 24 MiB L2 Cache Pacer (`L2PF=1`, `0022/0030/0031/0053`):** Prefetches upcoming `O / F / X / HEAD` weights at `150 GB/s` on a side stream while marking transient activation writes `L2::evict_first`.
   - **Zero-Cost `CopyDrafter` (`COPY_FIRST=1`, `0071`) + OpenAI `prediction` (`0072`) + `W=3 → J=2` Draft Compaction (`0058`):** Skips `DSpark` completely on priced suffix copy hits and trims low-survival tail draft rows before 40L verification at `c >= 3`.
   - **Native `sm_121` `FP8 QMMA.16832` Prefill (`0026`, `0032`) + `1.5M`-Token Shared FP8 KV Pool (`1M` Single-Stream Context) + 50-Image / Video Sidecar (`0074`, `0076`):** Targets **`~2,700–3,000 tok/s`** prefill (vs. `Surgical V3`'s `1,171.2 tok/s` `32K` prefill) and `1M` usable context (vs. `145K` KV horizon).

### Certified `Surgical V3-DSV41 Golden` Bar to Beat (`asus:18401`)

| Benchmark / Certification Metric | `Surgical V3-DSV41 Golden` Measured Receipt | `TensorFold-Surgical` (`v2.0`) Target |
|---|---:|---:|
| **`R1` Teacher-Forced `941`-Pos KL / Top-1** | `Stage-B` lossless spine + Water-Fill (`NVFP4/3b/2b`) | **`KL <= 0.0055 nats`**, **`Top-1 >= 98.5%`** |
| **`M6-4` 20-Task Hard Intelligence Battery** | **`16 / 20 (80.0%)` in `531.0s`** (`DSML 4/4`, `Long-Ctx 2/2`; `k=8` math `5/5`) | **`>= 16 / 20`** in **`<= 310s`** (`>= 1.7–2.2×` faster wall-clock) |
| **`32K` Prefill Throughput (`2K–256K`)** | `1,171.2 tok/s` (`32K`), `145K` KV ceiling | **`>= 2,500–3,000 tok/s`**, `3/3` needle recall to **`256K`** (`1M` max) |
| **`M7-4` `50-Min` `c=4` 4-Track Oracle Soak** | **`84 / 100`** items in `50.22 min` (`44.24 tok/s` incl. sandbox), **`100.0%`** Oracle, **`577/577` (`100.000%`)** non-truncated DSML | **`> 84 / 100`** items, **`100.0%`** Oracle compliance, **`100.0%`** non-truncated DSML validity |
| **Unified RAM / Swap / Reliability** | `0.0 MiB` progressive swap growth, `0` errors/crashes | **`0.0 MiB`** progressive swap growth, **`>= 4.0 GiB`** post-boot `MemAvailable`, **`0`** errors |

---

## 2. Pre-Verified Local Asset Ledger (`0 B` Weight Download) & Cluster Operational Architecture

### 2.1 Zero-Download Local Ingredient Ledger on `msi` (`1,772 GiB` Free NVMe, Verified `2026-12-16`)

All four raw sources for `TensorFold-Surgical` are already verified on `msi` (`/home/jeff/models/dsv41-raw/`), requiring **`0 Bytes` of Hugging Face weight downloads**:

| Ingredient | Verified Local Path on `msi` | Size | Contents & Role in `TensorFold-Surgical` |
|---|---|---:|---|
| **1. Upstream `1214` Top/Tail, `DSpark` & `Engram`** | `/home/jeff/models/dsv41-raw/deepseek_1214/` | `200 GiB` | • Shards `01, 02, 43`: 100% lossless `1214` `BF16` (`embed_tokens`, `norm`, `lm_head`, ViT vision tower)<br>• Shards `44, 45, 46`: 100% lossless `1214` 3-layer `DSpark` (`mtp.0..2` `MXFP8` CSA2/shared + `128` `MXFP4` experts/L + `BF16` `main_proj`, `markov.w1/w2`, `confidence`)<br>• Shards `47, 48` (`101,535,150,936 B` & `101,537,926,640 B`): exact upstream `FP8 + UE8M0` Engram (`L1, L14`) for `tf-dsv41-engram-pack` |
| **2. Unsharded Lossless Spine + `3.0b MUL1` Experts** | `/home/jeff/models/dsv41-raw/diffbot_exl3_3bpw/` *(MIT)* | `198 GiB` | Shards `03..42` contain:<br>• **100% byte-identical upstream `1214` non-routed 40L backbone spine** (`MXFP8` `32×32` `E4M3+UE8M0` CSA2 `wq_a, wq_b, wkv, wo_a, wo_b`, compressors `comp_wkv, comp_wgate`, indexers `ix_wk, ix_wq_b`, `engram.wkv`, `shared_experts.w1/w2/w3`, plus `BF16/F32` gates, norms, mHC)<br>• **Unsharded ExLlamaV3 `3.0b MUL1` (`k2=6`: `.trellis`, `.suh`, `.svh`, `.mul1`)** for all **`8,424` Warm experts** (plus LDLQ-calibrated `.suh`/`.svh` for the `5,653` Cold experts) |
| **3. Unsharded Lossless `MXFP4` Hot Experts** | `/home/jeff/models/dsv41-raw/hot_mxfp4_cache/` | `23 GiB` | `layer_00..39_hot_mxfp4.npz`: 100% unsharded upstream `1214` `MXFP4` (`E2M1` `.weight` + `1×32 UE8M0` `.scale`) for all **`1,283` Hot experts** from [`../dsv41-surgical-v3/reports/receipts/m5/stage_b_waterfill_plan_receipt.json`](../dsv41-surgical-v3/reports/receipts/m5/stage_b_waterfill_plan_receipt.json) (`43.37%` aggregate router mass; `54.48%` math mass) |
| **4. Cold `2.0b MUL1` (`k2=4`) Experts** | Built on `msi` GPU via [`../dsv41-surgical-v3/kernels/viterbi_mul1_2b_sm121.cu`](../dsv41-surgical-v3/kernels/viterbi_mul1_2b_sm121.cu) | *(computed in-place)* | Quantizes the **`5,653` Cold tail experts** (`5.00%` router mass) from `diffbot_exl3_3bpw` directly into standard ExLlamaV3 `.trellis` (`[N/16, K/16, 32]` `int16`, `k2=4`), preserving calibrated `.suh`/`.svh` (`fp16`) + `.mul1` marker |

### 2.2 Exact Per-Rank Unified Memory Budget (`TF_TP_WORLD = 2`, `121.63 GiB/Spark`)

| Resident Allocation (`TP=2` per Spark) | Precision / Format | Size / Rank |
|---|---|---:|
| **Embed + `norm` + `lm_head`** (`[64640, 5120]`/rank) | Lossless `1214` `BF16` | `1.30 GiB` |
| **40L Non-Routed Backbone Spine** (CSA2, compressors, indexers, `engram.wkv`, shared experts, routers, mHC) | Lossless `1214` `MXFP8` (`32×32`) + `BF16/F32` | `3.74 GiB` |
| **3-Layer `DSpark` MTP Drafter** (`mtp.0..2` + `128` experts/L + `FP8` Markov `W2` `0070`) | Lossless `1214` `MXFP8` + `MXFP4` + `BF16` | `3.71 GiB` |
| **40L Stage-B Water-Fill Routed Experts** (`1,283` `MXFP4` + `8,424` `3.0b MUL1` + `5,653` `2.0b MUL1`) | Mixed `MXFP4` (`4.25b`) + `MUL1` (`k2 ∈ {6, 4}`) | `90.70 GiB` |
| **Total Resident Device Weights** | **100% Lossless Spine + Stage-B Experts** | **`99.45 GiB`** |
| **Shared FP8 MLA KV Pool (`POOL_TOKENS=1572864`, `1.5M` tok, `KV_SPLIT=0`)** | `fp8_bf16` (`1,790 B/tok`) | `2.62 GiB` |
| **Whole-Round CUDA Graphs + Scratch + Pinned Engram Cache + OS/Sidecar** (`dsv41-tf-vision` on `msi`) | Runtime overhead | `~11.5–13.5 GiB` |
| **Expected Steady-State Free `MemAvailable` / Spark** | **`0.0 MiB` swap iron law** | **`~6.0–8.0 GiB`** |

*(Engram `L1` + `L14` tables remain 100% on local internal NVMe at `94.5 GiB/rank` via `io_uring` + `O_DIRECT`, costing `0.0 GiB` static VRAM.)*

### 2.3 Zero-`sudo`, Zero-NFS `asus` Storage & Consistent Endpoint Topology

Verification of `v1.0` against live `asus` and `msi` uncovered four operational traps that `v2.0` eliminates completely:
- Interactive `sudo` is required on both Sparks, and `nfs-kernel-server` (`exportfs`) is not installed on `msi` — so CX7 NFS mounting and `sudo nvidia-smi -lgc` cannot run unattended.
- `v1.0` omitted `~188 GiB` of `asus` NVMe writes (`~25 GiB` Docker image + `99.5 GiB` default `TF_DSV41_PREPARED_WRITE=1` cache + up to `64 GiB` `SESSION_DISK_GIB`).
- `v1.0` reversed Rank 0 onto `msi` (`100.112.83.73`), breaking single-host client consistency with `asus` (`100.73.4.119`).
- `v1.0` used distinct container names `dsv41-tf-rank0` / `dsv41-tf-rank1`, whereas [`../dsv41-surgical-v3/scripts/m7_run_golden_soak.py`](../dsv41-surgical-v3/scripts/m7_run_golden_soak.py) probes both ranks using a single `--container` name.

**Mandatory `v2.0` Operational Rules:**
1. **Reclaim `~128 GiB` of Retired Space on `asus` (`387 → ~515 GiB` free):**
   - Remove retired `/home/jeff/models/dsv41-stage-a-rank0` (`~100 GiB` of Stage-A shards `03..42`, already cold-archived on `nas-lan` at `/mnt/llamas/DeepSeek-V4.1-Flash-1214/packs/stage-a-rank0`; `dsv41-stage-b-rank0`'s hardlinked `nlink=2` `engram/` and 7 spine files remain 100% intact and verified before/after).
   - Prune superseded Docker tags `dsv41-surgical-v3:m5` and `:m6` (`~28 GiB`), keeping **`dsv41-surgical-v3:golden`** and **`qwen4-surgical-v2.31:golden`** 100% untouched.
2. **Pre-Built Rank-0 Prepared Images (`0` `sudo`, `0` NFS, `~18s` Cold Boot):**
   - Pre-build `TF_DSV41_PREPARED` Rank-0 (`~99.45 GiB`) and Rank-1 (`~99.45 GiB`) layer-image directories on `msi`, and add a lightweight manifest-digest `TF_DSV41_PREPARED_ONLY=1` boot mode in `prepared.zig` (`TF_DSV41_PREPARED_WRITE=0`).
   - Stream **only** `dsv41-tf-surgical:v2` (`~25 GiB`), `dsv41-tf-engram-r0` (`94.5 GiB`), `dsv41-tf-prepared-r0` (`~99.45 GiB`), and `/assets` (`~1 GiB`) to `asus` over dual-rail CX7 (`10.1.1.11 → 10.1.1.10`), and cap `SESSION_DISK_GIB=16`.
   - **Result:** `asus` never stores the `199 GiB` unsharded pack, retains **`>= 275 GiB` free NVMe**, boots in **`~18s`**, and requires **`0` `sudo` / `0` NFS**.
3. **Keep Rank 0 (`:18402`) on `asus` (`100.73.4.119:18402`) with `VISION_ON_WORKER=1` on `msi`:**
   - All three production engines (`Qwen4 :18301`, `Surgical V3 :18401`, `TensorFold-Surgical :18402`) serve on the exact same `asus` IP (`192.168.1.254` / `100.73.4.119`), while `dsv41-tf-vision` runs on `msi` (`10.1.1.11`) over CX7 so vision memory never crowds `asus`.
4. **Unified Container Naming & Matched Clocks:**
   - Run container **`dsv41-tf`** on **both** `asus` and `msi` (plus `dsv41-tf-vision` on `msi`) so `m7_run_golden_soak.py --container dsv41-tf` works unmodified.
   - Run under default unlocked GB10 DVFS clocks (identical to `Surgical V3 Golden`, zero `sudo nvidia-smi -lgc`), continuously logging live `clocks.current.graphics`, power (`W`), temperature (`°C`), `MemAvailable`, and `SwapUsed` on both nodes.

### 2.4 Clean-Room `Apache-2.0` License Firewall (`0` `AGPL-3.0`)

Every dependency in `dsv41-tensorfold-a/NOTICE` is strictly permissive (`Apache-2.0`, `MIT`, or `BSD-3-Clause`; **zero `AGPL-3.0`**):
- `ashhart/TensorFold` @ `83b5b7f186570f74066f31454b43f499d54a8628` (`Apache-2.0`)
- `MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` (`patches-upstream/0001..0076`) & `DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks` vision sidecar (`Apache-2.0`)
- `jayleaton/deepseek-v41-tensorfold-spark` Triton AOT & RoPE build tools (`Apache-2.0`)
- `hecisaza` claims (`Apache-2.0`), `mlc-ai/xgrammar` `v0.2.8` (`Apache-2.0`)
- `deepseek-ai/DeepSeek-V4.1-Flash-1214` weights & reference vision/encoding (`MIT`), `turboderp-org/exllamav3` `MUL1` format (`MIT`), `diffbot/DeepSeek-V4.1-Flash-1214-EXL3-3bpw-2x-RTX-PRO-6000` weights (`MIT`)
- `libjpeg-turbo` (`BSD-3-Clause`/`IJG`), `libwebp` (`BSD-3-Clause`), and NVIDIA PyTorch base container.

---

## 3. Deep Zig + CUDA Architecture of `TensorFold-Surgical` (`patches-surgical/0077..0080`)

### Core Architectural Decision: Extend the Battle-Tested `.exl3` Call Graph Per-Organ (Do NOT Activate `.release_fp8` Mode)

Source audit of `TensorFold @ 83b5b7f1` (`cuda_format.zig:12-72`) proved why switching `Config.format` to `.release_fp8` is the wrong path: `.release_fp8` enforces `release_world = 4`, carries an open preview gate (`"FP32 compressor and mHC arms and teacher-forced comparison are open"`), and explicitly **forbids** `L2PF`, `PF_DENSE`, `X3LD_EPI`, `ROUTER_GROUP_ROT`, `EX_STACKS`, `FORMS_INPLACE`, and `R1` (plus MiaAI's `0001..0076` optimizations only wire into the `.exl3` execution graph).

Instead, we keep the `.exl3` execution graph (`ROUND_GRAPH=1`, `L2PF=1`, `KV_SPLIT=0`, `R1=1`, `MHC_DEFER=1`, `COPY_FIRST=1`, `MARKOV_FP8=1`, `SESSION_SLOTS=1`, `VISION=1`) active and dispatch **per-projection / per-expert by stored tensor form**, always loading `k.loadRelease(ctx)` alongside EXL3 kernels on `sm_121a`.

### Verified `TP=2` Partition Alignment Invariant (`partition.zig` & `release_shard.zig`)

At `TF_TP_WORLD = 2`, every `DeepSeek-V4.1-Flash-1214` sharded dimension is an exact multiple of **`128`** — and therefore simultaneously an exact multiple of `64` (`release_shard.expert_unit`) and `32` (`MXFP8`/`MXFP4` block size):
- `expert_width = 2304` → `1152 / rank` (`9 × 128`, `18 × 64`, `36 × 32`)
- `o_groups = 8` → `4 groups / rank` (`2048` cols = `16 × 128`, `64 × 32`)
- `wq_b = 6144` → `3072 / rank` (`24 × 128`, `96 × 32`)
- `vocab = 129280` → `64640 / rank` (`505 × 128`, `2020 × 32`)

Thus `.exl3` (`128`-col tiles) and `.fp8_block`/`.mxfp4` (`32`/`64`-col MMA tiles) share **100% identical `TP=2` cut boundaries** (formally proved by `Z3` in Milestone `S0`).

### Exact 4-Patch Series (`patches-surgical/0077..0080`, `Apache-2.0`)

1. **`0077-hybrid-surgical-plan-and-prepared.patch`** (`plan.zig`, `plan_release.zig`, `stage_release.zig`, `cuda_weights.zig`, `gate_forward.zig`, `prepared.zig`, `kernels.zig`):
   - Always invoke `k.loadRelease(ctx)` on `sm_121a` so `tf_dsv41_rel_v1` (`release_proj.cu`, `release_glue.cu`, `release_experts.cu`) is available alongside EXL3 kernels at `TF_TP_WORLD=2`.
   - Allow `plan.zig` to plan any non-routed `GroupPlan` (`attn.*`, `compressor.*`, `indexer.*`, `engram.wkv`, `shared_experts.*`, `head`, `dspark.main_proj`) as `.fp8_block` (`E4M3` `.weight` + `32×32 UE8M0` `.scale`) or `.bf16` whenever `.trellis` is absent, recording each prefix in `block.Widths.release` (`cuda_weights.zig:150` already skips EXL3 width admission for non-`.exl3` groups).
   - Extend `LayerPlan.experts` (40 backbone layers) to admit mixed per-expert tiers (`tier[L][e] ∈ {MXFP4, MUL1_3B (k2=6), MUL1_2B (k2=4)}`): upload a contiguous device `MXFP4` hot-expert bank (`w1/w3/w2` `.w` + `.s` + `hot_slot_of[384]`) alongside the `MUL1` (`k2 ∈ {4, 6}`) trellis & Hadamard banks, while keeping `shared_experts.{w1,w2,w3}` as lossless `.fp8_block` (`slots = topk = 6`, no lossy `MUL1` slot `384`).
   - Add `TF_DSV41_PREPARED_ONLY=1` manifest-digest fast boot in `prepared.zig` so `asus` boots directly from pre-built Rank-0 `.bin` layer images without needing the `199 GiB` unsharded pack.

2. **`0078-lossless-mxfp8-bf16-spine-rms-l2pf.patch`** (`block.zig`, `block_prefill.zig`, `block_moe.zig`, `release_dense.zig`, `kernels_release.zig`, `block_prefetch.zig`, `release_proj.cu`):
   - Switch `Emitter.fusedNorm` (`block.zig:335`), `Emitter.upstream` (`block.zig:386`), `Seg.matmul` (`block_prefill.zig:131`), and `dspark_emit` (`dspark_emit.zig:93`) from checking `e.o.format == .release_fp8` to checking **`e.w.release.get(w) != null`** per projection.
   - Wire `norm != null` (`r1` `RMS_FOLD`) in `release_dense.fused` directly to `tf_dsv41_rel_rms_actq` (already compiled in `release_glue.cu` / `kernels_release.zig:116`) instead of returning `error.ReleaseRefusesR1`.
   - Skip `kit_logits` whenever `e.w.release.contains("head")` (`BF16` `lm_head` keeps exact FP32 logits without EXL3 BF16 kit rounding).
   - Update `block_prefetch.zig` (`L2PF`) so `O / F / X / HEAD` prefetch emits device byte spans for `.w` / `.s` buffers of `Widths.release` projections instead of bailing out or querying `.lanes`.
   - **Mandatory `M6-1` Physics Check:** Cold-L2 (`64 MiB` flush) microbenchmark `tf_dsv41_rel_fp8` (`16×64` decode / `128×256` prompt) on `msi`; if skinny `M=1..16` decode bandwidth is `< 165 GB/s` (recall `M6-1` where `humming` beat `sm120` `60 → 166 GB/s`), implement a zero-spill warp-specialized `sm_121a` `MXFP8` GEMV inside `release_proj.cu`.

3. **`0079-mixed-tier-moe-decode-and-qmma-prefill.patch`** (`block_moe.zig`, `block_prefill_moe.zig`, `x3ld_epi.cu` / `release_experts.cu` / `gm2pf.zig`):
   - **Router (`tf_dsv41_router_gemv_v2.route`):** Always `EXPERT_TOPP = null` (`1.0`, zero expert pruning; optional runtime `top_k = 8` override) and `kit = false` (exact FP32 router weights).
   - **Decode & Speculative Verify (`M = 1..24`, 100% `ROUND_GRAPH`-capturable, `0` host sync):**
     - Partition active `(row, slot)` picks strictly on GPU: `MUL1` picks (`k2 ∈ {4, 6}`, natively handled per-expert by `x3ld_epi.cu` + `0061` paired `rot_in` via `k2_g/k2_u/k2_d[e]`) execute `W3A16/W2A16`; `MXFP4` hot picks (`hot_slot_of[e] >= 0`) execute zero-spill `sm_121a` `MXFP4` (`tf_dsv41_rel_{gateup,down}` / `W4A16` with `swiglu_limit = 10.0`); and lossless `MXFP8` `shared_experts.0` runs `w1/w3 → tf_dsv41_rel_swiglu_actq → w2`, accumulating deterministically in FP32 into `L.moe`.
   - **Prefill (`M > 16..4096`):**
     - `MUL1` warm/cold experts (`k2 ∈ {4, 6}`) run MiaAI's `0026/0032` `FP8 QMMA.16832` (`gm2pf` / `x3gm v2`), `MXFP4` hot experts run `tf_dsv41_rel_{gateup,down}_prompt` (`64×64` staged block-scaled MMA), and `MXFP8` shared expert runs `tf_dsv41_rel_fp8_prompt` (`128×256`).

4. **`0080-lossless-dspark-round-graph.patch`** (`dspark_emit.zig`, `round_graph.zig`, `block_moe.zig`):
   - Run 3-layer lossless `DSpark` (`L = 40..42`, `mtp.0..2`: `MXFP8` CSA2/dense + `128` lossless `MXFP4` experts/layer `topk=3` + `BF16` `main_proj`) inside `ROUND_GRAPH=1`, preserving MiaAI's graphed 2-rank full-vocab `FP8` Markov-Gumbel (`0047`, `0070`), `W=3 → J=2` draft compaction (`0058`), and zero-cost `CopyDrafter` (`COPY_FIRST=1`, `0071`, `PREDICTION=1`, `0072`).

---

## 4. Directory Layout (`dsv41-tensorfold-a/`)

```text
local-AI/dsv41-tensorfold-a/
├── PLAN_A_V2.md                         # This authoritative v2.0 Master Plan (TensorFold-Surgical)
├── PLAN_A.md                            # Archived v1.0 plan (superseded by PLAN_A_V2.md)
├── README.md                            # Quick orientation, S0–S4 tracker & 3-way switcher commands
├── NOTICE                               # Clean-room Apache-2.0 / MIT / BSD-3-Clause attributions
├── upstream/                            # Pinned MiaAI v1214 Dockerfile + patches-upstream/0001..0076
│   ├── Dockerfile                       # Reproducible Zig 0.17.0 + sm_121a AOT build (+ patches-surgical)
│   └── patches-upstream/                # Pinned Apache-2.0 patch series onto TensorFold @ 83b5b7f1
├── patches-surgical/                    # Clean-room Apache-2.0 hybrid patches (0077..0080)
│   ├── 0077-hybrid-surgical-plan-and-prepared.patch
│   ├── 0078-lossless-mxfp8-bf16-spine-rms-l2pf.patch
│   ├── 0079-mixed-tier-moe-decode-and-qmma-prefill.patch
│   └── 0080-lossless-dspark-round-graph.patch
├── splice/
│   └── build_tf_surgical_pack.py        # Zero-download msi splicer (1214 spine/DSpark + Stage-B MXFP4/3b/2b)
├── scripts/
│   ├── s0_foundry_splice_msi.sh         # msi-only base build, zero-download pack splice & Engram pack
│   ├── s1_verify_and_microbench_msi.py  # 0-spill PTXAS, compute-sanitizer, 64 MiB cold-L2 & 2L+DSpark cos check
│   ├── launch_tf_tp2.sh                 # Non-destructive TP=2 launcher (asus:18402, dsv41-tf, VISION_ON_WORKER=1)
│   └── s3_run_shootout.py               # R1 KL, M6-4 20-task, 64K–256K needle & M7-4 50m soak + tensorfold:* metrics
├── systemd/
│   ├── dsv41-tf-rank0.service           # User systemd unit for asus (Rank 0 Head on :18402)
│   └── dsv41-tf-rank1.service           # User systemd unit for msi (Rank 1 Worker + dsv41-tf-vision)
├── tests/                               # AGPL-3.0 license firewall & consolidated Z3 formal proofs
└── reports/
    ├── S0_splice_and_z3_report.md
    ├── S1_kernels_and_single_gpu_report.md
    ├── S2_tp2_bringup_report.md
    ├── S3_shootout_vs_surgical_v3_report.md
    ├── S4_golden_certification_report.md
    └── receipts/                        # Compact raw JSON/log telemetry receipts (< 1 MiB git budget)
```

---

## 5. Phased Execution Milestones & Hard Exit Gates (`S0` → `S4`)

> **Execution Discipline:** Execute **one Milestone at a time**, write `reports/S<N>_*_report.md` + compact JSON receipts in `reports/receipts/s<N>/`, and stop for silicon review before advancing to `S<N+1>`.

### Milestone `S0` — Clean-Room Scaffolding, Zero-Download Hybrid Pack Splice, Engram Pack & `Z3` Proofs (`msi` Foundry Only)
- **Where:** **`msi` ONLY** (`asus` live `dsv41-surgical-v3:golden` service stays **100% untouched and online**; **`0 B` Hugging Face weight downloads**; **`0 MB` over laptop WiFi**).
- **Tasks:**
  1. Pin `ashhart/TensorFold @ 83b5b7f186570f74066f31454b43f499d54a8628` and MiaAI `v1214` `patches-upstream/0001..0076` inside `dsv41-tensorfold-a/upstream/`, author complete `dsv41-tensorfold-a/NOTICE`, and pass `pytest` `AGPL-3.0` license firewall check.
  2. Build base `TensorFold` toolchain image on `msi` (`Zig 0.17.0`, `sm_121a`, `tf-dsv41-engram-pack`, `tf-dsv41-token-map`).
  3. **Zero-Download Hybrid Pack Splicer (`splice/build_tf_surgical_pack.py` on `msi`):** Assemble `4,096 B`-aligned `/home/jeff/models/dsv41-tf-surgical/` strictly from local `deepseek_1214` (`01, 02, 43..46`) + `diffbot_exl3_3bpw` (`03..42` lossless `MXFP8/BF16` spine & `8,424` `3.0b MUL1` warm experts) + `hot_mxfp4_cache` (`1,283` lossless `MXFP4` hot experts) + GPU Viterbi `2.0b MUL1` (`5,653` cold experts via `viterbi_mul1_2b_sm121.cu`), governed by `stage_b_waterfill_plan_receipt.json` (plus `surgical_tiers.json` manifest).
  4. **Zero-Download Engram Packing on `msi`:** Run `tf-dsv41-engram-pack` directly on `/home/jeff/models/dsv41-raw/deepseek_1214` (`shards 47 & 48`) to produce:
     - `/home/jeff/models/dsv41-tf-engram-r0` (`engram-l{1,14}-r0of2.bin`, `~94.5 GiB`)
     - `/home/jeff/models/dsv41-tf-engram-r1` (`engram-l{1,14}-r1of2.bin`, `~94.5 GiB`)
  5. **Consolidated `Z3` Layout & Budget Proofs (`tests/test_s0_z3_hybrid_layout.py`):** Formally prove `TP=2` `128`-col / `64`-col / `32`-col partition equivalence across all `1214` tensor shapes, `4,096 B` alignment, exact `15,360`-expert tier bijection (`1,283 + 8,424 + 5,653 = 15,360`), and `<= 99.5 GiB/rank` device weight budget.
- **Exit Gate (`S0_splice_and_z3_report.md`):** `0 B` HF weight downloads; `100%` tensor coverage & SHA-256 manifest verification on `dsv41-tf-surgical/`; both `r0`/`r1` Engram packs verified; `Z3` + license firewall `pytest` `100%` PASS; `asus` completely untouched.

---

### Milestone `S1` — `TensorFold-Surgical` Zig/CUDA Patches (`0077..0080`), Single-GPU Verification & Pre-Built Rank Caches (`msi` Only)
- **Where:** **`msi` ONLY** (`asus` remains **100% untouched**).
- **Tasks:**
  1. Author `patches-surgical/0077..0080` (`Apache-2.0`) and build **`dsv41-tf-surgical:v2`** on `msi` with `-Dsm=121`, verifying `zig build test` green across all unit & contract tests.
  2. **Build-Time `0`-Spill & Sanitizer Gate (`scripts/s1_verify_and_microbench_msi.py`):**
     - Assert **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** (`ptxas -v` / `cuobjdump -sass`) on every new/modified `.cu` kernel (`release_proj.cu`, `release_experts.cu`, `x3ld_epi.cu`).
     - Run `compute-sanitizer --tool memcheck / racecheck / synccheck` (`0` errors, `0` hazards).
  3. **`64 MiB` Cold-L2 Kernel Microbenchmarks on `msi`:**
     - Measure `MXFP8` spine GEMV (`M = 1, 4, 6, 16`) and prompt GEMM (`M = 512, 2048`): require **`>= 165 GB/s`** skinny decode bandwidth (tune `release_proj.cu` if below bar!).
     - Measure mixed-tier MoE (`MXFP4 + 3b + 2b`) decode (`M = 1..24`) and prefill (`M = 1024`) latencies vs. `Surgical V3` (`moe_hybrid_sm121.cu` & `moe_prefill_sm121.cu`).
  4. **Single-GPU `2-Layer + 3-Layer DSpark` Numerical Fidelity Check:**
     - Compare `TensorFold-Surgical` forward outputs against FP32 PyTorch reference across lossless `MXFP8/BF16` CSA2 spine, mixed-tier MoE (`MXFP4 + 3b + 2b` + `MXFP8` shared), and lossless `DSpark`: require **`cos >= 0.9999`** (and `0` NaN/Inf).
  5. **Pre-Build Rank-0 / Rank-1 Prepared Caches & Triton AOT `/assets` on `msi`:**
     - Generate `dsv41-tf-prepared-r0` (`~99.45 GiB`), `dsv41-tf-prepared-r1` (`~99.45 GiB`), and `sm_121` Triton AOT `/assets` (`engram-token-map.bin`, `rope.bin`, `aot/` for `EXPERT_TOPP=""` unpruned + `CONTEXT=1048576`, `POOL_TOKENS=1572864`, `PARALLEL=4`, `DRAFTS=1`, `VISION=1`).
- **Exit Gate (`S1_kernels_and_single_gpu_report.md`):** `zig build test` PASS; `0` PTXAS register spills; `0` `compute-sanitizer` errors; `MXFP8` spine `>= 165 GB/s` cold-L2; `2L + DSpark` `cos >= 0.9999`; `prepared-r{0,1}` + `/assets` verified on `msi`.

---

### Milestone `S2` — Safe Zero-`sudo` `asus` Staging & Dual-Node `TP=2` Bring-Up on `asus:18402` (`asus + msi`)
- **Where:** `asus` (Rank 0 Head on `:18402`, `dsv41-tf`) + `msi` (Rank 1 Worker `dsv41-tf` + `dsv41-tf-vision` via `VISION_ON_WORKER=1`) during scheduled test window.
- **Tasks:**
  1. **Safe `asus` Space Reclamation & Verification:** Verify `dsv41-stage-b-rank0` hardlinks (`nlink=2`) and `nas-lan` backup of `stage-a-rank0`, remove retired `/home/jeff/models/dsv41-stage-a-rank0` and superseded Docker tags `:m5` / `:m6`, confirming `asus` reaches `~515 GiB` free while `dsv41-surgical-v3:golden` remains 100% intact.
  2. **Zero-`sudo`, Zero-NFS CX7 Staging (`10.1.1.11 → 10.1.1.10`):** Stream `dsv41-tf-surgical:v2` image (verifying identical `sha256` on both Sparks), `dsv41-tf-engram-r0` (`94.5 GiB`), `dsv41-tf-prepared-r0` (`~99.45 GiB`), manifest stub, and `/assets` (`~1 GiB`) to `asus`. Verify **`asus` free NVMe `>= 270 GiB`**.
  3. **Dual-Node `TP=2` Launch (`scripts/launch_tf_tp2.sh`):**
     - Pause `dsv41-surgical-v3` cleanly, launch `dsv41-tf` on both nodes (`--cpuset-cpus="5-9,15-19"`, dual-HCA RoCEv2 `rocep1s0f1,roceP2p1s0f1` GID 3, `TF_TP_ROCE_FAST=1`, `TF_DSV41_PREPARED_ONLY=1`, `TF_DSV41_PREPARED_WRITE=0`, `EXPERT_TOPP=""`, `CONTEXT=1048576`, `POOL_TOKENS=1572864`, `KV_SPLIT=0`, `PARALLEL=4`, `SESSION_SLOTS=1`, `SESSION_DISK_GIB=16`, `DRAFTS=1`, `COPY_DRAFTER=1`, `COPY_FIRST=1`, `PREDICTION=1`, `VISION=1`, `VISION_ON_WORKER=1`).
  4. **6-Point Functional & Fidelity Smoke Gate:**
     - `1214` `<think>` reasoning + `tokenize_prompt` grounding-token parity (`0073`);
     - Parallel DSML tool calls (`2/2` valid JSON) + literal `<parameter name=` in Python/XML **non-misfire** test;
     - `3/3` `temperature=0` greedy SHA-256 determinism across consecutive runs;
     - `40K`-token multi-turn prefix-cache reuse (`>= 99%` cached, `< 1.0s` warm TTFT);
     - `dsv41-tf-vision` (on `msi`) single-image OCR + post-vision `MemAvailable` recovery check (`0074`, `0076`);
     - `0.0 MiB` swap growth & `MemAvailable >= 4.0 GiB` post-boot on both Sparks.
  5. **Physics Throughput Matrix (`EXPERT_TOPP=1.0`, Unlocked DVFS Clocks):** Measure `c=1, 2, 4` prose & code decode (`T=0` & `T=0.7`), OpenAI `prediction` copy-drafting speedup, `2K / 8K / 32K / 128K / 256K` prefill TTFT, and continuous dual-node GPU clock/power/thermal telemetry.
- **Exit Gate (`S2_tp2_bringup_report.md`):** `6/6` smoke checks PASS; identical image digest on both nodes; `asus` free NVMe `>= 270 GiB`; `0.0 MiB` swap growth; `MemAvailable >= 4.0 GiB` post-boot; `>= 1.7×` decode and `>= 2.0×` `32K` prefill speedup over `Surgical V3 Golden`.

---

### Milestone `S3` — Head-to-Head Blind Quality, `256K` Long-Context & `50-Min` `c=4` Cryptographic Oracle Certification (`asus + msi`)
- **Configuration Tested:** **`TensorFold-Surgical`** (`asus:18402`, `EXPERT_TOPP=1.0`, `dsv41-tf`, `VISION_ON_WORKER=1`) using the **exact same 4 standardized benchmarks and oracles** that certified `Surgical V3 Golden` (wrapped by `scripts/s3_run_shootout.py`, which also records `tensorfold:*` `/metrics` counters for draft acceptance `α` and KV occupancy):
  1. **`941`-Position `R1` Teacher-Forced Logprob / Top-1 Probe:** Run `/v1/completions` (`prompt_logprobs=20`, `echo=True`, `max_tokens=0`) against `Surgical V3` / upstream `1214` reference: target **`KL <= 0.0055 nats`**, **`Top-1 >= 98.5%`**.
  2. **`M6-4` 20-Task Hard Multi-Domain Intelligence & Wall-Clock Battery** ([`../dsv41-surgical-v3/scripts/m6_topk_intelligence_sweep.py`](../dsv41-surgical-v3/scripts/m6_topk_intelligence_sweep.py)):
     - Target: **`>= 16 / 20 (80.0%)`** (`DSML 4/4`, `Long-Ctx 2/2`) with **`<= 310s`** total battery wall-clock (`>= 1.7–2.2×` faster than `Surgical V3 Golden`'s `531.0s`), plus optional `top_k = 8` Deep-Math pass.
  3. **Ultra-Long-Context Ladder (`64K → 128K → 256K` Needle-in-a-Haystack & Multi-Turn Prefix Reuse):**
     - Target: **`3/3`** exact needle recall up to `256K`, **`0.0 MiB`** swap growth, **`MemAvailable >= 2.5 GiB`** trough on both Sparks.
  4. **`M7-4` Continuous `50-Minute` Dual-Node `c=4` Autonomous Agentic Soak** ([`../dsv41-surgical-v3/scripts/m7_run_golden_soak.py`](../dsv41-surgical-v3/scripts/m7_run_golden_soak.py) `--url http://100.73.4.119:18402/v1 --container dsv41-tf`):
     - Target: **`> 84 / 100`** items committed in `50 min`, **`100.0%`** Cryptographic Oracle compliance (`0` leaks, `0` violations), **`100.0%`** non-truncated DSML tool-call JSON validity, **`0.0 MiB`** progressive swap growth, **`0`** HTTP/container errors, `< 78°C` sustained thermals.
- **Exit Gate (`S3_shootout_vs_surgical_v3_report.md`):** Matches or beats `Surgical V3 Golden` on **every** accuracy/Oracle/DSML gate while delivering clear end-to-end wall-clock & context-horizon wins.

---

### Milestone `S4` — Poteto Diet, Consolidated `Z3` Suite, Wired `nas-lan` Archive & 3-Way `systemd` Cluster Switcher
- **Tasks:**
  1. **Poteto Diet & Adversarial Fallback/License Audit:** Strip any unpromoted experimental branches/flags, verify `0` silent kernel fallbacks, `0` PTXAS register spills on final **`dsv41-tf-surgical:golden`** image (`msi` build → CX7 stream to `asus`, identical `sha256` verified), and pass consolidated `< 5s` `pytest` (`Z3` + license firewall + unit tests).
  2. **Wired `nas-lan` Cold Archive (`0 MB` WiFi):** Sequentially archive `dsv41-tf-prepared-r{0,1}`, `dsv41-tf-engram-r{0,1}`, and `surgical_tiers.json` from `msi` to `/mnt/llamas/DeepSeek-V4.1-Flash-1214/packs/tensorfold-surgical/` over wired `enP7s7` with SHA-256 verification.
  3. **3-Way User `systemd` Cluster Mode Switcher:** Author `systemd/dsv41-tf-rank0.service` (`asus`, `Conflicts=qwen4-35b-fp8.service dsv41-surgical-v3-rank0.service`) & `systemd/dsv41-tf-rank1.service` (`msi`, managing `dsv41-tf` + `dsv41-tf-vision`), and extend the 1-command switcher (`{qwen4 | dsv41-v3 | dsv41-tf | status}`):
     - **`qwen4`:** `1× Spark` `Qwen4-V2.31 Golden` on `asus:18301` (`msi` idle)
     - **`dsv41-v3`:** `2× Spark` `Surgical V3-DSV41 Golden` on `asus:18401`
     - **`dsv41-tf`:** `2× Spark` **`TensorFold-Surgical Golden`** on `asus:18402` (`dsv41-tf-vision` on `msi`)
  4. **Live Round-Trip Switcher Certification:** Execute `dsv41-v3 → dsv41-tf → qwen4 → dsv41-tf`, verifying `0` orphan containers (`dsv41-tf-vision` included), `0` leaked GPU memory, and `0.0 MiB` swap drift.
  5. Write **`reports/S4_golden_certification_report.md`** freezing Route A's complete scorecard vs. `Surgical V3 Golden` (and deciding whether Route B `Surgical V3.1` in `vLLM` is even needed).

---

## 6. Daily-Driver Promotion Gate (`TensorFold-Surgical` vs. `Surgical V3 Golden`)

| Selection Criterion | Weight / Rule | Measured Proof Required |
|---|---|---|
| **1. Multi-Turn Agentic & Reasoning Accuracy** | **Hard Veto Gate** | `R1` KL `<= 0.0055 nats` (`Top-1 >= 98.5%`), `M6-4` `>= 16/20`, `M7-4` `100.0%` Oracle compliance & `100.0%` non-truncated DSML JSON validity |
| **2. End-to-End Task Stopwatch Wall-Clock** | **Primary Speed Metric** | Total seconds on `M6-4` 20-task battery (`<= 310s` vs. `531.0s`) + total items committed in `50-min` `c=4` 4-track soak (`> 84/100`) |
| **3. Context Horizon & Multimodal Workflow** | **Daily UX Factor** | Verified `64K–256K` needle recall (`1M` max context), cross-session prefix caching (`>= 99%` hit), and 50-image / video latency (`dsv41-tf-vision` on `msi`) |
| **4. Thermal / Unified-RAM Stability & Operations** | **Operations Gate** | `0.0 MiB` progressive swap growth, `>= 4.0 GiB` post-boot `MemAvailable`, `< 78°C` sustained thermals, `0` `sudo` / `0` NFS, and verified 3-way `systemd` switching |
