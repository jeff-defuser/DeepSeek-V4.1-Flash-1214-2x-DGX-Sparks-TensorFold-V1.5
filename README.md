# DeepSeek-V4.1-Flash-1214 (763B) on Two NVIDIA DGX Sparks — Custom TensorFold Engine (`V1.57`)

<p align="center">
  <strong>English</strong> | <a href="README.zh-CN.md">简体中文</a> | <a href="README.zh-TW.md">繁體中文</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/Version-TensorFold%20V1.57%20(Split%20KV%2C%20Auto%2DWide%203840%20%26%20MiaAI%20v1.6.1%20Ports)-goldenrod.svg" alt="Version: TensorFold V1.57">
  <img src="https://img.shields.io/badge/Hardware-2x%20NVIDIA%20DGX%20Spark%20(GB10%20sm__121a)-76B900.svg" alt="Hardware: 2x DGX Spark">
  <img src="https://img.shields.io/badge/Model-DeepSeek--V4.1--Flash--1214%20(763B)-purple.svg" alt="Model: DeepSeek-V4.1-Flash-1214">
</p>

**Clean-room Apache-2.0 custom `TensorFold` inference engine (`V1.57`, image `dsv41-tf-surgical:v1.57`, `sha256:09e5be485051ab98e2a4d223cb36619ebec69fe6c9020a3ec6246fcd57ce4c5c` on `msi` (`asus` manifest `sha256:f9fea582a0ad…` shares the identical 60-layer `RootFS`, `Config`, and binary SHA-256 parity)) for hosting [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (`763.2B` parameters, `475.25 GiB` native) on `2× NVIDIA DGX Spark` (`GB10 sm_121a`, `2× 128 GiB` Unified RAM, dual-rail `200GbE` ConnectX-7 RoCEv2).**

- **Self-Learning Engineering Course (Why, How, Roadmap & Metrics):**
  - [English Course (`docs/SELF_LEARNING_COURSE.md`)](docs/SELF_LEARNING_COURSE.md)
  - [简体中文教程 (`docs/SELF_LEARNING_COURSE.zh-CN.md`)](docs/SELF_LEARNING_COURSE.zh-CN.md)
  - [繁體中文課程 (`docs/SELF_LEARNING_COURSE.zh-TW.md`)](docs/SELF_LEARNING_COURSE.zh-TW.md)
- **Companion Branch 1 (`vLLM V1` Archive):** [`jeff-defuser/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks-vLLM-V1`](https://github.com/jeff-defuser/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks-vLLM-V1)

---

## Architecture Overview (3-Layer Clean-Room Stack)

1. **Base Engine:** [`ashhart/TensorFold`](https://github.com/ashhart/TensorFold) (`Zig 0.17.0` + native `sm_121a` CUDA, zero Python runtime, `O_DIRECT`, `io_uring` NVMe Engram, FP8 MLA KV pool, `ROUND_GRAPH=1`, `xgrammar`).
2. **Stability, Memory Reclaim & Cherry-Picks:** [`MiaAI-Lab v1.4.2`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) (`92` upstream Apache-2.0 patches `0001..0093`) + **`11` cherry-picked `v1.5.2` patches** (`0094, 0096, 0100, 0105, 0108, 0109, 0114, 0115, 0116, 0117, 0118`, excl. `0110`–`0113`; **`103` upstream patches total**), `#284` streaming vision loader, and zero-rebuild memory reclaim (`TF_DSV41_ARENA=pack`, `TF_DSV41_EX_STACKS=1`, `TF_DSV41_STREAM_LAZY=1`, NCCL trim, glibc malloc tuning).
3. **Our `15` Surgical Patches (`patches-surgical/0094..0108`, clean full-build series with `0099` retained as patch base):**
   - `0094`–`0097`: Mixed-precision engine (`100%` lossless `MXFP8/BF16` spine + `1,520` lossless `MXFP4` hot experts + `13,840` Hessian `w2+1b` `MUL1` experts + 3L lossless `DSpark` inside `ROUND_GRAPH=1`, `51/51` `0 B`-spill kernels).
   - `0098`: Native `TP=2` `logprobs` + opt-in zero-spill `EXPERT_TOPP` kernel (`1.0` default).
   - `0099`–`0103`: `DSPARK_INT4_HEAD` (`0101`), `0-ULP` certified INT8 target LM head `CERT_HEAD` (`0100`), `x3ld` `L2::evict_first` + 32-warp greedy draft chain (`0102`), 4-weight dynamic draft-depth model (`0103`). (`0099` SVD drafter head is disabled at runtime and retained cleanly in the patch series so `0001..0108` builds from scratch via `upstream/Dockerfile`.)
   - `0104`: **Plan B** runtime rank-2 refusal-subspace projection (`0` on-disk weight edits, `40 KiB` GPU, `0.158 ms/step` at `M=1`, startup `Q^T Q == I` orthonormality check, reversible via `ABLIT_SCALE=0`).
   - `0105`–`0106`: **`0-ULP` Certified INT8 LM Head for `T > 0` Sampling** — Keyed Gumbel-Max & `Top-K <= 64` (`0105`) + Interval-Softmax / Gumbel-First Nucleus `top_p` & `min_p` (`0106`), **`+0.00 MiB/rank` extra VRAM**, `0 B` stack/spill, `0` sanitizer errors, **`11/11` live `TP=2` `c=1` single-stream cases 100% SHA-256 bit-identical** (`+2.0%`–`+2.5%` net `T > 0` decode speedup).
   - `0107`: **Formal Z3 Hardening (`CE1..CE9`), Kernel Micro-Opts & `68.1%`-Pruned Engine** — Fixed all 9 Z3-discovered V1.51 edge-case bugs; accelerated `ablit_proj` **`1.26×–1.61×`**, `CertNucleus` **`-33..-130 µs`** (`33.9%` saved at `M=16`), and offline GPU probe **`1.50×`**; pruned **68.1%** of upstream TensorFold (`-1.88M` LOC). See [`reports/V1_52_hardening_pruning_and_speed_report.md`](reports/V1_52_hardening_pruning_and_speed_report.md).
   - `0108` (`V1.53`): **CUDA Graph Cache Resilience, Auth Hardening & Vision Preload Fix** — Per-key failure isolation (`failed_keys`), `prepareCapture` side-stream drain, `/health`+`/metrics` graph-cache telemetry, mandatory `--api-key-file` auth, `TF_DSV41_PREPARED_VERIFY=1`, rank-1 `Restart=always`, `VISION_PRELOAD=1` (`idle_unload=30s`) + fail-closed vision health. See [`reports/V1_53_graph_resilience_and_live_assessment_report.md`](reports/V1_53_graph_resilience_and_live_assessment_report.md).
   - `V1.54`: **Memory Reclaim, `#284` Streaming Vision Loader, `ABLIT_SCALE=0` Default & 11 Upstream Cherry-Picks** — `asus` `MemAvailable` **`4.49 → 10.01 GiB`** (`+5.52 GiB`) / `msi` **`3.09 → 9.75 GiB`** (`+6.66 GiB`); exact `c=1` parity vs `V1.53` (seeded 3/3 + greedy); `0114` `tool_choice="none"` prefix cache (`1600/1615`), `0116` nested DSML (`85.7 tok/s`), `0115` pre-image swap cache (`1104/2069`), `0118` multi-image batch, `0109` `136,848`-token needle PASS; **`M6-4` (`max_tokens=8192`): `19/20 (95.0%)`, `0/20` truncated**. See [`reports/V1_54_memory_reclaim_and_upstream_cherrypicks_report.md`](reports/V1_54_memory_reclaim_and_upstream_cherrypicks_report.md).
   - `V1.55`: **Selective `ashhart/TensorFold@v1.4.7` Ports, Vision Embedding Cache & Promoted `CUDA_FUSE_DEC=1` (`122` patches: `103` MiaAI + `15` surgical + `4` `v1.4.7` ports)** — `256 MiB` bounded LRU vision cache (`6,398 ms` → `0.0 ms` server-side / `2.9 ms` TCP post-unload, `0` ViT reloads), `0001` server/core security hardening (135-level `json_schema` → HTTP 400), `0002` host batch-invariance auditor, `0003` warp-paired `router_group_rot` (preserving `0011` shared-first), and `0004` native CUDA Engram `fuse_dec` (**promoted `TF_DSV41_CUDA_FUSE_DEC=1`** in live systemd units & `launch_tf_tp2.sh` after passing `7/7` exact SHA-256 parity vs `:v1.54`, `156,851`-token needle PASS at `2,450.7 tok/s`, `M6-4` **`19/20 (95.0%)`** / `0` truncated in **`459.13 s`** [`-4.7%` vs `=0`], and 30-min `c=4` soak at **`85.21 tok/s`** agg / `74.64%` MTP acc / `0.00 MiB` swap growth / `0` errors). See [`reports/V1_55_selective_147_ports_report.md`](reports/V1_55_selective_147_ports_report.md).
   - `V1.56` *(Certified)*: **`123`-patch stack (`+1` V1.56 port patch, 8 upstream commits)** — `PREFILL_SHARE=0.3`, `512K` context / `2M` KV pool, `ABLIT_SCALE=1.0` ON, `CUDA_FUSE_DEC=1` promoted, `A3` TP-sharded long-context indexer (`TF_DSV41_INDEX_TP_SHARD`), `cone` prefill mode, wide `3840` workspace, split-KV default-on + padding omission, `A5` prefill debt bound, `A4` top-position fast path. Image `dsv41-tf-surgical:v1.56` (`sha256:a8788e77`); `KV_SPLIT=0` live fallback due to missing `_fused COMP=1 PSH=0 PT=none RING=256` AOT variant. See [`reports/V1_56_upgrade_report.md`](reports/V1_56_upgrade_report.md).
   - `V1.57` *(New, Live)*: **`124`-patch stack (`+1` V1.57 port patch, 11 MiaAI v1.6.1 commits)** — `0119` session `forgetDamaged`, `0120` piece GPU time, `0121` whole replay cancel, `0122` 600s upload deadline, `0123` schema normalize, `0124` `tool_choice:none` DSML strip, `0128` vision single-copy, `0131` server DSML orphan recovery, `0133` Anthropic `<system-reminder>`, `0134` graph capture retry/backoff merged with `0108`, `0135` `longpf` window join; `5` new split-KV `_fused` AOT cubins (`144` kernels), `KV_SPLIT=1` (`2.07 GiB` split pool), soft/hard floors `2.0/1.5 GiB` + `PF_WS_FLOOR_GIB=2.0`, auto-wide `3840`, `VISION_ADAPTIVE_TOKENS=1`, `PREFILL=replay` (`cone` A/B rejected: `32K` prefill `1,216.8` vs `2,554.55 tok/s`, `-52.4%`). `7/7` exact SHA-256 vs V1.56, `500K` needle PASS (`2,270.47 tok/s`), `M6-4` `19/20` (`0` truncated), `50`-image vision batch PASS, 30-min `c=4` soak (`230` reqs, `0` errors, `77.44 tok/s`, `MemAvailable` min `2.492 GiB` msi / `3.68 GiB` asus). See [`reports/V1_57_upgrade_report.md`](reports/V1_57_upgrade_report.md).

## Headline Verified Metrics (`V1.57` vs. `V1.5` vs. `V1` vs. `vLLM V1`)

| Metric | `vLLM V1` | `TensorFold V1` | `TensorFold V1.5` | **`TensorFold V1.57` (Current)** |
|---|---:|---:|---:|---:|
| **Native-1214 Panel KLD** (`246,855` pos) ↓ | — | `0.036054` | `0.015441` | **`0.015441`** (`0-ULP` bit-identical to `V1.5`, `#1` on 2× Spark) |
| **HumanEval+ / MBPP+ / IFEval Strict** | — | — | `91.46%` / `77.51%` / `88.35%` | **`91.46%` / `77.51%` / `88.35%`** (`0-ULP` parity; `c=1` SHA-256 exact) |
| **`M6-4` 20-Task Hard Battery** | `16/20` (`531s`) | `17/20` (`359s`) | `17/20` (`2048` cap) | **`19/20 (95.0%)`** (`max_tokens=8192`, `0/20` trunc., `464s`) |
| **Prose Decode `c=1` (`T=0.0 / T=0.7`)** | `~31 tok/s` | `36.7 / 34.4 tok/s` | `42.56 / 40.30 tok/s` | **`42.64 / 44.52 tok/s`** (`S2-5`; live solo median **`60.0 tok/s`**) |
| **Code Decode `c=1` (`T=0.0 / T=0.7`)** | `~31 tok/s` | `53.2 / — tok/s` | `58.69 / 47.66 tok/s` | **`58.75 / 54.28 tok/s`** (`S2-5`; `c=4`: **`108.37 / 100.94 tok/s`**) |
| **Real Multi-Agent Load (`c=1 / 2 / 3 / 4`)** | — | — | — | **`60.0 / 39.4 / 28.9 / 20.7 tok/s/req`** (`~80–87 tok/s` agg, `95.6%` cache hit) |
| **`S2-5` Mean Decode vs. `vLLM V1`** | `1.000×` | `1.470×` | `1.523×` | **`1.611×`** (Prose `c=4 T=0.7`: **`86.80 tok/s`**) |
| **`32K` / `256K` Cold Prefill** | `1,171` / N/A | `2,457` / `2,153 tok/s` | `2,372` / `2,138 tok/s` | **`2,398` / `2,138 tok/s`** (`2.047×` vs. vLLM, `0.0 MiB` swap) |
| **Live 13.5 h Production Stability (`0108`)** | — | — | `36.6m` soak | **`279,896` graph replays, `0` capture failures, `0` restarts** |
| **CertHead `T > 0` LM Head (`M=6` / `M=16`)** | — | — | BF16 (`3.03–3.11 ms`) | **`1.855 ms` (`M=6`) / `2.046 ms` (`M=16`, `-33.9%`)** (`+0.00 MiB/rank`) |
| **Plan B `ablit_proj` (`62` mats/step, `M=1`)** | — | — | `0.254 ms` | **`0.158 ms` (`1.61×`)** (`Q^T Q == I` checked at startup) |
| **Post-Boot `MemAvailable` (`asus` / `msi`)** | — | — | `4.49 / 3.09 GiB` (`v1.53`) | **`10.01 / 9.75 GiB`** (`+5.52 / +6.66 GiB`; `8.11 / 7.10` post-battery) |
| **Formal & Property Verification** | — | — | `9` Z3 tests | **`10` Z3 proofs (`I1..I10`), `9/9` CE fixed, `55/55` pytest, `75/75` Zig** |
| **Context Window / `256K` Needles / Vision** | `131K` / Off | `1M` (`3/3`) / Native | `512K` (`3/3`) / Native (`0/8` ref.) | **`512K` (`3/3`) / Preloaded Native (`82 ms` warm, 30s idle unload) / `0/8` ref.** |

## Version Roadmap

- **`vLLM V1`** → [`DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks-vLLM-V1`](https://github.com/jeff-defuser/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks-vLLM-V1) (First 2×Spark bring-up; frozen after hitting PyTorch/NCCL/UMA walls)
- **`TensorFold V1`** (`S0–S4`) → Native Zig/CUDA hybrid-precision engine beating vLLM across every axis
- **`TensorFold V1.5`** (`V3-0–V3-5`, `:golden`) → Concurrency smoothness (`0.513s`), dual-head acceleration (`-4.9 ms/round`), `Stage-C C1-A` (`#1` KLD `0.015441`), Plan B runtime abliteration
- **`TensorFold V1.51`** (`V3-6`, `:v3-6-cert-t`) → `0-ULP` `CERT_HEAD` extended to all `T > 0` sampling modes (`0105` + `0106`, `+0.00 MiB/rank`, **`11/11` live `TP=2` `c=1` SHA-256 bit-identical**, **`+2.0%`–`+2.5%`** net `T > 0` speedup); Tree Attention pre-probe stopped under `+8%` Kill-Gate
- **`TensorFold V1.52`** (`:v1.52-lean`) → Formal Z3 verification (`I1..I10`, `9/9` `CE1..CE9` fixed in `0107`), `52/52` pytest + `75/75` Zig surgical tests, **68.1% upstream codebase pruned** (`-1.88M` LOC), `ablit_proj` `1.26×–1.61×`, `CertNucleus` `-33..-130 µs`
- **`TensorFold V1.53`** (`:v1.53`) → Clean full `upstream/Dockerfile` build (`0001..0108`), `0108` per-key CUDA graph failure isolation + pre-capture side-stream drain + `/health`/`/metrics` graph-cache counters (`279,896` live replays, `0` failures over `13.5 h`), mandatory `--api-key-file` auth, `TF_DSV41_PREPARED_VERIFY=1`, rank-1 `Restart=always`, and `VISION_PRELOAD=1` + fail-closed vision sidecar
- **`TensorFold V1.54`** (`:v1.54`, rollback) → Zero-rebuild memory reclaim (`10.01 / 9.75 GiB` post-boot `MemAvailable`), `#284` streaming vision loader, `ABLIT_SCALE=0` default (stock `0-ULP`; `1.0` opt-in), `11` MiaAI `v1.5.2` cherry-picks (`103` upstream + `15` surgical patches), `0114` `tool_choice="none"` cache (`1600/1615`), `0116` nested DSML, `0115` image-swap cache (`1104/2069`), `0118` multi-image batch, `0109` `136,848`-token needle PASS, and **`M6-4` `19/20 (95.0%)`** (`max_tokens=8192`, `0/20` truncated)
- **`TensorFold V1.55`** (`:v1.55`, `sha256:791e478b60fe…`, superseded) → Selective `v1.4.7` ports (`0001..0004`, `122` total patches), `256 MiB` LRU vision embedding cache (`0.0 ms` server-side post-unload hit, `0` ViT reloads), `7/7` exact SHA-256 match vs `:v1.54`, `156,851`-token needle PASS (`2,450.7 tok/s`), `58/58` pytest + `6/6` Zig host/surgical suites, **certified & promoted `TF_DSV41_CUDA_FUSE_DEC=1`** (`M6-4` `19/20` in `459.13 s` [`-4.7%` vs `=0`], 30-min `c=4` soak `85.21 tok/s` agg [`+2.4%` vs `=0`], `0.00 MiB` swap growth, `0` errors)
- **`TensorFold V1.56`** (`:v1.56`, `sha256:a8788e77…`, rollback) → `123`-patch stack (`+1` V1.56 port patch, 8 upstream commits), `512K` context / `2M` KV pool, `ABLIT_SCALE=1.0` ON, `PREFILL_SHARE=0.3`, `A3` TP-sharded indexer, `cone` prefill mode, `3840` wide workspace, split-KV default-on, `A5` prefill-debt bound, `A4` top-position fast path; `KV_SPLIT=0` live fallback before split-KV AOT cubins were generated
- **`TensorFold V1.57`** (`:v1.57`, `sha256:09e5be48…`, **this release / live**) → `124`-patch stack (`+1` V1.57 port patch, 11 MiaAI v1.6.1 commits), `5` new split-KV `_fused` AOT cubins (`144` kernels), `KV_SPLIT=1` (`2.07 GiB` split pool), `2.0/1.5 GiB` floors + `PF_WS_FLOOR_GIB=2.0`, auto-wide `3840`, `VISION_ADAPTIVE_TOKENS=1`, `PREFILL=replay`, `7/7` exact SHA-256 vs V1.56, `500K` needle PASS (`2,270.47 tok/s`), `M6-4` `19/20` (`0` truncated), `50`-image vision batch PASS, 30-min `c=4` soak (`230` reqs, `0` errors, `77.44 tok/s`, `MemAvailable` min `2.492 GiB` msi / `3.68 GiB` asus)

## Quick Commands

```bash
# Switch cluster mode (1-command 3-way systemd switcher)
bash scripts/switch_cluster_mode.sh dsv41-tf   # TensorFold V1.57 (:18402 + Vision :18950, ABLIT_SCALE=1.0 + CertHead + split-KV + auto-wide 3840 + vision embed cache)
bash scripts/switch_cluster_mode.sh dsv41-v3   # vLLM V1 (:18401)
bash scripts/switch_cluster_mode.sh qwen4      # Qwen4-V2.31 (:18301, msi idle)
bash scripts/switch_cluster_mode.sh status     # Dual-node health, RAM, Swap & GPU telemetry

# Opt out of Plan B runtime abliteration without touching disk weights:
ABLIT_SCALE=0 bash scripts/launch_tf_tp2.sh restart

# Run license firewall + Z3 formal proofs + Golden-v2 test suite (< 1s)
pytest tests -v
```

## Credits & Acknowledgments

This project builds on outstanding open-source work (all strictly permissive Apache-2.0 / MIT / BSD — see [`NOTICE`](NOTICE) for full pins and commit hashes):

- **[TensorFold (`ashhart/TensorFold`)](https://github.com/ashhart/TensorFold)** (`Apache-2.0`) — The zero-Python Zig + native CUDA inference engine that forms our high-speed foundation.
- **[MiaAI-Lab (`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`)](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks)** (`Apache-2.0`) — `v1.4.2` (`0001..0093`) patches for 2× DGX Spark concurrency smoothness (`PREFILL_PIECES`, `SSE_PACE`), `SESSION_MARKS`, multi-stream CUDA race fixes, and the isolated Vision sidecar.
- **[DeepSeek-AI (`DeepSeek-V4.1-Flash-1214`)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)** (`MIT`), plus community work from **Avifenesh** (`EXL3 2.8bpw` / `drinkme`), **sudoingx** (`dgx-spark-deepseek-v41`), **nickharris808** (`certhead`), **knapcio** (`ds41-fast`), **Piecrust** (`abliteration`), **ExLlamaV3** (`MUL1`), and **xgrammar**.

## License

Apache License 2.0 (strictly permissive Apache-2.0 / MIT / BSD). See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
