# `V1.53` Report — CUDA Graph Cache Resilience, Live Multi-Agent Assessment & Vision Preload Hardening (`0108`)

- **Version:** `TensorFold V1.53` (`dsv41-tf-surgical:v1.53`, clean full `upstream/Dockerfile` build of `0001..0108`; rollback images `:v1.52-lean`, `:v3-6-cert-t`, `:golden`, `:golden-s4` preserved on both Sparks)
- **Target Model:** `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`Stage-C C1-A` hybrid weights + Plan B runtime abliteration `ABLIT_SCALE=1.0`, `512K` context, `768K` FP8 MLA KV pool, `TP=2` over dual 200 Gb/s ConnectX-7 RoCEv2)
- **New Surgical Patch:** [`patches-surgical/0108-v153-graph-cache-resilience-and-cluster-hardening.patch`](../patches-surgical/0108-v153-graph-cache-resilience-and-cluster-hardening.patch)
- **Live Verification Window:** `2026-12-19 22:28` -> `2026-12-20 12:00` (`~13.5 h` continuous multi-agent workload, `0` restarts)

---

## 1. Summary of V1.53 Changes

1. **Per-Key CUDA Graph Failure Isolation (`0108`)**:
   - Replaces global graph-cache shutdown (`c.failed = true; c.dropAll()`) on a single capture error with per-key blacklisting (`c.failed_keys`), so one bad capture key falls back to eager while all healthy keys keep replaying CUDA graphs.
   - Adds `prepareCapture` side-stream drain (`stream`, `br`, `dfr`, `l2pf` sync + `dropForks()`) on cold capture misses only (zero replay overhead) to prevent `CUDA_ERROR_STREAM_CAPTURE_INVALIDATED` / `ISOLATION`.
   - Surfaces graph-cache counters (`held`, `captured`, `replayed`, `eager`, `floor_hits`, `capture_failures`, `failed_keys`, `under_floor`, `degraded`) in `/health` and `/metrics`.
   - Throttles capture info logs to powers of two (`#1, #2, #4, ...`) to keep journal/container logs clean.
2. **Cluster & Auth Hardening**:
   - Clean full `upstream/Dockerfile` build with `0099` restored in the patch series (`0001..0108`, all 5 binaries + `libtfgrammar.so`, identical binary SHA-256 on both Sparks).
   - Mandatory `--api-key-file /run/secrets/api-key` auth on `:18402` (removed `--metrics-open`; `/v1/models`, `/metrics`, and `/v1/chat/completions` all return `401` without bearer token).
   - `TF_DSV41_PREPARED_VERIFY=1` enabled by default at boot; rank 1 unit set to `Restart=always` so rank 1 rejoins automatically if rank 0 restarts.
3. **Vision Sidecar Preload & Fail-Closed Health Fix (verified live)**:
   - See Section 4 below (`VISION_PRELOAD=1` with `VISION_IDLE_UNLOAD_S=30` + fail-closed `ping` / HTTP `503 vision_unavailable`).

---

## 2. Live 13.5-Hour Production Health Evidence

Captured from the live `dsv41-tf-surgical:v1.53` deployment under concurrent real agent traffic (Hermes, two Pi agents, OpenCode):

| Metric / Check | Observed Live Value | Verdict |
|---|---:|---|
| Uptime / container restarts | `13.5 h` / `0` restarts | **PASS** |
| Engine errors / request refusals / requeues | `0` / `0` / `0` | **PASS** |
| Unauthenticated `/v1/models`, `/metrics`, `/v1/chat/completions` | `401` (local and remote) | **PASS** |
| `tensorfold:graph_cache_captured_total` | `2,024` | **PASS** |
| `tensorfold:graph_cache_replayed_total` | `279,896` | **PASS** |
| `tensorfold:graph_cache_held` | `114` (`96` row graphs at cap + `18` draft passes) | **PASS** |
| `tensorfold:graph_cache_capture_failures_total` / `failed_keys` / `eager_total` | `0` / `0` / `0` | **PASS** |
| `tensorfold:graph_cache_under_floor` / `degraded` | `0` / `0` | **PASS** |
| Rank 0 `device_memory_bytes` (`current` / `peak`) | `103.96 GiB` / `103.96 GiB` (flat) | **PASS** |
| `MemAvailable` (Rank 0 / Rank 1) | `4.5–4.8 GiB` / `5.0–5.3 GiB` (soft floor `3.5 GiB`, hard `2.0 GiB`) | **WATCH** |
| Swap in use (Rank 0 / Rank 1) | `146 MiB` / `69–74 MiB` (PSI `0.00`) | **PASS** |
| GPU temperature (Rank 0 / Rank 1) | `65 °C` / `68 °C` | **PASS** |

On V1.51 (`2026-12-19 12:19`), `CUDA_ERROR_STREAM_CAPTURE_INVALIDATED` occurred ~1 hour after boot and disabled row graphs for the remaining `267,684` rounds. On V1.53 with patch `0108`, `279,896` replays completed across `13.5 h` with `0` capture failures.

---

## 3. Real-Work Multi-Agent Performance (`523` Completed Requests)

Real traffic profile: median prompt `67K` tokens (`p90` `155K`, max `207K`), median output `459` tokens (`p90` `1,404`), `95.6%` prompt-cache hit rate, `71.5%` draft acceptance, median TTFT `1.9 s` (`p90` `12.6 s`; median queue wait `0.03 s`, median uncached prefill `1.8 s`).

Measured decode throughput for requests with `>= 150` output tokens, grouped by average concurrent active requests during decode:

| Active Requests | Sample Count | Median tok/s / Request | ms / Round | Tokens / Round | Aggregate tok/s |
|---|---:|---:|---:|---:|---:|
| `1` (solo) | `98` | `60.0` | `58` | `3.63` | `~60` |
| `1–2` | `11` | `44.9` | `65` | `2.88` | — |
| `2` | `104` | `39.4` | `84` | `2.83` | `~79` |
| `3` | `115` | `28.9` | `99` | `2.62` | `~87` |
| `4` | `108` | `20.7` | `125` | `2.58` | `~83` |

- Solo `128K+` prompt requests ran at a median `58.3 tok/s`, matching the synthetic `c=1` benchmark (`57–62 tok/s`).
- Under real mixed prefill+decode concurrency (`c=3..4`), aggregate cluster output plateaus around `80–87 tok/s` split across active streams (versus `96–108 tok/s` in short-prompt decode-only synthetic benchmarks).

---

## 4. Findings & Hardening Notes

### 4.1 Vision Sidecar OOM Root Cause, Local Fix & Live Verification (`PASS`)

- **Symptom on initial live V1.53 (`VISION_PRELOAD=0`)**: All image requests failed with HTTP `400` (`image 1: vision encoder rejected the image or exceeded --max-rows`) while `/health` still reported `"vision": "ok"`.
- **Root Cause**:
  - Rank 1 kernel logs showed `NVRM ... NV_ERR_NO_MEMORY ... kgrctxAllocMainCtxBuffer` and the sidecar logged `CUDA_ERROR_OUT_OF_MEMORY` from `cuDevicePrimaryCtxRetain` before any weights loaded.
  - Even with `5.0–5.3 GiB` `MemAvailable`, `/proc/buddyinfo` on rank 1 (`4 KiB` pages) showed **zero** free contiguous blocks of order `>= 8` (`>= 1 MiB`) in `Zone Normal` after rank 1 allocated `~107 GiB` UMA. Lazy CUDA context creation (`VISION_PRELOAD=0`) therefore failed to allocate NVRM's contiguous primary context buffer.
- **Fix Applied & Deployed**:
  1. Set default `VISION_PRELOAD=1` in [`scripts/launch_tf_tp2.sh`](../scripts/launch_tf_tp2.sh) and [`systemd/dsv41-tf-rank1.service`](../systemd/dsv41-tf-rank1.service). Because `dsv41-tf-vision` runs `load()` before binding `:18950` and rank 1 waits for `:18950` before launching `dsv41-tf`, the vision CUDA primary context is claimed while `~120 GiB` of contiguous UMA is free.
  2. Kept `VISION_IDLE_UNLOAD_S=30` so PyTorch retains the CUDA primary context while unloading the `~926 MiB` ViT weights when idle (saving `~1.8 GiB` `MemAvailable` headroom on rank 1 while idle).
  3. Updated [`upstream/tools/vision/vision_encoder.py`](../upstream/tools/vision/vision_encoder.py) so CUDA/OOM infrastructure errors:
     - Mark the sidecar unhealthy so `{"ping": true}` replies `{"ok":false,"error":"cuda_unavailable"}` (which patch `0087` turns into `/health` vision unhealthy + HTTP `503 vision_unavailable`).
     - Close the connection on runtime CUDA OOM instead of returning `{"ok": false}`, so the triggering request also maps to `error.VisionIo` -> HTTP `503 vision_unavailable` rather than HTTP `400`.
     - Catch startup preload failures without crashing the sidecar so rank 1 text serving is never blocked from booting.
- **Live Post-Restart Verification (`2026-12-20 12:21 UTC+8`) — PASS**:
  - Boot preload: `loaded 266 tensors in 6.2 s; cuda allocated 0.95 GiB` -> `listening on 10.1.1.11:18950` -> `idle: weights unloaded` after `30 s` (`MemAvailable` on rank 1: `7.1 GiB`, swap `59 MiB`, `0` NVRM errors).
  - Test 1 (post-idle-unload reload, 128×128 solid red PNG): `HTTP 200` in `6.63 s` (`5.4 s` weight reload + encode `184` rows), reply `"Bright solid red."`.
  - Test 2 (warm, 256×128 blue/yellow split PNG): `HTTP 200` in `0.78 s` (sidecar encode `202` rows in `82 ms`), reply `"The left side is blue and the right side is yellow."`.
  - Post-test telemetry: `0` NVRM errors, `0 MiB` swap growth (`59 MiB` rank 1 / `145 MiB` rank 0), rank 1 `MemAvailable` `5.3 GiB` loaded (returns to `~7.1 GiB` after 30 s idle unload), `/health` `{"status": "ok", "vision": "ok"}`.

### 4.2 Seeded Sampling Scope Clarification & Live `c=1` Verification (`PASS`)

- Live repeat-seed tests (`seed=1234`, `T=0.7`, `top_p=0.9`, `"Write four sentences about a lighthouse keeper."`, `thinking=false`, `max_tokens=160`) run concurrently alongside 2–4 active agents produced outputs sharing a 279-character prefix that diverged near the end (`65` vs `69` tokens).
- Re-running the **exact same prompt and parameters on idle V1.53 (`c=1`)** (`2026-12-20 12:21 UTC+8`) returned **3/3 SHA-256 bit-identical** outputs (`sha256=d4d39ec6309307d5`, `65` tokens, `305` chars, `2.03–2.07 s` each).
- This confirms `CertHead` (`0105`/`0106`) remains `0-ULP` exact at `c=1`; under concurrent multi-slot load, dynamic batch sizes (`M`) switch row-count-dependent forward kernels (`TF_DSV41_LIN2`, `TF_DSV41_MHC_PROJ_MIN_ROWS`, `cuBLASLt` GEMM tiles, MoE kernels), introducing small hidden-state rounding differences that occasionally flip a `T > 0` sample boundary.
- Documentation in [`README.md`](../README.md) now scopes the SHA-256 bit-identical claim to `c=1` single-stream / fixed-batch execution.
