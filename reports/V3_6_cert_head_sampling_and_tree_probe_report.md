# `V3-6` (`V1.51`) Certification Report — `0-ULP` Certified INT8 LM Head for `T > 0` Sampling (`0105` + `0106`) & Tree Attention Kill-Gate (`Step 3-0`)

- **Version:** `TensorFold V1.51` (`dsv41-tf-surgical:v3-6-cert-t`; rollback baseline `dsv41-tf-surgical:golden` `fb227164e655` preserved untouched on both Sparks)
- **Target Model:** `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`Stage-C C1-A` hybrid weights + Plan B runtime abliteration `ABLIT_SCALE=1.0`, `512K` context, `TP=2` over ConnectX-7 RoCEv2)
- **New Surgical Patches:**
  - [`patches-surgical/0105-cert-head-gumbel-topk.patch`](../patches-surgical/0105-cert-head-gumbel-topk.patch): `0-ULP` Certified INT8 LM Head for full-vocab Keyed Gumbel-Max (`top_p=1.0, top_k=0`) and Top-K (`0 < top_k <= 64, top_p>=1.0, min_p=0`)
  - [`patches-surgical/0106-cert-head-nucleus.patch`](../patches-surgical/0106-cert-head-nucleus.patch): `0-ULP` Certified INT8 LM Head for Nucleus (`0 < top_p < 1`, including `min_p >= 0`) via Interval Softmax + exact per-rank Top-64 + Gumbel-First certification
- **Offline Probe Tool:** [`tools/probe_cert_head_sampling.py`](../tools/probe_cert_head_sampling.py)
- **License Firewall:** `pytest tests/test_license_firewall.py -v` -> **`3/3 PASS`** (`0` AGPL violations)

---

## 1. Executive Summary

| Track | Scope | Verdict | Key Verified Result |
|---|---|---|---|
| **Phase 1A** | Offline error-bound & certification probe (`1,431` real decode hidden rows across prose / code / structured) | **GO (`100.00%` >= `85%`)** | Existing Per-Row INT8 (`+0.00 MiB/rank`) achieves `100.00%` `M=6` batch certification at `T=0.7, p=0.90` with `0` soundness violations. |
| **Phase 1B (`0105`)** | `0-ULP` CertHead Gumbel-Max & `Top-K <= 64` | **SHIPPED** | `0` diffs over `20,879` test rows; `0 B` stack/spill; `0` sanitizer errors; `-1.28 ms` (`-41.2%`) at `M=6`; live `TP=2` **`+2.46%`** (Gumbel) / **`+2.45%`** (Top-K=40), `100%` SHA-256 bit-identical. |
| **Phase 2 (`0106`)** | `0-ULP` CertHead Nucleus (`top_p` + `min_p`) | **SHIPPED** | `0` diffs over `10,017` real + `1,024` synthetic rows; `+0.00 MiB/rank` extra VRAM; `0 B` stack/spill; `0` sanitizer errors; `-1.14 ms` (`-37.5%`) at `M=6`; live `TP=2` **11/11 cases 100% SHA-256 bit-identical**, **`+1.99%` prose / `+2.07%` code / `+2.28%` `min_p=0.05`**, **`0.0 MiB` swap growth**. |
| **Phase 3 (`Step 3-0`)** | Pre-implementation Tree Attention probe on 2×GB10 (real DSpark tree acceptance + real same-prefix sibling MoE latency) | **KILL-GATE NO-GO (`< +8%`)** | Real same-prefix siblings cut MoE row cost by `-39%` (`+2.29` vs `+3.75 ms/row`), but `+2.29 ms/row` (`+4.6%/row` of a `49 ms` step) caps net speedup to **`+1.14%` prose / `+1.82%` code** (`T=0.7, p=0.90`, even with full Step 3B zero-bubble drafting). Stopped before writing tree kernels. |

---

## 2. Path 2 — `0-ULP` Certified INT8 LM Head for `T > 0` Sampling (`0105` + `0106`)

### 2.1 Algorithm & Zero-VRAM Design

1. **Exactness & `--fmad=false` Parity**:
   - All `0105` and `0106` kernels reside in `dsv41_rel` (`release_proj.cu`), compiled on `sm_121a` with `-O3 --fmad=false --ftz=false`, matching `sampling.cu` bit-for-bit.
   - `TF_DSV41_CERT_HEAD_SAMP` (default `1`) enables the fast path; setting `TF_DSV41_CERT_HEAD_SAMP=0` cleanly reverts to BF16 `materializeHead()` at boot.
2. **Phase 1B (`0105`) — Gumbel-Max & Top-K (`K <= 64`)**:
   - **Gumbel-Max (`top_p >= 1, top_k == 0, min_p == 0`)**: 4-stage `cp.async` INT8 Tensor Core screen computes exact FP64 Keyed Gumbel noise $g_{m,v}$ in-register, constructs outward-rounded score bounds $[S_{\text{lb}}, S_{\text{ub}}]$, seeds $\tau = S_{\text{exact}}(v^*)$, filters survivors $S_{\text{ub}} \ge \tau$, and rescores only survivors via exact `rel::mma_bf16`.
   - **Top-K (`1 <= top_k <= 64, top_p >= 1, min_p == 0`)**: Parallel `grid=(top_k, m)` exact seed evaluation finds the $K$-th largest exact threshold $\tau_K$, filters $\text{ub} \ge \tau_K$, and rescores survivors into exact per-rank Top-$K$ feeding `dsv41_sampling_pack`.
3. **Phase 2 (`0106`) — Nucleus (`0 < top_p < 1`, supporting `min_p >= 0`)**:
   - **Zero-VRAM Reuse (`+0.00 MiB/rank`)**: Adds `float* rescore_buf` to `RelCertSamp` (`144 B`) and writes rescored Top-64 survivors directly into `w.logits` (safe while `!f.logits_valid`), keeping `coarse_ub` (`4 MiB`) intact for the tail interval sum.
   - **Interval Softmax + Gumbel-First Certification** (3 new kernels):
     - `tf_dsv41_rel_cert_nuc_tail_chunk` (`40 regs`, `416 B smem`, `0 B stack/spill`): 2048-column chunked reduction bounding non-Top-64 tail weights $[Z_{\text{tail,lo}}, Z_{\text{tail,hi}}]$.
     - `tf_dsv41_rel_cert_nuc_pack` (`38 regs`, `512 B smem`, `0 B stack/spill`): Exact FP64 `z_top` + outward-margined (`1e-4`) tail packed into `RelCertNucRow` (`544 B/row` = `68 × f64`) for a single fast RoCE `allGather`.
     - `tf_dsv41_rel_cert_nuc_choose` (`58 regs`, `4240 B smem`, `0 B stack/spill`): Merges `W × 64` candidates (`128` at `TP=2`), applies a `1e-9` outward FP64 summation guard on $[Z_{\text{lo}}, Z_{\text{hi}}]$, computes exact $[k_{\min}, k_{\max}]$ with `min_p >= 0` cutoff, and certifies iff the exact Gumbel-Max winner $j^*$ over $[0, k_{\max})$ satisfies $j^* < k_{\min}$ (unifying Condition A $k_{\min}=k_{\max}$ and Condition B early certification).
   - **Symmetric Fail-Closed Fallback**: Both ranks receive identical `gathered_nuc` and check `all_cert_c` identically; if any row returns `status < 0` (or `has_mask` / `logprobs` / `EMC` is active), both ranks symmetrically fall back to `materializeHead()` + canonical `runNucleusSegments`, preserving `0045` `after_sample` ordering.

### 2.2 Hardware, Sanitizer & Offline Exactness Gates (`sm_121a`)

| Gate | Result |
|---|---|
| `ptxas -v` stack/spill across all `11` new kernels (`0105` + `0106`) | **`0 B stack / 0 B spill` on all 11 kernels** |
| `nvdisasm` odd-UR `LDGSTS` descriptor scan | **`0` occurrences** |
| `compute-sanitizer` (`memcheck` / `racecheck` / `synccheck`) | **`0` errors / `0` hazards** |
| `0105` offline exactness (`10,586` Gumbel + `10,293` Top-K rows) | **`0` token diffs / `0 ULP`**, `NaN` 100% fail-closed |
| `0106` offline 2-rank (`129,280` vocab) exactness (`10,017` real + `1,024` synthetic rows) | **`0` token diffs**, `NaN` `16/16` fail-closed; `T=0.7, p=0.90` `M=6` pass **`100.00%`**, `T=0.7, p=0.95` **`100.00%`**, `T=1.0, p=0.95` **`95.53%`** |

### 2.3 Single-Rank GB10 Microbenchmark (`T=0.7, p=0.90` Real Prose)

| Batch `M` | Ref BF16 + Nucleus | CertNucleus (`0106`) | Delta | Saved |
|---|---:|---:|---:|---:|
| `M=1` | `3.010 ms` | `1.774 ms` | `-1.237 ms` | `-41.1%` |
| `M=4` | `3.023 ms` | `1.850 ms` | `-1.173 ms` | `-38.8%` |
| `M=6` | `3.033 ms` | `1.896 ms` | `-1.137 ms` | `-37.5%` |
| `M=16` | `3.077 ms` | `2.168 ms` | `-0.909 ms` | `-29.5%` |

### 2.4 Live 2×GB10 `TP=2` 11-Case A/B Verification (`SAMP=0` vs. `SAMP=1`)

Warmed-up 2×GB10 `TP=2` A/B verification (`dsv41-tf-surgical:golden` + `0106` binaries, `VISION=0`, `5` reps on primary Nucleus cases, `3` reps on secondary cases):

| Case | Reps | SHA-256 Match | `SAMP=0` Median | `SAMP=1` Median | Net Speedup |
|---|---:|---|---:|---:|---:|
| `nucleus_prose` (`T=0.7, p=0.90`, 400 tok) | 5 | **PASS (`9dd3c63a...`)** | `37.71 tok/s` | `38.46 tok/s` | **`+1.99%`** |
| `nucleus_code` (`T=0.7, p=0.90`, 400 tok) | 5 | **PASS (`b11b5e13...`)** | `47.36 tok/s` | `48.34 tok/s` | **`+2.07%`** |
| `nucleus_struct` (`T=0.7, p=0.90`, 400 tok) | 5 | **PASS (`8dc40e3a...`)** | `62.75 tok/s` | `63.96 tok/s` | **`+1.93%`** |
| `nucleus_p95_prose` (`T=0.7, p=0.95`, 320 tok) | 3 | **PASS (`1fd71a1f...`)** | `40.03 tok/s` | `40.83 tok/s` | **`+2.00%`** |
| `nucleus_t10_p95` (`T=1.0, p=0.95`, 320 tok) | 3 | **PASS (`88f3c886...`)** | `35.91 tok/s` | `36.38 tok/s` | **`+1.31%`** |
| `nucleus_minp` (`T=0.7, p=0.90, min_p=0.05`) | 3 | **PASS (`2c9b5582...`)** | `37.69 tok/s` | `38.55 tok/s` | **`+2.28%`** |
| `gumbel_prose` (`T=0.7, p=1.0`, `0105`) | 3 | **PASS (`9756295d...`)** | `38.59 tok/s` | `39.54 tok/s` | **`+2.46%`** |
| `topk40_prose` (`T=0.7, k=40`, `0105`) | 3 | **PASS (`5e9be91e...`)** | `39.54 tok/s` | `40.51 tok/s` | **`+2.45%`** |
| `grammar_fallback` (JSON schema) | 1 | **PASS (`cdade29a...`)** | `24.74 tok/s` | `25.05 tok/s` | `+1.25%` |
| `logprobs_fallback` (`top_logprobs=3`) | 1 | **PASS (`lp_match=True`)** | `38.26 tok/s` | `38.05 tok/s` | `-0.55%` |
| `greedy_t0` (`T=0.0` regression) | 1 | **PASS (`9d51f1c8...`)** | `51.42 tok/s` | `51.43 tok/s` | `+0.02%` |

- **Memory & Swap**: `asus` `MemAvail = 7.29 GiB`, `msi` `MemAvail = 7.59 GiB` (`+0.00 MiB/rank` vs `SAMP=0`), **`0.0 MiB` swap growth** on both nodes.
- **Bandwidth Ceiling Note**: On `golden-v2` (`~55 ms` speculative step), `-1.137 ms / 55 ms = +2.07%` matches the GB10 memory-bandwidth limit between BF16 (`662 MB`) and INT8 (`331 MB`) head weights.

### 2.5 Full Official `S2-5` Physics Throughput Matrix (Live `V1.51` vs. `V1.5`)

Receipt: [`reports/receipts/v3_6/s2_5_throughput_matrix_receipt.json`](receipts/v3_6/s2_5_throughput_matrix_receipt.json) (same `s2_smoke_and_bench.py` harness & prompts as `V1.5`, live `dsv41-tf-surgical:v3-6-cert-t` with Vision sidecar + Plan B ON):

| `S2-5` Cell (`512` tok/stream) | `TensorFold V1.5` | **`TensorFold V1.51`** | Delta |
|---|---:|---:|---:|
| Prose `T=0.0` `c=1 / c=2 / c=4` | `42.56 / 57.07 / 85.67 tok/s` | **`42.64 / 57.32 / 85.89 tok/s`** | `+0.2% / +0.4% / +0.3%` |
| Prose `T=0.7` `c=1 / c=2 / c=4` | `40.30 / 53.51 / 84.08 tok/s` | **`44.52 / 54.45 / 86.80 tok/s`** | **`+10.5% / +1.8% / +3.2%`** |
| Code `T=0.0` `c=1 / c=2 / c=4` | `58.69 / 75.47 / 108.23 tok/s` | **`58.75 / 75.83 / 108.37 tok/s`** | `+0.1% / +0.5% / +0.1%` |
| Code `T=0.7` `c=1 / c=2 / c=4` | `47.66 / 72.16 / 97.80 tok/s` | **`54.28 / 84.69 / 100.94 tok/s`** | **`+13.9% / +17.4% / +3.2%`** |
| `S2-5` Mean Decode vs. `vLLM V1` | `1.523×` | **`1.611×`** | **`+5.8%`** |
| In-Prompt Code Edit Prediction (`337` lines) | `156.46 tok/s` (`edits_ok=True`) | **`155.44 tok/s`** (`edits_ok=True`) | Parity |
| Cold Uncached Prefill (`32K` / `256K`) | `2,372 / 2,138 tok/s` (`2.025×`) | **`2,398 / 2,138 tok/s`** (`2.047×`) | `+1.1%` / Parity |
| Post-`256K` `MemAvailable` & Swap | `asus 5.30 / msi 4.58 GiB`, `0` swap | **`asus 5.71 / msi 5.75 GiB`**, **`0.0 MiB` swap** | **PASS** |

---

## 3. Path 1 — Phase 3 `Step 3-0` Tree Attention Pre-Probe & Kill-Gate (`NO-GO`)

Before modifying attention CUDA kernels (`attn_cuda.cu`, `attn_split.cuh`, `cuda_kv.zig`, `rowtab.zig`), we measured both real DSpark multi-branch acceptance (`TF_DSV41_TREE=0/2/4` via exact `draft/branches.zig`) and real same-prefix sibling MoE row cost (`SLOTS=4` concurrent same-prefix vs. identical-token vs. disjoint-prompt batches) directly on 2×GB10:

1. **Measured MoE Sibling Row Cost (2×GB10 `TP=2`, `R=4 -> R=8`)**:
   - `100%` identical tokens (non-MoE lower bound): **`+0.38 ms/row`** (`46.58 -> 47.96 ms`)
   - **Same-prefix siblings** (exact tree-sibling MoE sharing): **`+2.29 ms/row`** (`46.58 -> 55.69 ms`, **`-39%`** cheaper than disjoint prompts)
   - Disjoint prompts (zero sibling sharing): **`+3.75 ms/row`** (`46.58 -> 61.12 ms`)
   - 3-way same-prefix siblings (`R=4 -> R=9`): **`+3.14 ms/row`** vs. 3-way disjoint **`+5.01 ms/row`**
2. **Apples-to-Apples Net Speedup Ceiling vs. `+8%` Kill-Gate**:

| Domain & Regime | Baseline `T0` (`E`, `R`) | Selective Tree `T4_half` (`E`, `ΔE`) | Single-Fwd @ Real `2.29 ms/sib` (with 3B `0 ms` draft) | Single-Fwd @ Real `2.29 ms/sib` (3A `+1.8 ms` draft) | Kill-Gate (`>= +8%`) |
|---|---|---|---|---|---|
| Prose (`T=0.7, p=0.90`) | `1.801`, `2.50` | `1.879` (`+4.36%`) | **`+1.14%`** | `-2.43%` | **NO-GO** |
| Prose (`T=0.0` greedy) | `1.824`, `2.43` | `1.925` (`+5.59%`) | **`+1.46%`** | `-2.11%` | **NO-GO** |
| Code (`T=0.7, p=0.90`) | `2.433`, `3.37` | `2.615` (`+7.50%`) | **`+1.82%`** | `-1.39%` | **NO-GO** |
| Code (`T=0.0` greedy) | `2.611`, `3.55` | `2.884` (`+10.47%`) | **`+4.60%`** | `+1.36%` | **NO-GO** |
| Structured (`T=0.7, p=0.90`) | `2.463`, `3.41` | `2.542` (`+3.19%`) | **`+0.87%`** | `-2.40%` | **NO-GO** |
| Structured (`T=0.0` greedy) | `3.246`, `4.22` | `3.492` (`+7.57%`) | **`+0.55%`** | `-2.36%` | **NO-GO** |

**Decision**: On a 256-expert top-8 sparse MoE on GB10 (`273 GB/s`), `+2.29 ms/row` (`+4.6%` of a `49 ms` step per added sibling row) absorbs nearly all of DSpark's sibling acceptance gain. Per the Step 3-0 Kill-Gate (`>= +8%`), Single-Forward Tree Attention is stopped cleanly without modifying production attention/KV kernels.
