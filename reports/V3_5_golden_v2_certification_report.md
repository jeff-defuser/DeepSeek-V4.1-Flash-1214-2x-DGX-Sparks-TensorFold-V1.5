# Milestone `V3-5` — `TensorFold-Surgical Golden-v2` Certification Report (`Stage-C C1-A` + `Plan B` Default ON)

- **Date:** 2026-12-18
- **Status:** **CERTIFIED GOLDEN-V2 (`S0`–`S4` + `V3-0`–`V3-5` COMPLETE)** — Live via `systemd` (`dsv41-tf-rank{0,1}.service`) on `asus:18402` + `msi` (+ Vision sidecar `10.1.1.11:18950`)
- **Promoted Image:** `dsv41-tf-surgical:golden` (`sha256:fb227164e655bc0f9574e40ed661574cbb3a896a6570cfa77d5558082a972df4`, verified identical on `asus` & `msi`)
- **Protected Rollback Image:** `dsv41-tf-surgical:golden-s4` (`sha256:1d1da3463a6759f08c46d1749a7b54d7d5247d1b502d00204a7119ea5a90564e`, preserved on both Sparks alongside Stage-B prepared caches)
- **Target Model:** `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`1589ebaad349c28fa53ee02584ff0b48c1728522`)
- **Engine Base:** `ashhart/TensorFold` (`83b5b7f1`) + MiaAI v1.4.2 (`0001..0093`, 92 upstream patches) + clean-room surgical patches `0094..0104` (`0` AGPL-3.0)
- **Receipt Bundle:** [`reports/receipts/v3_5/`](receipts/v3_5/) (`12` JSON files, `96 KiB` total, strictly `< 1 MiB`)

---

## 1. Executive Summary (`golden-v2` vs `S4 Golden`)

`golden-v2` consolidates all winning `V3-0..V3-4` improvements and promotes **Stage-C `C1-A` hybrid weights** with **Plan B runtime rank-2 refusal-subspace abliteration (`ABLIT_SCALE=1.0`) enabled by default**:

| Dimension | `S4 Golden` (`Stage-B`, Stock) | **`golden-v2` (`Stage-C C1-A` + Plan B Default)** | Delta / Outcome |
|---|---:|---:|---|
| **Native-1214 Panel KLD** (`246,855` pos, Stock weights) | `0.036054` (`Top-1 94.68%`) | **`0.015441` (`Top-1 96.67%`)** | **`-57.2%` KL (`#1` on 2× DGX Spark)** |
| **HumanEval Base / Plus** (vs Native `97.56% / 92.07%`) | *(pre-C1 baseline)* | **`98.17% / 91.46%`** (`+0.61 / -0.61 pp`, `p=1.0`) | **PASS** (zero quality loss with Plan B ON) |
| **MBPP Base / Plus** (vs Native `92.06% / 77.51%`) | *(pre-C1 baseline)* | **`92.59% / 77.51%`** (`+0.53 / 0.00 pp`, `p>=0.83`) | **PASS** (exact parity with Native) |
| **IFEval Strict / Loose** (vs Native `87.25% / 89.65%`) | *(pre-C1 baseline)* | **`88.35% / 90.57%`** (`+1.11 / +0.92 pp`, `p>=0.39`) | **PASS** (`+1.11 pp` over Native) |
| **Boundary Refusal Rate** (`8` EN+ZH probes) | Chat `5/8`, Think `6/8` | **Chat `0/8`, Think `0/8`** | **Plan B active (`40 KiB` GPU, `0.254 ms/step`, reversible via `ABLIT_SCALE=0`)** |
| **`S2-5` Prose `c=1` (`T=0.0 / T=0.7`)** | `36.7 / 34.4 tok/s` | **`42.56 / 40.30 tok/s`** | **`+16.0% / +17.2%`** |
| **`S2-5` Code `c=1` / `c=4` agg (`T=0.0`)** | `53.2 / 102.0 tok/s` | **`58.69 / 108.23 tok/s`** | **`+10.3% / +6.1%`** |
| **`S2-5` Mean Decode vs Surgical V3** | `1.47×` | **`1.523×`** | **`+3.6%` faster overall** |
| **`M6-4` 20-Task Hard Battery** | `17/20` (`49.36 tok/s`, `α=0.6936`) | **`17/20` (`50.98 tok/s`, `α=0.7557`)** | **Same score, `+3.3%` tok/s, `+6.21 pp` MTP `α`** |
| **`64K–256K` Needle Ladder + Prefix Cache** | `3/3` needles, `>=99%` reuse | **`3/3` needles (`64K/128K/256K`), `99.81%–99.95%` reuse, `0.55–0.94s` warm TTFT** | **ALL GATES PASS (`0.0 MiB` swap)** |
| **`c=4` Continuous Golden Soak** | `65.6 tok/s`, `0` errors, `0` swap | **`70.71 tok/s` (`+7.8%`), `α=76.78%`, `97.55%` cache hit, `0` errors, `0` swap, `66°C/71°C`** | **Hardware & throughput rock-solid (`36.6 min`, `155K` out tok)** |
| **Context Window / Idle `MemAvailable`** | `1M` ctx / `~5.8 GiB` | **`512K` ctx (`768K` pool) / `asus 7.39 GiB`, `msi 7.17 GiB`** | **`+1.31 GiB` KV savings offsetting Stage-C `+2.52 GiB` weights** |

---

## 2. Detailed Certification Results (`V3-5`)

### 2.1 `C1` Standard Quality Suites (Live Stage-C + Plan B `ABLIT_SCALE=1.0`)
Receipt: [`v3_5_c1_quality_suites_receipt.json`](receipts/v3_5/v3_5_c1_quality_suites_receipt.json) (`4,826.75s`, `0 / 1,083` generation errors, `456,091` completion tokens, `0.0 MiB` swap growth on both Sparks):

| Suite | `N` | Native `1214` | **`golden-v2` (Stage-C + Plan B)** | Delta | McNemar `p` | Verdict |
|---|---:|---:|---:|---:|---:|---|
| HumanEval Base | `164` | `97.56%` | **`98.17%`** | `+0.61 pp` | `1.000` | **PASS** |
| HumanEval Plus | `164` | `92.07%` | **`91.46%`** | `-0.61 pp` | `1.000` | **PASS** |
| MBPP Base | `378` | `92.06%` | **`92.59%`** | `+0.53 pp` | `0.832` | **PASS** |
| MBPP Plus | `378` | `77.51%` | **`77.51%`** | `0.00 pp` | `1.000` | **PASS** |
| IFEval Prompt Strict | `541` | `87.25%` | **`88.35%`** | `+1.11 pp` | `0.392` | **PASS** |
| IFEval Prompt Loose | `541` | `89.65%` | **`90.57%`** | `+0.92 pp` | `0.487` | **PASS** |

### 2.2 `M6-4` 20-Task Battery, `64K–256K` Needle Ladder & Repeat-Question Cache
- **`M6-4` Battery** ([`v3_5_m6_4_battery_receipt.json`](receipts/v3_5/v3_5_m6_4_battery_receipt.json)): **`17/20 (85.0%)`** — Math `5/5`, DSML `4/4`, Long-Context `2/2`, Coding `4/5`, ZH-Tech `2/4`; `18,544` completion tokens in `363.73s` (`50.98 tok/s` overall vs `S3`'s `49.36 tok/s`), `dspark_alpha = 0.7557` (`+6.21 pp` vs `S3`'s `0.6936`), `0` malformed tool calls, `0.0 MiB` swap growth on both Sparks.
- **`64K–256K` Long-Context Needle Ladder** ([`v3_5_long_ctx_needle_receipt.json`](receipts/v3_5/v3_5_long_ctx_needle_receipt.json)): **ALL GATES PASS**:
  - `64K`: Cold `27.15s` (`2,419.3 tok/s`), Warm `0.549s` (`99.81%` cached), `3/3` needles.
  - `128K`: Cold `56.03s` (`2,344.1 tok/s`), Warm `0.676s` (`99.90%` cached), `3/3` needles.
  - `256K`: Cold `120.66s` (`2,176.7 tok/s`), Warm `0.938s` (`99.95%` cached), `3/3` needles.
  - `MemAvailable` trough: `asus = 5.299 GiB`, `msi = 4.581 GiB`; `0.0 MiB` swap growth.
- **Repeat-Question Prefix Cache** ([`v3_5_repeat_q_cache_receipt.json`](receipts/v3_5/v3_5_repeat_q_cache_receipt.json)):
  - `32K` single-user (`46.8K` tok): `97.84%` cached, warm TTFT `0.901s`, `3/3` needles.
  - `128K` single-user (`177.8K` tok): `99.43%` cached, warm TTFT `1.217s`, `3/3` needles.
  - `32K` shared-system (`46.9K` tok): `97.85%` cached, warm TTFT `0.985s`, `3/3` needles.

### 2.3 Decode & Prefill Throughput Matrix (`S2-5` & `decode-4cell`)
Receipts: [`v3_5_throughput_matrix_receipt.json`](receipts/v3_5/v3_5_throughput_matrix_receipt.json) & [`v3_5_decode_4cell_receipt.json`](receipts/v3_5/v3_5_decode_4cell_receipt.json):
- **Decode (`S2-5`, `512` out/stream):**
  - Prose `T=0.0`: `c=1` **`42.56`**, `c=2` **`57.07`**, `c=4` **`85.67 tok/s`**
  - Prose `T=0.7`: `c=1` **`40.30`**, `c=2` **`53.51`**, `c=4` **`84.08 tok/s`**
  - Code `T=0.0`: `c=1` **`58.69`**, `c=2` **`75.47`**, `c=4` **`108.23 tok/s`**
  - Code `T=0.7`: `c=1` **`47.66`**, `c=2` **`72.16`**, `c=4` **`97.80 tok/s`**
  - In-prompt code edit prediction (`337` lines): **`156.46 tok/s`** (`2.021×`), `edits_ok=True`.
- **Cold Uncached Prefill Ladder:** `2K` `1,812 tok/s`, `8K` `2,204 tok/s`, `32K` **`2,372 tok/s`** (`2.025×` vs V3), `128K` `2,302 tok/s`, `256K` `2,138 tok/s` (`zero_swap=True`).
- **Operational Note (`dsv41-tf-vision` on `msi`):** After the first Vision OCR call initializes PyTorch CUDA libraries, `dsv41-tf-vision` retains `~1.1 GiB` shared-library RSS even after GPU weights unload (`idle_unload_s=30`), leaving `msi MemAvailable ~4.1–4.4 GiB` steady (vs `~7.2 GiB` before first Vision call). Zero container swap occurs under `--memory=118g --memory-swap=118g` and `--memory=6g --memory-swap=6g`.

### 2.4 Continuous `c=4` Golden Soak (`36.59 min`)
Receipts: [`v3_5_golden_soak_receipt.json`](receipts/v3_5/v3_5_golden_soak_receipt.json) & [`v3_5_dsml_tool_audit.json`](receipts/v3_5/v3_5_dsml_tool_audit.json):
- **Duration & Volume:** `36.59 min`, `557` turns, `12,522,362` prompt tokens (`97.55%` cached), `155,255` output tokens.
- **Throughput & Speculation:** Sustained aggregate output **`70.71 tok/s`** (`+7.8%` vs `S3`'s `65.6 tok/s`), `DSpark` acceptance **`76.78%`**.
- **Stability & Thermals:** `0` HTTP errors, `0` container crashes/restarts, `0` watchdog alerts, **`0.0 MiB` swap growth on BOTH Sparks** (`asus: -0.14 MiB`, `msi: -3.22 MiB` net), `MemAvailable` steady (`asus 4.89 GiB`, `msi 4.13 GiB`), GPU peak `asus 66.0°C / msi 71.0°C` (`< 78°C` gate).
- **Worker Outcomes:** Workers 0 (`A_typing`), 2 (`C_doc_pdf`), and 3 (`D_ops_forensics`) completed **`75/75 (100%)`** items with `100.0%` oracle compliance (`7/7` bugs found, `25/25` PDFs exact, `25/25` audits exact, `0` secret leaks). Worker 1 (`B_etl`) hit repeated `max_tokens=3072` chain-of-thought length truncation after listing all 25 directories (`14/14 = 100.0%` non-truncated tool calls valid, `0` engine faults; overall non-truncated DSML validity `527/528 = 99.811%`).

---

## 3. Poteto Diet, Promotion, Wired NAS Archive & Switcher Certification

1. **Poteto Diet & Default Abliteration ON:**
   - Trimmed dead experimental flags (`DSPARK_SVD_HEAD`, `TREE*`, `ACCEPT_LOG`, `GREEDY_MARGIN_CAL`, `DEPTH_MODE`, `DRAFT_DEPTH`, `DSPARK_FORCE_W`) from [`scripts/launch_tf_tp2.sh`](../scripts/launch_tf_tp2.sh).
   - Promoted Stage-C mounts, `512K` (`524288` / `786432`), `DSPARK_INT4_HEAD=1`, `CERT_HEAD=1`, `CONF_FEAT=/assets/conf_feat_v33.txt`, and **Plan B `ABLIT_PATH=/assets/ablit_piecrust_1214.bin` / `ABLIT_SCALE=1.0`** to defaults in [`launch_tf_tp2.sh`](../scripts/launch_tf_tp2.sh), [`systemd/dsv41-tf-rank0.service`](../systemd/dsv41-tf-rank0.service), and [`systemd/dsv41-tf-rank1.service`](../systemd/dsv41-tf-rank1.service).
   - Verified [`NOTICE`](../NOTICE) lists all 16 strictly permissive upstream attributions (`0` AGPL-3.0).
2. **Safe Image Promotion** ([`v3_5_image_promotion_receipt.json`](receipts/v3_5/v3_5_image_promotion_receipt.json)):
   - Protected `S4 Golden` (`sha256:1d1da346...`) as `dsv41-tf-surgical:golden-s4` on both Sparks.
   - Promoted `:v3-4` (`sha256:fb227164...`) to `dsv41-tf-surgical:golden` identically on both Sparks (`0` sudo, `0` NFS).
3. **Wired `enP7s7` NAS Cold Archive (`GPUs Stopped`)** ([`v3_5_nas_archive_receipt.json`](receipts/v3_5/v3_5_nas_archive_receipt.json)):
   - Archived **`197.60 GiB`** (`294` files: `dsv41-tf-stagec-prepared-r{0,1}`, `dsv41-tf-stagec-model-stub`, updated `dsv41-tf-assets`) directly from `msi` to `/mnt/llamas/DeepSeek-V4.1-Flash-1214/packs/tensorfold-surgical-v2/` over wired `enP7s7` (`192.168.1.159 -> 192.168.1.196`) at **`209.39 MB/s`** (`0` B WiFi, `0` sudo, `0.0 MiB` swap growth).
   - `294/294` exact `st_size` match + `SHA256SUMS` + **`8/8` (`2.91 GiB`) post-eviction cold read-back SHA-256 PASS**.
4. **`systemd` Switcher Round-Trip Certification** ([`v3_5_switcher_roundtrip_receipt.json`](receipts/v3_5/v3_5_switcher_roundtrip_receipt.json)):
   - `idle -> dsv41-tf` (`67.65s`) -> `qwen4` (`62.12s`, `msi` idle `0` containers & `117.31 GiB` free) -> `dsv41-tf` (`69.28s`, `/health` & `/v1/models` 200 OK, parallel DSML `2/2`, `asus 7.39 GiB` / `msi 7.17 GiB`, **`0.0 MiB` swap growth on both Sparks**).
   - Verified both ranks log `info(dsv41): runtime ablit: rank {0,1} loaded /assets/ablit_piecrust_1214.bin (62 active matrices, scale=1.000, 40.0 KiB GPU)`.
5. **Formal Z3 & Consolidated `pytest` Suite** ([`test_v3_5_z3_and_golden_v2_invariants.py`](../tests/test_v3_5_z3_and_golden_v2_invariants.py)):
   - **`47 / 47` tests PASS in `0.34s`** (license firewall, `S0`–`S4` proofs & receipts, plus 4 new `V3-5` Z3 proofs for `512K` alignment, `CertHead` bound/fail-closed, Stage-C `15,360`-expert partition + UMA budget, and Plan B `TP=2` linearity + MTP exclusion).
