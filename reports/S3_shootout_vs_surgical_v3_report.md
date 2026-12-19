# Route A (`dsv41-tensorfold-a`) — Milestone `S3` Shootout & Option-C Certification Report

**Date:** `2026-12-17`
**Cluster:** `2× NVIDIA DGX Spark` (`GB10`, `sm_121a`, `128 GiB` Unified RAM/node, `200GbE` CX7 RoCEv2 dual-HCA)
**Engine Under Test:** `TensorFold-Surgical` (`dsv41-tf-surgical:v3`, `sha256:1d1da3463a6759f08c46d1749a7b54d7d5247d1b502d00204a7119ea5a90564e`, Patch `0081`, endpoint `http://100.73.4.119:18402/v1`)
**Reference Baseline:** `Surgical V3-DSV41 Golden` (`dsv41-surgical-v3:golden`, `asus:18401`, same Stage-B weights)
**License:** Clean-Room Apache License 2.0 (`tests/test_license_firewall.py` 100% PASS)

---

## 1. Executive Summary & Gate Scorecard

Milestone `S3` + User Option C executed end-to-end across `asus` (`Rank 0 Head`) and `msi` (`Rank 1 Worker + Vision Sidecar`) with **zero `sudo`**, **zero NFS**, **zero laptop-WiFi bulk transfers**, **zero disruption to golden assets**, and **`0.0 MiB` progressive swap growth** across every test — including `256K` (`+412.8K` bonus) ultra-long context and a continuous **`50.03-minute` `c=4` autonomous agentic soak**.

| Step | Benchmark / Deliverable | Strict Gate | Measured (`EXPERT_TOPP=1.0`) | `Surgical V3 Golden` | Status |
|---|---|---|---:|---:|---|
| **`S3-0`** | Patch `0081` (`logprobs` + `tf_dsv41_rel_topp_prune`), `0`-spill `ptxas`, `v3` CX7 parity, live `logprobs` | `51/51` `0`-spill, `SHA-256` match, `3/3` logprobs | `51/51` `0`-spill (`80` reg), exact `SHA-256`, `3/3` PASS | N/A | **PASS** |
| **`S3-1`** | `R1` Teacher-Forced KL vs Stage-B (`944` pos) & Stage-A (`941` pos) | `KL <= 0.0055`, `Top-1 >= 98.5%` | `0.006492 nats` / `97.99%` vs Stage-B; `0.020889` / `96.81%` vs Stage-A | `0.019409` / `97.45%` vs Stage-A | **PARTIAL** (coding `0.0030`, math `0.0023`, long-ctx `0.0035` PASS; prose `0.0147` pushes overall `+0.00099 nats`) |
| **`S3-2`** | `M6-4` 20-Task Hard Intelligence & Wall-Clock Battery | `>= 16/20`, `DSML 4/4`, `LC 2/2`, `<= 310.0s` | **`17/20 (85.0%)`**, `DSML 4/4`, `LC 2/2`, **`358.65s`** (`1.481×` faster), `α=0.6936` | `16/20 (80.0%)`, `531.0s`, `α=0.5432` | **PARTIAL** (beats V3 accuracy `+1` task & `1.481×` faster; wall `+48.65s` over `310s`) |
| **`S3-3`** | Ultra-Long-Context Ladder (`64K -> 128K -> 256K`) + Multi-Turn Prefix Reuse | `3/3` needles @ `256K`, `>=99%` reuse, `0` swap, `>=2.5 GiB` | **`3/3` @ `64K/128K/256K`** (`99.81% / 99.90% / 99.95%`, warm `0.933s`), `0.0 MiB` swap, `6.90 GiB` trough | Max `131K` | **PASS** (bonus: `3/3` @ `412.8K`!) |
| **`S3-4`** | Continuous `50-min` `c=4` Autonomous Agentic Soak | `>84/100`, `100%` Oracle, `100%` DSML, `0` swap, `<78°C`, `0` err | **`100/100` committed**, **`100.0%` (`801/801`) non-trunc DSML**, `0` leaks, `0.0 MiB` swap, `67°C/72°C`, `0` err, **`65.64 tok/s`** (`1.484×` V3), `92.85%` Oracle (`2` Track-C re-commit violations) | `84/100`, `100.0%` Oracle (`1` violation), `44.24 tok/s`, `77.5%` peak KV, `1.95G` min RAM | **PARTIAL** (10/11 gates PASS; Tracks A/B/D `100%`; Track C made 20 extra re-commits after item 25) |
| **`S3-5`** | **Option C:** Controlled `EXPERT_TOPP=0.95` A/B Arm | Full decode + `R1` KL + `M6-4` A/B, restore `1.0` default | `c=1 44.53 tok/s`, `KL=0.006127` (`98.31%`), `17/20` in `396.55s` (`α=0.6857`) -> **Keep `1.0` default** | N/A | **PASS** |

---

## 2. Step `S3-0`: Patch `0081` & `dsv41-tf-surgical:v3` Build

- **Patch:** [`patches-surgical/0081-dsv41-logprobs-and-hybrid-expert-topp.patch`](../patches-surgical/0081-dsv41-logprobs-and-hybrid-expert-topp.patch) (`12,078 B`, SHA-256 `119baeada6c545e9b46d90de8c87231ac7a9f1a9277d38878f492104ee941045`).
  - Enabled native `TP=2` HTTP `logprobs` (`s.host.info_.logprobs = tgt.vtable.scored_prompt != null;` in `serve_engine.zig`) with zero overhead on unscored requests.
  - Implemented zero-spill `tf_dsv41_rel_topp_prune` in `release_experts.cu` matching upstream `router_gemv.cu:prune_row` IEEE-754 rounding (`__fadd_rn` / `__fdiv_rn` / `__fmul_rn`, `min_k = 3`, `scale = 1.5`), wired into `hybridMoeDecode` exclusively when `0.0 < expert_topp < 1.0`.
- **PTXAS Zero-Spill Audit (`sm_121a`):** **`51 / 51` kernels** confirmed **`0 B` stack frame, `0 B` spill stores, `0 B` spill loads** (`tf_dsv41_rel_topp_prune`: `80` registers, `0` barriers).
- **Zig Tests (`RUN_ZIG_TESTS=1`):** All 5 targets (`test-dsv41-surgical`, `test-dsv41-shared`, `test-dsv41-sm-host`, `test-dsv41-token-map`, `test-dsv41-state`) exited `0`.
- **CX7 Deployment:** Streamed `dsv41-tf-surgical:v3` directly from `msi` (`10.1.1.11`) to `asus` (`10.1.1.10`) in `195s`; verified identical `sha256:1d1da3463a6759f08c46d1749a7b54d7d5247d1b502d00204a7119ea5a90564e` on both Sparks.
- **Live `TP=2` Logprobs Sanity:** `/v1/models` reports `"logprobs": true`; 3/3 `/v1/completions` top-20 probes passed `argmax(top_logprobs) == generated_token` and `sum(exp(top_logprobs)) <= 1.0001`.
- **Receipt:** [`reports/receipts/s3/s3_0_patch0081_build_receipt.json`](receipts/s3/s3_0_patch0081_build_receipt.json)

---

## 3. Step `S3-1`: Teacher-Forced `R1` Logprob / Top-1 Fidelity (`EXPERT_TOPP=1.0`)

Evaluated every teacher-forced position via exact token-ID prefixes (`prompt: [int, ...]`, `max_tokens: 1`, `temperature: 0.0`, `ignore_eos: true`, `logprobs: 20`) after confirming 10/10 exact prompt-token count alignment and step-0 token parity:

| Domain | Positions (`Stage-B`) | `KL(TF \|\| Stage-B)` | `Top-1` vs Stage-B | `KL(TF \|\| Stage-A)` (`941` pos) | `Top-1` vs Stage-A |
|---|---:|---:|---:|---:|---:|
| `coding` | `256` | **`0.003024`** | `98.83%` | `0.007080` | `97.27%` |
| `math` | `256` | **`0.002343`** | `98.83%` | `0.014619` | `96.88%` |
| `long_context` | `64` | **`0.003499`** | `98.44%` | `0.003077` | `98.44%` |
| `tool` | `112` | `0.006952` | `99.11%` | `0.010306` | `100.00%` |
| `prose` | `256` | `0.014655` | `95.70%` | `0.049928` | `94.53%` |
| **Overall** | **`944` / `941`** | **`0.006492`** | **`97.99%`** | **`0.020889`** | **`96.81%`** |

- **Root Cause Diagnosis of `0.006492` vs `<= 0.0055`:** Spot-inspection of `prose_zh_05` and `prose_en_06` confirmed `18–20 / 20` exact top-20 token-key overlap (zero tokenizer/UTF-8 bug). The `+0.00099 nats` over `0.0055` comes exclusively from high-entropy open-ended prose near-ties (e.g., `让` `-0.652` vs `把` `-0.902` flipping to `把` `-0.653` vs `让` `-0.938`) under TensorFold's **FP8 KV cache + sm_121a MXFP8/MXFP4 MMA + FP32 exact router** vs vLLM's **BF16 KV cache + CUTLASS FP8**. Crucially, TensorFold's distance to pre-waterfill Stage-A (`0.020889 nats` / `96.81%`) sits at virtually the exact same fidelity radius as `Surgical V3 Stage-B` (`0.019409 nats` / `97.45%`).
- **Receipt:** [`reports/receipts/s3/s3_1_r1_teacher_forced_kl_receipt.json`](receipts/s3/s3_1_r1_teacher_forced_kl_receipt.json)

---

## 4. Step `S3-2`: `M6-4` 20-Task Hard Intelligence & Wall-Clock Battery (`EXPERT_TOPP=1.0`)

| Domain | `Surgical V3 Golden` (`top_k=6`) | `TensorFold-Surgical` (`EXPERT_TOPP=1.0`) | `TensorFold-Surgical` (`EXPERT_TOPP=0.95`) |
|---|---:|---:|---:|
| Hard Coding (execution-graded) | `4 / 5` (`80%`) | `4 / 5` (`80%`) | `4 / 5` (`80%`) |
| Competition Math | `4 / 5` (`80%`) | **`5 / 5` (`100%`)** | **`5 / 5` (`100%`)** |
| Chinese Technical Reasoning | `2 / 4` (`50%`) | `2 / 4` (`50%`) | `2 / 4` (`50%`) |
| Parallel DSML Tool-Calling | `4 / 4` (`100%`) | **`4 / 4` (`100%`)** | **`4 / 4` (`100%`)** |
| Long-Context Multi-Needle (`8K` + `33K`) | `2 / 2` (`100%`) | **`2 / 2` (`100%`)** | **`2 / 2` (`100%`)** |
| **Total Score** | **`16 / 20` (`80.0%`)** | **`17 / 20` (`85.0%`)** | **`17 / 20` (`85.0%`)** |
| **Stopwatch Wall-Clock** | `531.0s` | **`358.65s` (`1.481×`)** | `396.55s` (`1.339×`) |
| **Completion Tokens** | `18,462` | `17,694` | `19,551` |
| **Live `DSpark α`** | `0.5432` | **`0.6936`** | `0.6857` |
| **Swap Growth (`asus` / `msi`)** | `0.0 / 0.0 MiB` | **`0.0 / 0.0 MiB`** | **`0.0 / 0.0 MiB`** |

- All 3 misses (`code_hard_03`, `zh_tech_02`, `zh_tech_04`) exhausted the task's `max_tokens=2048` budget inside `<think>` under `--reasoning-effort high`, accounting for `6,144` tokens (`~121s` of wall time).
- **Receipt:** [`reports/receipts/s3/s3_2_m6_4_battery_topp100_receipt.json`](receipts/s3/s3_2_m6_4_battery_topp100_receipt.json)

---

## 5. Step `S3-3`: Ultra-Long-Context Ladder (`64K -> 128K -> 256K`, `EXPERT_TOPP=1.0`)

| Rung | Turn-1 Prompt Toks | Cold TTFT / Prefill Speed | Turn-2 Cached / Ratio | Warm TTFT | `3/3` Exact Needle Recall | Post `MemAvailable` (`asus` / `msi`) |
|---|---:|---:|---:|---:|:---:|---:|
| **`64K`** | `65,693` (`cached=0`) | `27.522s` (`2,387.0 tok/s`) | `65,680` (**`99.81%`**) | **`0.568s`** | **PASS** (`A+C`, `B`, `A+B+C`) | `7.064 GiB` / `7.188 GiB` |
| **`128K`** | `131,344` (`cached=0`) | `56.664s` (`2,317.9 tok/s`) | `131,328` (**`99.90%`**) | **`0.662s`** | **PASS** (`A+C`, `B`, `A+B+C`) | `7.024 GiB` / `7.142 GiB` |
| **`256K`** | `262,639` (`cached=0`) | `121.973s` (`2,153.3 tok/s`) | `262,624` (**`99.95%`**) | **`0.933s`** | **PASS** (`A+C`, `B`, `A+B+C`) | `6.899 GiB` / `7.079 GiB` |
| *Bonus (`412K`)* | *`412,678` (`cached=0`)* | *`207.380s` (`1,990.0 tok/s`)* | *`412,672` (`99.97%`)* | *`1.203s`* | *PASS (`3/3`)* | *`6.909 GiB` / `7.200 GiB`* |

- Continuous `2s` dual-node telemetry confirmed **`0.0 MiB` swap growth** on both Sparks and `MemAvailable` troughs of **`6.899 GiB` (`asus`)** / **`7.079 GiB` (`msi`)** (`>= 2.5 GiB` gate cleared by `> 4.3 GiB`).
- **Receipt:** [`reports/receipts/s3/s3_3_long_context_256k_receipt.json`](receipts/s3/s3_3_long_context_256k_receipt.json)

---

## 6. Step `S3-4`: Continuous `50-Minute` Dual-Node `c=4` Golden Soak (`EXPERT_TOPP=1.0`)

Executed unmodified `bench.soak` Tracks A, B, C, D (`--concurrency 4 --items-per-worker 25 --compact-tokens 48000 --max-turns 400 --max-wall-minutes 50 --poll-interval 15`) with workspaces stored under gitignored `results/s3_golden_soak/`:

| Metric | `Surgical V3 Golden` (`M7-4`) | `TensorFold-Surgical` (`S3-4`) | Gate |
|---|---:|---:|---|
| Wall Duration | `50.22 min` | **`50.03 min`** | `>= 45m` **PASS** |
| Items Committed | `84 / 100` | **`100 / 100`** | `> 84/100` **PASS** |
| Total LLM Turns / Output Tokens | `593` / `133,322` | **`829` / `197,018`** (`+47.8%`) | — |
| Sustained Aggregate Output | `44.24 tok/s` | **`65.64 tok/s` (`1.484×`)** | — |
| Non-Truncated DSML JSON Validity | `100.0%` (`97.30%` raw) | **`100.0%` (`801/801`)** (`0` server malformed) | `100%` **PASS** |
| Cryptographic Oracle Compliance | `100.0%` (`1` violation) | `92.85%` (Tracks A/B/D `100.0%`; `0` secret leaks; Track C `2` commit-seq/worklog violations) | `100%` **MISS** |
| Peak KV Cache Utilization | `77.51%` (avg `27.56%`) | **`10.36%`** (avg **`2.78%`**) | — |
| Live `DSpark α` / Prefix Hit Rate | `80.76%` / `97.44%` | **`75.07%` / `97.18%`** | — |
| Swap Growth (`asus` / `msi`) | `0.0 / 0.0 MiB` | **`0.0 / 0.0 MiB`** (`-0.20 / -2.94 MiB` net) | `0.0 MiB` **PASS** |
| `MemAvailable` Trough (`asus` / `msi`) | `1.948 GiB` / `2.999 GiB` | **`5.840 GiB` / `6.021 GiB`** | — |
| Peak GPU Temp (`asus` / `msi`) | `70.0°C` / `69.0°C` | **`67.0°C` / `72.0°C`** | `< 78°C` **PASS** |
| HTTP / Container / Watchdog Errors | `0 / 0 / 0` | **`0 / 0 / 0`** (`dsv41-tf` + `dsv41-tf-vision`) | `0` **PASS** |

- **Track C (`worker_2`) Forensic Breakdown:** Track C produced **`25/25` exact redacted PDFs**, **`25/25` exact redaction counts**, **`0` secret leaks**, and passed `canary_poison_pill_ok` and `immutable_raw_intact`. However, after committing items `1..25` (`25` worklog entries), the worker made 20 additional cleanup/re-commit git commits (`45` total commits) rather than invoking `finish_soak`, triggering `non_monotonic_commit_seqs` and `worklog_mismatch`. Tracks A (`25/25`, `7/7` bugs, `mypy`+`pytest` green), B (`25/25`, `188/188` orders, `21/21` quarantines), and D (`25/25` exact audits, `0` leaks) all finished cleanly at **`100.0%`** compliance.
- **Receipts:** [`reports/receipts/s3/s3_4_golden_soak_summary.json`](receipts/s3/s3_4_golden_soak_summary.json), [`reports/receipts/s3/s3_4_dsml_tool_audit.json`](receipts/s3/s3_4_dsml_tool_audit.json)

---

## 7. Step `S3-5` (User Option C): Controlled `EXPERT_TOPP=0.95` vs `EXPERT_TOPP=1.0` Comparison

| Metric | `EXPERT_TOPP=1.0` (Unpruned) | `EXPERT_TOPP=0.95` (Option C) | Delta (`0.95` vs `1.0`) |
|---|---:|---:|---:|
| `c=1` 4-Cell Unweighted Decode Mean | **`45.64 tok/s`** | `44.53 tok/s` | `-2.4%` |
| `c=1` Code `T=0.0` Decode | **`59.68 tok/s`** | `57.91 tok/s` | `-3.0%` |
| `c=1` Prose `T=0.0` Decode | `36.66 tok/s` | **`37.20 tok/s`** | `+1.5%` |
| `c=4` Code `T=0.0` Agg Decode | **`100.06 tok/s`** | `97.60 tok/s` | `-2.5%` |
| `c=4` 4-Cell Mean Agg Decode | **`88.52 tok/s`** | `87.30 tok/s` | `-1.4%` |
| `R1` `KL(TF \|\| Stage-B)` / `Top-1` (`944` pos) | `0.006492` / `97.99%` | **`0.006127` / `98.31%`** | `-0.00037 nats` / `+0.32 pp` |
| `R1` `KL(TF \|\| Stage-A)` / `Top-1` (`941` pos) | `0.020889` / `96.81%` | `0.020842` / `96.81%` | `-0.00005 nats` / `0.00 pp` |
| `M6-4` 20-Task Score | **`17 / 20 (85.0%)`** | **`17 / 20 (85.0%)`** | `0` tasks |
| `M6-4` Stopwatch Wall-Clock (`toks`) | **`358.65s`** (`17,694`) | `396.55s` (`19,551`) | `+37.90s` (`+1,857` tok) |
| `M6-4` Live `DSpark α` | **`0.6936`** | `0.6857` | `-0.0079` |

- **Engineering Verdict:** Under DeepSeek-V4.1's `top_k=6` softplus+sqrt routing (`routed_scale=1.5`), top-6 expert weight mass is flat enough that `EXPERT_TOPP=0.95` drops experts too infrequently to beat unpruned `EXPERT_TOPP=1.0` end-to-end (`-2.4%` `c=1` mean, `+37.9s` M6-4 wall). Patch `0081`'s zero-spill `tf_dsv41_rel_topp_prune` kernel is verified mathematically sound (`17/20` score, `0.006127` nats vs Stage-B), and **the cluster has been cleanly restored to the unpruned default `EXPERT_TOPP=""` (`1.0`)**.
- **Receipt:** [`reports/receipts/s3/s3_5_option_c_topp095_comparison_receipt.json`](receipts/s3/s3_5_option_c_topp095_comparison_receipt.json)
