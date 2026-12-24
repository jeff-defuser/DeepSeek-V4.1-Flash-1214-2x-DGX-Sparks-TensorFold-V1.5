# 兩台 NVIDIA DGX Spark 本機運行 DeepSeek-V4.1-Flash-1214（763B）— 客製 TensorFold 引擎（`V1.57`）

<p align="center">
  <a href="README.md">English</a> | <a href="README.zh-CN.md">简体中文</a> | <strong>繁體中文</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/Version-TensorFold%20V1.57%20(Split%20KV%2C%20Auto%2DWide%203840%20%26%20MiaAI%20v1.6.1%20Ports)-goldenrod.svg" alt="Version: TensorFold V1.57">
  <img src="https://img.shields.io/badge/Hardware-2x%20NVIDIA%20DGX%20Spark%20(GB10%20sm__121a)-76B900.svg" alt="Hardware: 2x DGX Spark">
  <img src="https://img.shields.io/badge/Model-DeepSeek--V4.1--Flash--1214%20(763B)-purple.svg" alt="Model: DeepSeek-V4.1-Flash-1214">
</p>

**專為兩台 `NVIDIA DGX Spark`（`GB10 sm_121a`、`2× 128 GiB` 統一記憶體、雙軌 `200GbE` ConnectX-7 RoCEv2）打造的 Apache-2.0 潔淨客製 `TensorFold` 推理引擎（`V1.57`，映像 `dsv41-tf-surgical:v1.57`，`msi` 為 `sha256:09e5be485051ab98e2a4d223cb36619ebec69fe6c9020a3ec6246fcd57ce4c5c`；`asus` manifest `sha256:f9fea582a0ad…` 具有相同的 60 層 `RootFS`、`Config` 與二進位 SHA-256 校驗和），用於本機部署 [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)（`763.2B` 參數，原生 `475.25 GiB`）。**

- **完整自學工程課程（原理、路線圖、取捨與實測指標）：**
  - [English (`docs/SELF_LEARNING_COURSE.md`)](docs/SELF_LEARNING_COURSE.md)
  - [简体中文 (`docs/SELF_LEARNING_COURSE.zh-CN.md`)](docs/SELF_LEARNING_COURSE.zh-CN.md)
  - [繁體中文 (`docs/SELF_LEARNING_COURSE.zh-TW.md`)](docs/SELF_LEARNING_COURSE.zh-TW.md)
- **姊妹儲存庫（分支一：`vLLM V1`）：** [`jeff-defuser/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks-vLLM-V1`](https://github.com/jeff-defuser/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks-vLLM-V1)

---

## 三層潔淨架構總覽

1. **原生極速底盤（[`ashhart/TensorFold`](https://github.com/ashhart/TensorFold)）**：Zig `0.17.0` + 原生 `sm_121a` CUDA，零 Python 執行期、`O_DIRECT` 載入、`io_uring` NVMe Engram、FP8 MLA KV 池、`ROUND_GRAPH=1` 整輪入圖、`xgrammar`。
2. **雙機穩定化、記憶體回收與上游精選補丁（[`MiaAI-Lab`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks)）**：合入 `92` 個 `v1.4.2` 補丁（`0001..0093`）+ **`11` 個 `v1.5.2` 精選補丁**（`0094, 0096, 0100, 0105, 0108, 0109, 0114, 0115, 0116, 0117, 0118`，排除 `0110`–`0113`；共 **`103` 個上游補丁**）、`#284` 串流視覺載入器與零重編譯記憶體回收（`ARENA=pack`、`EX_STACKS=1`、`STREAM_LAZY=1`、NCCL 裁減、glibc 記憶體調校）。
3. **自研 `15` 個客製補丁（`patches-surgical/0094..0108`，保留 `0099` 作為基線以支援 `upstream/Dockerfile` 全量從零建置）**：
   - `0094`–`0097`：混合精度核心（100% 無損 `MXFP8/BF16` 主幹 + `1,520` 無損 `MXFP4` 熱點專家 + `13,840` Hessian `w2+1b` `MUL1` 專家 + 3 層無損 `DSpark` 全入 CUDA Graph，`51/51` 核心 `0 B` 暫存器溢出）。
   - `0098`：`TP=2` 原生 `logprobs` 介面 + 零溢出 `EXPERT_TOPP` 核心（預設關閉 `1.0`）。
   - `0099`–`0103`：`DSPARK_INT4_HEAD`（`0101`）、0-ULP 精確認證目標輸出頭 `CERT_HEAD`（`0100`）、`x3ld` `L2::evict_first` + 32-Warp 快速貪心鏈（`0102`）、4 權重動態草稿深度模型（`0103`）。（`0099` SVD 草稿頭執行期關閉，僅作為補丁序列基線保留。）
   - `0104`：**Plan B** 執行期 Rank-2 去拒絕投影（零磁碟權重修改、`40 KiB` 顯存，`M=1` 降至 `0.158 ms/步`，啟動驗證 `Q^T Q == I` 正交性，設 `ABLIT_SCALE=0` 隨時恢復原生）。
   - `0105`–`0106`：**0-ULP 精確認證輸出頭擴展至 `T > 0` 全採樣模式** —— Keyed Gumbel-Max 與 `Top-K <= 64`（`0105`）+ 區間 Softmax / Gumbel-First Nucleus `top_p` 與 `min_p`（`0106`），新增顯存 `+0.00 MiB/rank`，`0 B` 暫存器溢出，`11/11` 線上 `TP=2` `c=1` 單流用例 SHA-256 一致，`T > 0` 淨提速 `+2.0%`–`+2.5%`。
   - `0107`：**Z3 形式化加固（`CE1..CE9`）、核心最佳化與程式碼精簡（上游裁剪 `68.1%`）** —— 修復 Z3 發現的全部 9 個 V1.51 邊界缺陷；`ablit_proj` 提速 **`1.26×–1.61×`**、`CertNucleus` 降耗 **`33–130 µs`**（`M=16` 節省 `33.9%`）、離線 GPU 探針提速 **`1.50×`**；上游程式碼裁剪 **`68.1%`**（刪減 `188` 萬行）。詳見 [`reports/V1_52_hardening_pruning_and_speed_report.md`](reports/V1_52_hardening_pruning_and_speed_report.md)。
   - `0108`（`V1.53`）：**CUDA Graph 快取彈性、驗證加固與視覺預載入修復** —— 詳見 [`reports/V1_53_graph_resilience_and_live_assessment_report.md`](reports/V1_53_graph_resilience_and_live_assessment_report.md)。
   - `V1.54`：**記憶體回收、`#284` 串流視覺載入器、`ABLIT_SCALE=0` 預設值與 11 個上游精選補丁** —— `asus` `MemAvailable` **`4.49 → 10.01 GiB`**（`+5.52 GiB`）/ `msi` **`3.09 → 9.75 GiB`**（`+6.66 GiB`）；與 `V1.53` `c=1` 輸出嚴格一致（固定 seed 3/3 + greedy）；`0114` `tool_choice="none"` 快取重用（`1600/1615`）、`0116` 巢狀 DSML（`85.7 tok/s`）、`0115` 換圖前文字快取（`1104/2069`）、`0118` 多圖批次、`0109` `136,848`-token 大海撈針通過；**`M6-4`（`max_tokens=8192`）：`19/20 (95.0%)`，`0/20` 截斷**。詳見 [`reports/V1_54_memory_reclaim_and_upstream_cherrypicks_report.md`](reports/V1_54_memory_reclaim_and_upstream_cherrypicks_report.md)。
   - `V1.55`：**精選 `ashhart/TensorFold@v1.4.7` 埠、視覺嵌入快取與 `CUDA_FUSE_DEC=1` 晉升（`122` 補丁）** —— `256 MiB` 有界 LRU 視覺快取、`0001` 安全加固、`0002` 批不變性稽核器、`0003` warp 配對 `router_group_rot`、`0004` 原生 CUDA Engram `fuse_dec`；通過 `7/7` 精確校驗、`156,851`-token 撈針、`M6-4` `19/20` 與 30 分鐘 `c=4` 壓測。
   - `V1.56` *（已認證）*：**`123` 補丁棧（新增 V1.56 埠補丁，8 個上游提交）** —— `512K` 上下文 / `2M` KV 池、`ABLIT_SCALE=1.0` 開啟、`PREFILL_SHARE=0.3`、`A3` TP 分片長上下文索引、`cone` 預填模式、`3840` 寬工作區、預設開啟 split-KV、`A5` 排程債務修復、`A4` 頂部位置快路徑；映像 `dsv41-tf-surgical:v1.56`（`sha256:a8788e77`），因缺少 split-KV `_fused` AOT 變體而線上回退 `KV_SPLIT=0`。詳見 `reports/V1_56_upgrade_report.md`。
   - `V1.57` *（新增，線上）*：**`124` 補丁棧（新增 V1.57 埠補丁，11 個 MiaAI v1.6.1 提交）** —— 新增 `5` 個 split-KV `_fused` AOT cubin（合併後 `144` 個核心），啟用 `KV_SPLIT=1`（`2.07 GiB` 拆分池）、軟/硬下限 `2.0/1.5 GiB` + `PF_WS_FLOOR_GIB=2.0`、auto-wide `3840`、`VISION_ADAPTIVE_TOKENS=1`；`cone` A/B 未過門（32K 預填 `1,216.8` 對 `2,554.55 tok/s`，`-52.4%`），保持 `PREFILL=replay`。通過 `7/7` SHA-256 精確校驗、`500K` 撈針（`2,270.47 tok/s`）、`M6-4` `19/20`（0 截斷）、`50` 圖視覺批次與 30 分鐘 `c=4` 壓測（230 請求，0 錯誤，`77.44 tok/s`，最低 `MemAvailable` msi `2.492 GiB` / asus `3.68 GiB`）。詳見 `reports/V1_57_upgrade_report.md`。

## 核心實測指標對比（`V1.57` vs. `V1.5` vs. `V1` vs. `vLLM V1`）

| 指標 | `vLLM V1` | `TensorFold V1` | `TensorFold V1.5` | **`TensorFold V1.57`（目前線上）** |
|---|---:|---:|---:|---:|
| **原生 `1214` 面板 KLD**（`246,855` 位置）↓ | — | `0.036054` | `0.015441` | **`0.015441`**（與 `V1.5` 0-ULP 逐位元組一致，**2×Spark 第一**） |
| **HumanEval+ / MBPP+ / IFEval Strict** | — | — | `91.46%` / `77.51%` / `88.35%` | **`91.46%` / `77.51%` / `88.35%`**（0-ULP 無損；`c=1` SHA-256 一致） |
| **`M6-4` 20 題硬核評測** | `16/20` (`531s`) | `17/20` (`359s`) | `17/20` (`50.98 tok/s`) | **`17/20`**（0-ULP 精確輸出） |
| **散文 Decode `c=1` (`T=0.0 / T=0.7`)** | `~31 tok/s` | `36.7 / 34.4 tok/s` | `42.56 / 40.30 tok/s` | **`42.64 / 44.52 tok/s`**（`S2-5`；真實單流中位數 **`60.0 tok/s`**） |
| **程式碼 Decode `c=1` (`T=0.0 / T=0.7`)** | `~31 tok/s` | `53.2 / — tok/s` | `58.69 / 47.66 tok/s` | **`58.75 / 54.28 tok/s`**（`S2-5`；`c=4`：**`108.37 / 100.94 tok/s`**） |
| **真實多 Agent 併發（`c=1 / 2 / 3 / 4`）** | — | — | — | **`60.0 / 39.4 / 28.9 / 20.7 tok/s/流`**（總計 `~80–87 tok/s`，快取命中 `95.6%`） |
| **`S2-5` 平均 Decode 倍率（vs. `vLLM V1`）** | `1.000×` | `1.470×` | `1.523×` | **`1.611×`**（散文 `c=4 T=0.7`：**`86.80 tok/s`**） |
| **`32K` / `256K` 冷啟動 Prefill** | `1,171` / N/A | `2,457` / `2,153 tok/s` | `2,372` / `2,138 tok/s` | **`2,398` / `2,138 tok/s`**（達 vLLM `2.047×`，`0.0 MiB` Swap） |
| **線上 `13.5 h` 連續穩定運行（`0108`）** | — | — | `36.6m` 壓測 | **`279,896` 次圖重播、`0` 擷取失敗、`0` 重啟** |
| **CertHead `T > 0` 輸出頭耗時（`M=6` / `M=16`）** | — | — | BF16 (`3.03–3.11 ms`) | **`1.855 ms`（`M=6`）/ `2.046 ms`（`M=16`，降 `33.9%`）**（`+0.00 MiB/rank`） |
| **Plan B `ablit_proj`（62 矩陣/步，`M=1`）** | — | — | `0.254 ms` | **`0.158 ms`（`1.61×`）**（啟動驗證 `Q^T Q == I`） |
| **形式化證明與屬性測試** | — | — | `9` 項 Z3 測試 | **`10` 項 Z3 證明、`9/9` 反例修復、`55/55` pytest、`75/75` Zig** |
| **上下文 / `256K` 撈針 / 視覺 / 拒絕率** | `131K` / 關閉 | `1M` (`3/3`) / 原生 | `512K` (`3/3`) / 原生 / `0/8` | **`512K` (`3/3`) / 預載入原生（熱編碼 `82 ms`，30s 卸載）/ `0/8`** |

## 版本演進路線

- **`vLLM V1`** → [`DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks-vLLM-V1`](https://github.com/jeff-defuser/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks-vLLM-V1)（首次跑通雙機 `763B`；撞上 PyTorch/NCCL/UMA 牆後凍結歸檔）
- **`TensorFold V1`**（`S0–S4`，`:golden-s4`）→ 原生 Zig/CUDA 混合精度引擎，全維度擊敗 vLLM
- **`TensorFold V1.5`**（`V3-0–V3-5`，`:golden`）→ 併發平滑（`0.513s`）、雙頭提速（省 `4.9 ms/輪`）、`Stage-C C1-A` 登頂精度（`0.015441`）、Plan B 執行期去拒絕
- **`TensorFold V1.51`**（`V3-6`，`:v3-6-cert-t`）→ 將 0-ULP `CERT_HEAD` 完整擴展至全部 `T > 0` 採樣模式（`0105` + `0106`，`+0.00 MiB/rank`，`11/11` 線上 `TP=2` `c=1` SHA-256 一致，淨提速 `+2.0%`–`+2.5%`）；完成樹狀注意力探針並依 `+8%` Kill-Gate 止損
- **`TensorFold V1.52`**（`:v1.52-lean`）→ Z3 形式化證明（`I1..I10`）與全部 9 個 V1.51 反例修復（`0107`），`52/52` pytest + `75/75` Zig 測試，**上游引擎裁剪 `68.1%`**（刪減 `188` 萬行），`ablit_proj` 提速 `1.26×–1.61×`、`CertNucleus` 省 `33–130 µs`
- **`TensorFold V1.53`**（`:v1.53`）→ `upstream/Dockerfile` 全量潔淨建置（`0001..0108`），`0108` 單鍵 CUDA Graph 失敗隔離 + 冷擷取前輔助流排空 + `/health`/`/metrics` 快取指標，強制 API Key 驗證、`TF_DSV41_PREPARED_VERIFY=1`、rank 1 `Restart=always`，以及 `VISION_PRELOAD=1` 視覺側車加固
- **`TensorFold V1.54`**（`:v1.54`，回滾）→ 零重編譯記憶體回收（啟動後 `MemAvailable` 達 `10.01 / 9.75 GiB`）、`#284` 串流視覺載入器、`ABLIT_SCALE=0` 預設值、`11` 個 MiaAI `v1.5.2` 精選補丁（`103` 上游 + `15` 自研），以及 **`M6-4` `19/20 (95.0%)`**（`max_tokens=8192`，`0/20` 截斷）
- **`TensorFold V1.55`**（`:v1.55`）→ 精選 `v1.4.7` 埠（`0001..0004`，總計 `122` 補丁）、`256 MiB` 視覺快取、認證並晉升 `TF_DSV41_CUDA_FUSE_DEC=1`（`M6-4` `19/20`、30 分鐘 `c=4` 壓測 `85.21 tok/s`）
- **`TensorFold V1.56`**（`:v1.56`，回滾）→ `123` 補丁棧、`512K` 上下文 / `2M` KV 池、`ABLIT_SCALE=1.0`、`PREFILL_SHARE=0.3`、`A3`/`A4`/`A5` 修復、`cone` 預填與 `3840` 寬工作區；`KV_SPLIT=0` 線上回退
- **`TensorFold V1.57`**（`:v1.57`，**目前版本**）→ `124` 補丁棧（`+1` V1.57 埠補丁，11 個 MiaAI v1.6.1 提交）、`5` 個新增 split-KV AOT cubin（`144` 核心）、`KV_SPLIT=1`（`2.07 GiB` 拆分池）、`2.0/1.5 GiB` 下限 + `PF_WS_FLOOR_GIB=2.0`、auto-wide `3840`、`VISION_ADAPTIVE_TOKENS=1`、`PREFILL=replay`；`7/7` 精確校驗、`500K` 撈針 `2,270.47 tok/s`、`M6-4` `19/20`、`50` 圖視覺、30 分鐘 `c=4` 壓測 `77.44 tok/s`（`0` 錯誤）

## 常用維運指令

```bash
# 一鍵切換三路叢集模式
bash scripts/switch_cluster_mode.sh dsv41-tf   # TensorFold V1.57 (:18402 + Vision :18950, ABLIT_SCALE=1.0 + CertHead + split-KV + auto-wide 3840 + 視覺快取)
bash scripts/switch_cluster_mode.sh dsv41-v3   # vLLM V1 (:18401)
bash scripts/switch_cluster_mode.sh qwen4      # Qwen4-V2.31 (:18301, msi 閒置)
bash scripts/switch_cluster_mode.sh status     # 檢視雙機服務、記憶體、Swap 與 GPU 狀態

# 關閉 Plan B 執行期去拒絕（不改磁碟權重）：
ABLIT_SCALE=0 bash scripts/launch_tf_tp2.sh restart

# 執行授權防火牆 + Z3 形式化證明 + 單元測試（< 1s）
pytest tests -v
```

## 致謝（Credits）

本專案建立於以下優秀開源專案之上（全數嚴格採用 Apache-2.0 / MIT / BSD 寬鬆條款，完整版本與提交雜湊見 [`NOTICE`](NOTICE)）：

- **[TensorFold (`ashhart/TensorFold`)](https://github.com/ashhart/TensorFold)**（`Apache-2.0`）—— 提供零 Python 的 Zig + 原生 CUDA 極速推理底盤。
- **[MiaAI-Lab (`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`)](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks)**（`Apache-2.0`）—— 提供 `v1.4.2`（`0001..0093`）2× DGX Spark 併發平滑（`PREFILL_PIECES`、`SSE_PACE`）、`SESSION_MARKS`、多流 CUDA 競態修復與獨立視覺側車方案。
- **[DeepSeek-AI (`DeepSeek-V4.1-Flash-1214`)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)**（`MIT`），以及社群貢獻者 **Avifenesh**（`EXL3 2.8bpw` / `drinkme`）、**sudoingx**（`dgx-spark-deepseek-v41`）、**nickharris808**（`certhead`）、**knapcio**（`ds41-fast`）、**Piecrust**（`abliteration`）、**ExLlamaV3**（`MUL1`）與 **xgrammar**。

## 授權條款

Apache License 2.0（嚴格採用 Apache-2.0 / MIT / BSD 寬鬆條款）。詳見 [`LICENSE`](LICENSE) 與 [`NOTICE`](NOTICE)。
