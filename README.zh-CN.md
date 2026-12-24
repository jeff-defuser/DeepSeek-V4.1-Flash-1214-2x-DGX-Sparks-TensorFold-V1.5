# 两台 NVIDIA DGX Spark 本地运行 DeepSeek-V4.1-Flash-1214（763B）— 定制 TensorFold 引擎（`V1.57`）

<p align="center">
  <a href="README.md">English</a> | <strong>简体中文</strong> | <a href="README.zh-TW.md">繁體中文</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/Version-TensorFold%20V1.57%20(Split%20KV%2C%20Auto%2DWide%203840%20%26%20MiaAI%20v1.6.1%20Ports)-goldenrod.svg" alt="Version: TensorFold V1.57">
  <img src="https://img.shields.io/badge/Hardware-2x%20NVIDIA%20DGX%20Spark%20(GB10%20sm__121a)-76B900.svg" alt="Hardware: 2x DGX Spark">
  <img src="https://img.shields.io/badge/Model-DeepSeek--V4.1--Flash--1214%20(763B)-purple.svg" alt="Model: DeepSeek-V4.1-Flash-1214">
</p>

**面向两台 `NVIDIA DGX Spark`（`GB10 sm_121a`、`2× 128 GiB` 统一内存、双轨 `200GbE` ConnectX-7 RoCEv2）的 Apache-2.0 洁净定制 `TensorFold` 推理引擎（`V1.57`，镜像 `dsv41-tf-surgical:v1.57`，`msi` 为 `sha256:09e5be485051ab98e2a4d223cb36619ebec69fe6c9020a3ec6246fcd57ce4c5c`；`asus` manifest `sha256:f9fea582a0ad…` 具有相同的 60 层 `RootFS`、`Config` 与二进制 SHA-256 校验和），用于本地部署 [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)（`763.2B` 参数，原生 `475.25 GiB`）。**

- **完整自学工程教程（原理、路线图、取舍与实测指标）：**
  - [English (`docs/SELF_LEARNING_COURSE.md`)](docs/SELF_LEARNING_COURSE.md)
  - [简体中文 (`docs/SELF_LEARNING_COURSE.zh-CN.md`)](docs/SELF_LEARNING_COURSE.zh-CN.md)
  - [繁體中文 (`docs/SELF_LEARNING_COURSE.zh-TW.md`)](docs/SELF_LEARNING_COURSE.zh-TW.md)
- **姊妹仓库（分支一：`vLLM V1`）：** [`jeff-defuser/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks-vLLM-V1`](https://github.com/jeff-defuser/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks-vLLM-V1)

---

## 三层洁净架构总览

1. **原生极速底盘（[`ashhart/TensorFold`](https://github.com/ashhart/TensorFold)）**：Zig `0.17.0` + 原生 `sm_121a` CUDA，零 Python 运行时、`O_DIRECT` 加载、`io_uring` NVMe Engram、FP8 MLA KV 池、`ROUND_GRAPH=1` 整轮入图、`xgrammar`。
2. **双机稳定化、内存回收与上游精选补丁（[`MiaAI-Lab`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks)）**：合入 `92` 个 `v1.4.2` 补丁（`0001..0093`）+ **`11` 个 `v1.5.2` 精选补丁**（`0094, 0096, 0100, 0105, 0108, 0109, 0114, 0115, 0116, 0117, 0118`，排除 `0110`–`0113`；共 **`103` 个上游补丁**）、`#284` 流式视觉加载器与零重编译内存回收（`ARENA=pack`、`EX_STACKS=1`、`STREAM_LAZY=1`、NCCL 裁剪、glibc 内存调优）。
3. **自研 `15` 个定制补丁（`patches-surgical/0094..0108`，保留 `0099` 作为基线以支持 `upstream/Dockerfile` 全量从零构建）**：
   - `0094`–`0097`：混合精度核心（100% 无损 `MXFP8/BF16` 主干 + `1,520` 无损 `MXFP4` 热点专家 + `13,840` Hessian `w2+1b` `MUL1` 专家 + 3 层无损 `DSpark` 全入 CUDA Graph，`51/51` 内核 `0 B` 寄存器溢出）。
   - `0098`：`TP=2` 原生 `logprobs` 接口 + 零溢出 `EXPERT_TOPP` 内核（默认关闭 `1.0`）。
   - `0099`–`0103`：`DSPARK_INT4_HEAD`（`0101`）、0-ULP 精确认证目标输出头 `CERT_HEAD`（`0100`）、`x3ld` `L2::evict_first` + 32-Warp 快速贪心链（`0102`）、4 权重动态草稿深度模型（`0103`）。（`0099` SVD 草稿头运行时关闭，仅作为补丁序列基线保留。）
   - `0104`：**Plan B** 运行时 Rank-2 去拒绝投影（零磁盘权重改动、`40 KiB` 显存，`M=1` 降至 `0.158 ms/步`，启动校验 `Q^T Q == I` 正交性，设 `ABLIT_SCALE=0` 随时恢复原生）。
   - `0105`–`0106`：**0-ULP 精确认证输出头扩展至 `T > 0` 全采样模式** —— Keyed Gumbel-Max 与 `Top-K <= 64`（`0105`）+ 区间 Softmax / Gumbel-First Nucleus `top_p` 与 `min_p`（`0106`），新增显存 `+0.00 MiB/rank`，`0 B` 寄存器溢出，`11/11` 在线 `TP=2` `c=1` 单流用例 SHA-256 一致，`T > 0` 净提速 `+2.0%`–`+2.5%`。
   - `0107`：**Z3 形式化加固（`CE1..CE9`）、内核优化与代码精简（上游裁剪 `68.1%`）** —— 修复 Z3 发现的全部 9 个 V1.51 边界缺陷；`ablit_proj` 提速 **`1.26×–1.61×`**、`CertNucleus` 降耗 **`33–130 µs`**（`M=16` 节省 `33.9%`）、离线 GPU 探针提速 **`1.50×`**；上游代码裁剪 **`68.1%`**（删减 `188` 万行）。详见 [`reports/V1_52_hardening_pruning_and_speed_report.md`](reports/V1_52_hardening_pruning_and_speed_report.md)。
   - `0108`（`V1.53`）：**CUDA Graph 缓存弹性、鉴权加固与视觉预加载修复** —— 详见 [`reports/V1_53_graph_resilience_and_live_assessment_report.md`](reports/V1_53_graph_resilience_and_live_assessment_report.md)。
   - `V1.54`：**内存回收、`#284` 流式视觉加载器、`ABLIT_SCALE=0` 默认值与 11 个上游精选补丁** —— `asus` `MemAvailable` **`4.49 → 10.01 GiB`**（`+5.52 GiB`）/ `msi` **`3.09 → 9.75 GiB`**（`+6.66 GiB`）；与 `V1.53` `c=1` 输出严格一致（固定 seed 3/3 + greedy）；`0114` `tool_choice="none"` 缓存复用（`1600/1615`）、`0116` 嵌套 DSML（`85.7 tok/s`）、`0115` 换图前文本缓存（`1104/2069`）、`0118` 多图批处理、`0109` `136,848`-token 大海捞针通过；**`M6-4`（`max_tokens=8192`）：`19/20 (95.0%)`，`0/20` 截断**。详见 [`reports/V1_54_memory_reclaim_and_upstream_cherrypicks_report.md`](reports/V1_54_memory_reclaim_and_upstream_cherrypicks_report.md)。
   - `V1.55`：**精选 `ashhart/TensorFold@v1.4.7` 端口、视觉嵌入缓存与 `CUDA_FUSE_DEC=1` 晋升（`122` 补丁）** —— `256 MiB` 有界 LRU 视觉缓存（反卸载后服务端 `0.0 ms` 命中、`0` 次 ViT 重载）、`0001` 安全加固、`0002` 批不变性审计器、`0003` warp 配对 `router_group_rot`、`0004` 原生 CUDA Engram `fuse_dec`；通过 `7/7` 精确校验、`156,851`-token 捞针、`M6-4` `19/20` 与 30 分钟 `c=4` 压测。
   - `V1.56` *（已认证）*：**`123` 补丁栈（新增 V1.56 端口补丁，8 个上游提交）** —— `512K` 上下文 / `2M` KV 池、`ABLIT_SCALE=1.0` 开启、`PREFILL_SHARE=0.3`、`A3` TP 分片长上下文索引、`cone` 预填充模式、`3840` 宽工作区、默认开启 split-KV、`A5` 调度债务修复、`A4` 顶部位置快路径；镜像 `dsv41-tf-surgical:v1.56`（`sha256:a8788e77`），因缺少 split-KV `_fused` AOT 变体而线上回退 `KV_SPLIT=0`。详见 `reports/V1_56_upgrade_report.md`。
   - `V1.57` *（新增，线上）*：**`124` 补丁栈（新增 V1.57 端口补丁，11 个 MiaAI v1.6.1 提交）** —— 新增 `5` 个 split-KV `_fused` AOT cubin（合并后 `144` 个内核），启用 `KV_SPLIT=1`（`2.07 GiB` 拆分池）、软/硬下限 `2.0/1.5 GiB` + `PF_WS_FLOOR_GIB=2.0`、auto-wide `3840`、`VISION_ADAPTIVE_TOKENS=1`；`cone` A/B 未过门（32K 预填充 `1,216.8` 对 `2,554.55 tok/s`，`-52.4%`），保持 `PREFILL=replay`。通过 `7/7` SHA-256 精确校验、`500K` 捞针（`2,270.47 tok/s`）、`M6-4` `19/20`（0 截断）、`50` 图视觉批次与 30 分钟 `c=4` 压测（230 请求，0 错误，`77.44 tok/s`，最低 `MemAvailable` msi `2.492 GiB` / asus `3.68 GiB`）。详见 `reports/V1_57_upgrade_report.md`。

## 核心实测指标对比（`V1.57` vs. `V1.5` vs. `V1` vs. `vLLM V1`）

| 指标 | `vLLM V1` | `TensorFold V1` | `TensorFold V1.5` | **`TensorFold V1.57`（当前线上）** |
|---|---:|---:|---:|---:|
| **原生 `1214` 面板 KLD**（`246,855` 位置）↓ | — | `0.036054` | `0.015441` | **`0.015441`**（与 `V1.5` 0-ULP 逐字节一致，**2×Spark 第一**） |
| **HumanEval+ / MBPP+ / IFEval Strict** | — | — | `91.46%` / `77.51%` / `88.35%` | **`91.46%` / `77.51%` / `88.35%`**（0-ULP 无损；`c=1` SHA-256 一致） |
| **`M6-4` 20 题硬核评测** | `16/20` (`531s`) | `17/20` (`359s`) | `17/20` (`50.98 tok/s`) | **`17/20`**（0-ULP 精确输出） |
| **散文 Decode `c=1` (`T=0.0 / T=0.7`)** | `~31 tok/s` | `36.7 / 34.4 tok/s` | `42.56 / 40.30 tok/s` | **`42.64 / 44.52 tok/s`**（`S2-5`；真实单流中位数 **`60.0 tok/s`**） |
| **代码 Decode `c=1` (`T=0.0 / T=0.7`)** | `~31 tok/s` | `53.2 / — tok/s` | `58.69 / 47.66 tok/s` | **`58.75 / 54.28 tok/s`**（`S2-5`；`c=4`：**`108.37 / 100.94 tok/s`**） |
| **真实多 Agent 并发（`c=1 / 2 / 3 / 4`）** | — | — | — | **`60.0 / 39.4 / 28.9 / 20.7 tok/s/流`**（总计 `~80–87 tok/s`，缓存命中 `95.6%`） |
| **`S2-5` 平均 Decode 倍率（vs. `vLLM V1`）** | `1.000×` | `1.470×` | `1.523×` | **`1.611×`**（散文 `c=4 T=0.7`：**`86.80 tok/s`**） |
| **`32K` / `256K` 冷启动 Prefill** | `1,171` / N/A | `2,457` / `2,153 tok/s` | `2,372` / `2,138 tok/s` | **`2,398` / `2,138 tok/s`**（达 vLLM `2.047×`，`0.0 MiB` Swap） |
| **线上 `13.5 h` 连续稳定运行（`0108`）** | — | — | `36.6m` 压测 | **`279,896` 次图回放、`0` 捕获失败、`0` 重启** |
| **CertHead `T > 0` 输出头耗时（`M=6` / `M=16`）** | — | — | BF16 (`3.03–3.11 ms`) | **`1.855 ms`（`M=6`）/ `2.046 ms`（`M=16`，降 `33.9%`）**（`+0.00 MiB/rank`） |
| **Plan B `ablit_proj`（62 矩阵/步，`M=1`）** | — | — | `0.254 ms` | **`0.158 ms`（`1.61×`）**（启动验证 `Q^T Q == I`） |
| **形式化证明与属性测试** | — | — | `9` 项 Z3 测试 | **`10` 项 Z3 证明、`9/9` 反例修复、`55/55` pytest、`75/75` Zig** |
| **上下文 / `256K` 捞针 / 视觉 / 拒绝率** | `131K` / 关闭 | `1M` (`3/3`) / 原生 | `512K` (`3/3`) / 原生 / `0/8` | **`512K` (`3/3`) / 预加载原生（热编码 `82 ms`，30s 卸载）/ `0/8`** |

## 版本演进路线

- **`vLLM V1`** → [`DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks-vLLM-V1`](https://github.com/jeff-defuser/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks-vLLM-V1)（首次跑通双机 `763B`；撞上 PyTorch/NCCL/UMA 墙后冻结归档）
- **`TensorFold V1`**（`S0–S4`，`:golden-s4`）→ 原生 Zig/CUDA 混合精度引擎，全维度击败 vLLM
- **`TensorFold V1.5`**（`V3-0–V3-5`，`:golden`）→ 并发平滑（`0.513s`）、双头提速（省 `4.9 ms/轮`）、`Stage-C C1-A` 登顶精度（`0.015441`）、Plan B 运行时去拒绝
- **`TensorFold V1.51`**（`V3-6`，`:v3-6-cert-t`）→ 将 0-ULP `CERT_HEAD` 完整扩展至全部 `T > 0` 采样模式（`0105` + `0106`，`+0.00 MiB/rank`，`11/11` 在线 `TP=2` `c=1` SHA-256 一致，净提速 `+2.0%`–`+2.5%`）；完成树状注意力探针并按 `+8%` Kill-Gate 止损
- **`TensorFold V1.52`**（`:v1.52-lean`）→ Z3 形式化证明（`I1..I10`）与全部 9 个 V1.51 反例修复（`0107`），`52/52` pytest + `75/75` Zig 测试，**上游引擎裁剪 `68.1%`**（删减 `188` 万行），`ablit_proj` 提速 `1.26×–1.61×`、`CertNucleus` 省 `33–130 µs`
- **`TensorFold V1.53`**（`:v1.53`）→ `upstream/Dockerfile` 全量洁净构建（`0001..0108`），`0108` 单键 CUDA Graph 失败隔离 + 冷捕获前辅助流排空 + `/health`/`/metrics` 缓存指标，强制 API Key 鉴权、`TF_DSV41_PREPARED_VERIFY=1`、rank 1 `Restart=always`，以及 `VISION_PRELOAD=1` 视觉侧车加固
- **`TensorFold V1.54`**（`:v1.54`，回滚）→ 零重编译内存回收（启动后 `MemAvailable` 达 `10.01 / 9.75 GiB`）、`#284` 流式视觉加载器、`ABLIT_SCALE=0` 默认值、`11` 个 MiaAI `v1.5.2` 精选补丁（`103` 上游 + `15` 自研），以及 **`M6-4` `19/20 (95.0%)`**（`max_tokens=8192`，`0/20` 截断）
- **`TensorFold V1.55`**（`:v1.55`）→ 精选 `v1.4.7` 端口（`0001..0004`，总计 `122` 补丁）、`256 MiB` 视觉缓存、认证并晋升 `TF_DSV41_CUDA_FUSE_DEC=1`（`M6-4` `19/20`、30 分钟 `c=4` 压测 `85.21 tok/s`）
- **`TensorFold V1.56`**（`:v1.56`，回滚）→ `123` 补丁栈、`512K` 上下文 / `2M` KV 池、`ABLIT_SCALE=1.0`、`PREFILL_SHARE=0.3`、`A3`/`A4`/`A5` 修复、`cone` 预填充与 `3840` 宽工作区；`KV_SPLIT=0` 线上回退
- **`TensorFold V1.57`**（`:v1.57`，**当前版本**）→ `124` 补丁栈（`+1` V1.57 端口补丁，11 个 MiaAI v1.6.1 提交）、`5` 个新增 split-KV AOT cubin（`144` 内核）、`KV_SPLIT=1`（`2.07 GiB` 拆分池）、`2.0/1.5 GiB` 下限 + `PF_WS_FLOOR_GIB=2.0`、auto-wide `3840`、`VISION_ADAPTIVE_TOKENS=1`、`PREFILL=replay`；`7/7` 精确校验、`500K` 捞针 `2,270.47 tok/s`、`M6-4` `19/20`、`50` 图视觉、30 分钟 `c=4` 压测 `77.44 tok/s`（`0` 错误）

## 常用运维命令

```bash
# 一键切换三路集群模式
bash scripts/switch_cluster_mode.sh dsv41-tf   # TensorFold V1.57 (:18402 + Vision :18950, ABLIT_SCALE=1.0 + CertHead + split-KV + auto-wide 3840 + 视觉缓存)
bash scripts/switch_cluster_mode.sh dsv41-v3   # vLLM V1 (:18401)
bash scripts/switch_cluster_mode.sh qwen4      # Qwen4-V2.31 (:18301, msi 空闲)
bash scripts/switch_cluster_mode.sh status     # 查看双机服务、内存、Swap 与 GPU 状态

# 关闭 Plan B 运行时去拒绝（不改磁盘权重）：
ABLIT_SCALE=0 bash scripts/launch_tf_tp2.sh restart

# 运行许可证防火墙 + Z3 形式化证明 + 单元测试（< 1s）
pytest tests -v
```

## 致谢（Credits）

本项目建立在以下优秀开源项目的基础之上（全部严格采用 Apache-2.0 / MIT / BSD 宽松协议，完整版本与提交哈希见 [`NOTICE`](NOTICE)）：

- **[TensorFold (`ashhart/TensorFold`)](https://github.com/ashhart/TensorFold)**（`Apache-2.0`）—— 提供零 Python 的 Zig + 原生 CUDA 极速推理底座。
- **[MiaAI-Lab (`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`)](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks)**（`Apache-2.0`）—— 提供 `v1.4.2`（`0001..0093`）2× DGX Spark 并发平滑（`PREFILL_PIECES`、`SSE_PACE`）、`SESSION_MARKS`、多流 CUDA 竞态修复与独立视觉侧车方案。
- **[DeepSeek-AI (`DeepSeek-V4.1-Flash-1214`)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)**（`MIT`），以及社区贡献者 **Avifenesh**（`EXL3 2.8bpw` / `drinkme`）、**sudoingx**（`dgx-spark-deepseek-v41`）、**nickharris808**（`certhead`）、**knapcio**（`ds41-fast`）、**Piecrust**（`abliteration`）、**ExLlamaV3**（`MUL1`）与 **xgrammar**。

## 许可证

Apache License 2.0（严格采用 Apache-2.0 / MIT / BSD 宽松协议）。详见 [`LICENSE`](LICENSE) 与 [`NOTICE`](NOTICE)。
