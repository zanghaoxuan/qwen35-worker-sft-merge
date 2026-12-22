# Changelog

All notable changes to **Qwen3.5 Worker SFT & Multi-Expert Model Merging** are documented in this file.

---

## [v1.0.0] - 2026-12-18

### 概述（261218 周度正式合版）
首次将 Qwen3.5-9B Worker 从传统全量混合 SFT 升级为 **「13 基准每步严格均衡建库 → 4 个分域专家 32×H100 并行 SFT → 4 路参数空间离线合版」** 流水线，彻底消除上代全量混训（`261211 sft-v2`）的多任务负迁移与 OVO-Bench 计数/回忆退化问题。

### Added
- **高速 SFT 核心训练引擎 (`core/`)**：
  - `train_fast_sft.py`、`run_fast_sft.sh`：支持 32×H100（4×8 HSDP2 + InfiniBand GDRDMA）、序列打包（`PACK_MAX_TOKENS=16384`）、冻结视觉编码器（`freeze_vision=True`）、词表头降速（`HEAD_LR_SCALE=0.3`）、样本级平均 Loss 与 `label_smoothing=0.05`。
  - `qwen35_kernels.py`：Varlen Attention、24 层 Varlen GatedDeltaNet 与 Liger Kernel 融合加速，单专家 500 步仅需 **9.3 ～ 19.1 min**（峰值显存 `30.7–31.0 GB`）。
  - `worker_sft_dataset.py`、`WORKER_DATA_SPEC.md`：统一 1 fps、长边 448、64 帧尾部保真采样与无 thinking 格式规范。
- **13 基准严格均衡索引 (`data/build_worker_mix_index.py`)**：
  - 构建 `worker-mix-20261216-v1`（128,000 训练 + 10,350 留出验证）：12 个视频基准各抽样 `10,000` 条 + `general-text-instruct` `8,000` 条；按能力域 1:1 互不相交切分为 `e1_offline_vu`、`e2_online_vu`、`e3_proactive_qa`、`e4_proactive_reason` 四专家子集，每步 `64` 条严格等比。
- **多方法离线参数合版引擎 (`merging/merge_qwen35.py`)**：
  - 支持任务向量分模块 L2 范数诊断、两两余弦冲突矩阵审计、全局 L2 范数归一化，以及 `Linear Soup`、`TIES`（`d=0.30, λ=0.70`）、`Breadcrumbs`（`d=0.30, γ=0.01, λ=0.70`）、`DARE Linear`（`d=0.50, λ=0.30, seed=42`）四种单卡 `fp32` 逐分片合版。
- **4B/9B 实验编排与评测 (`experiments/v1_261218_mix13/`)**：
  - 包含 4B 9 路合版消融（`exp_4b_merge/`）、4B 13 基准验证（`exp_4b_mix13/`）与 9B 32 卡正式合版脚本（`exp_9b_mix13/`）及 7 路验证集协同评估脚本（`eval_val_7bench.py`）。

### Key Metrics (`261218` Release, Qwen3.5-9B)
- **任务向量几何特征**：4 专家全局 `ΔL2 = 9.76–10.39`（极差 `<6.5%`），两两余弦全正低冲突（`+0.1345 ～ +0.2638`）。
- **5-Bench 视频理解（全部 `CLEAN 5/5`）**：较 Base 5 项 Acc 均值 `55.11% → 60.59%–60.64%`（`+5.48～+5.53`），全线零回退；默认推荐 `ties` 拿下 `OVO-Bench 61.49%`（`+9.26`）、`OVBench 61.79%`（`+9.99`）、`Video-MME-v2 12.01 / 27.28%` 三项第一。
- **6-Bench 主动交互闭环（固定上游 JEV，官方闭源裁判）**：
  - `IPIBench`：`16.27% → 17.55%–17.65%`（`Proactive_Understanding 8.30% → 14.88%`）
  - `InteractionBench`：`Total 28.552 → 28.690–28.743`，`Covered Acc 47.47% → 58.06%–60.30%`
  - `SPOT-Bench (gpt-5-mini)`：`SPG 24.22 → 31.09–32.32`，`UI 6.91 → 15.66–17.23`
  - `OmniMMI (gpt-4o)`：`6.08% → 7.17%–8.21%`（`SI 18.50% → 22.50%–26.00%`）
  - `ProactiveVideoQA (gpt-5.6-sol)`：`EGO PAUC 27.37% → 29.28%–29.64%`，有效回答 `+78～+82` 条
