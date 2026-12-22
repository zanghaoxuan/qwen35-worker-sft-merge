# Qwen3.5 Worker SFT & Multi-Expert Model Merging

基于 **Qwen3.5-9B / 4B** 的多任务视频理解与主动交互 Worker 训练及参数空间合版代码库。采用 **「多基准严格均衡建库 → 分域专家 32×H100 并行 SFT → 任务向量诊断与离线参数合版」** 范式，解决传统全量混训的多任务跷跷板与灾难性遗忘问题。

---

## 目录结构

```text
qwen35-worker-sft-merge/
├── core/                         # 公共高速 SFT 训练引擎（HSDP2 + Varlen + Liger + 尾部保真解码）
│   ├── train_fast_sft.py         # 主训练脚本
│   ├── run_fast_sft.sh           # 多机 32xH100 RDMA 启动脚本
│   ├── qwen35_kernels.py         # Varlen Attention / Varlen GatedDeltaNet / Liger 内核补丁
│   ├── worker_sft_dataset.py     # 多模态 Worker 数据集与 .vfc 帧缓存读取
│   ├── fast_dataset.py           # 基础高速数据读取器
│   ├── test_packing_equivalence.py
│   └── WORKER_DATA_SPEC.md       # Worker 数据格式规范
├── data/                         # 数据索引与帧缓存构建
│   ├── build_worker_mix_index.py # 13 基准每步严格均衡 SQLite + plans 索引构建
│   └── build_ovo_frame_cache.py  # OVO 帧缓存预构建
├── merging/                      # 离线参数合版核心库
│   └── merge_qwen35.py           # 任务向量诊断、L2 归一化及 TIES / Breadcrumbs / Linear Soup / DARE Linear
├── experiments/
│   └── v1_261218_mix13/          # v1.0.0 (261218 周版) 4B/9B 四专家训练、合版与评测编排
├── docs/                         # 各版本实验报告与设计说明
└── CHANGELOG.md                  # 版本更新日志
```

---

## 当前版本：`v1.0.0`（261218 周版）

### 核心特性
- **13 基准 128k 严格均衡索引**（`worker-mix-20261216-v1`）：12 个视频基准各精确抽取 `10,000` 条 + 通用纯文本 `8,000` 条，保证每 Step（`Batch=64`）各任务严格等比，主动交互样本转为纯视觉推理格式与上游 JEV 解耦。
- **4 路互不相交领域专家并行训练**（32×H100 4×8 HSDP + GDRDMA，`freeze_vision=True`，`LR=8e-6`，`HEAD_LR_SCALE=0.3`）：
  - `e1_offline_vu`（MVBench / Video-MME-v2 / Scene-Bench，11.0 min）
  - `e2_online_vu`（OVO-Bench / OVBench / StreamingBench，19.1 min）
  - `e3_proactive_qa`（ProactiveVideoQA / EgoProactive / OmniMMI，10.3 min）
  - `e4_proactive_reason`（IPIBench / InteractionBench / SPOT-Bench，9.3 min）
- **4 种单卡离线参数合版**：全局 L2 归一化 + `TIES`（默认推荐）、`Breadcrumbs`、`Linear Soup`、`DARE Linear`。

### `v1.0.0` 核心结果摘要（Qwen3.5-9B）

| 模型 | MVBench | OVO-Bench | OVBench | StreamingBench | Video-MME-v2 (NL / Acc) | 5项均值 (NL / Acc) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen3.5-9B Base | 67.65% | 52.23% | 51.80% | 78.36% | 10.54 / 25.53% | 52.12 / 55.11% |
| **v1 `ties`（默认）** | 69.33% | **61.49%** | **61.79%** | 83.04% | **12.01 / 27.28%** | 57.53 / 60.59% |
| v1 `breadcrumbs` | 69.92% | 61.38% | 61.74% | 83.40% | 11.38 / 26.78% | **57.57 / 60.64%** |
| v1 `linear_soup` | **69.97%** | 61.25% | 61.05% | **83.52%** | 11.62 / 27.19% | 57.48 / 60.60% |
| v1 `dare_linear` | 69.15% | 60.93% | 61.55% | 83.16% | 11.33 / 26.62% | 57.22 / 60.28% |

详见 [CHANGELOG.md](CHANGELOG.md) 与 [docs/v1_261218_report.md](docs/v1_261218_report.md)。
