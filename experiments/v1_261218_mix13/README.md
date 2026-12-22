# v1.0.0 (`261218`) — 13-Bench Balanced 4-Expert SFT & 4-Way Model Merging

对应正式周度发布目录：`/share/result/worker-releases/q35-9b-hsdp32-worker-261218/`（默认推荐 `ties/`）。

## 目录内容

- `exp_4b_merge/`：Qwen3.5-4B 5-Bench 9 种合版方法前期消融（筛选出 Top-4：Breadcrumbs / Linear Soup / TIES / DARE Linear）
- `exp_4b_mix13/`：Qwen3.5-4B 13-Bench 128k 四专家训练、四路合版与 7 路留出验证集评估（`eval_val_7bench.py`）
- `exp_9b_mix13/`：Qwen3.5-9B 32×H100 四专家提交（`submit_9b_experts.py`）、四路合版（`run_merges_9b_4top.py`）与 5-Bench 评测提交（`eval_mix13_9b.py`）

## 复现步骤概要

1. 构建 13 基准均衡索引：`data/build_worker_mix_index.py`
2. 提交 4 个 9B 领域专家 32×H100 训练：`exp_9b_mix13/submit_9b_experts.py`
3. 单卡 H100 执行任务向量诊断与 4 路离线合版：`exp_9b_mix13/run_merges_9b_4top.py`
4. 提交 5-Bench Understanding 全量评测：`exp_9b_mix13/eval_mix13_9b.py`
