# Worker SFT 统一数据与训练规范（`worker-sft.v1` / `worker-submission.v1`）

> 记录日期：2026-12-15（用户显式指定为长期遵循规范）

## 1. 基座与默认训练约定
- **主线基座**：`/share/models/Qwen3.5-9B`
- **轻量基座**：`/share/models/Qwen3.5-4B`
- **视觉与采样默认**：冻结视觉塔（`train_vision=false` / `freeze_vision=True`）、默认 **`1 fps`** 采样、长边 **`448`**、关闭 thinking（`export_thinking=false`）。

## 2. 唯一公共目录规范（按日期版本递增，严禁覆盖旧版）
- **训练数据目录（必填）**：`/share/train/datasets/worker-submissions/<bench>/<YYYYMMDD>/`
- **单训权重目录（可选）**：`/share/models/worker-experts/<bench>/<YYYYMMDD>/`
- 与 JEV 共用的数据须先按 `worker-sft.v1` 转换字段和 Prompt 再另存，附 `SUBMISSION.json`；大体积媒体直接引用 `/share/...` 绝对路径（严禁引用私有盘或 `/omnillm/...`）。

### 规范 `<bench>` 目录名与历史路径对照
| 任务大类 | Benchmark | `<bench>` | 历史/散落路径 |
| :--- | :--- | :--- | :--- |
| 视频理解 | OVO-Bench | `ovo-bench` | `/share/train/datasets/ovobench/trace_release` |
| 视频理解 | VideoMME-v2 | `video-mme-v2` | `/share/train/datasates/video-mme-v2/bwchi`, `/share/train/datasets/Video-MME-v2` |
| 视频理解 | Scene-Bench | `scene-bench` | `/share/result/xyzhou/scene-bench-data/runs/scene-bench-vu-v2-20261208-f9f5921d/eligible_12000.audit.jsonl`, `.../scene-bench-vu-v2-20261209-b8cf4287/eligible_3780.audit.jsonl` |
| 主动交互 | EgoProactive | `egoproactive` | `/share/datasets/EgoProactive/train_dataset/`, `/share/datasets/EgoProactive/jev-5000/` |
| 主动交互 | ProactiveVideoQA | `proactivevideoqa` | `/share/datasets/SyncPro-189K/derived/`, `/share/datasets/BLIP-Live-780K` |
| 主动交互 | SPOT-Bench | `spot-bench` | `/share/datasets/SPOT-Bench_Combine_Jev_SFT_v*`, `/share/datasets/SPOT-Bench_Combine_used` |
| 主动交互 | IPIBench | `ipibench` | `/share/train/datasets/ipibench-curated-v*` |
| 主动交互 | InteractionBench | `interactionbench` | `/share/train/datasets/ib_jev_10k_v2`, `/share/train/datasets/ib_jev_os_v3` |
| 主动交互 | OmniMMI | `omnimmi` | `/share/train/datasets/omnimmi-jev-20261208-v1` |

## 3. 统一数据格式（`worker-sft.v1`）
- 文件：UTF-8 `train.jsonl`（可选 `val.jsonl`）。
- 主动交互方向（`given_time_qa`）：Worker **不训时机/静默负例**，仅保留截断至 `<= decision_time_s` 的视觉/字幕输入与当前给定时机问答正文。
- **8 个必填主干字段 + 1 个可选 `meta`**：
  - `id` (`string`)：全局唯一，建议 `<bench>:<原ID>`（多应答点加 `:t<秒>`）
  - `benchmark` (`string`)：规范 `<bench>` 名
  - `task_category` (`string`)：`video_understanding` | `given_time_qa` | `text_instruct`
  - `task` (`string`)：子任务名
  - `source_video_id` (`string | null`)：`<源库>:<原视频ID>`（防泄漏去重；纯文本 `null`）
  - `decision_time_s` (`number | null`)：在线理解与主动 Bench 必填截止时刻（秒），离线/纯文本 `null`
  - `media` (`object | null`)：
    - `type="video"`：`path`, 可选 `start_s`, `end_s`, `fps`（默认 1.0）, 可选 `subtitles`
    - `type="frames"`：`frames: [{"t": <s >, "path" | "ref": "ovwds:[...]"}]`, 可选 `subtitles`
    - 纯文本填 `null`
  - `messages` (`array`)：`[{"role": "user"|"assistant"|"system", "content": "...", "t"?: <s >, "supervise"?: <bool>}]`；首条含视觉输入 `user` 以 `<video>\n` 开头；默认仅最后一条 `assistant` `supervise=true`，前置历史 `assistant` 设 `supervise=false`。
  - `meta` (`object`, 可选)：原始溯源/扩展字段。

## 4. `SUBMISSION.json`（`worker-submission.v1`）
每次提交必附 `SUBMISSION.json`，包含：`schema_version="worker-submission.v1"`, `data_format="worker-sft.v1"`, `benchmark`, `task_category`, `owner`, `date`, `migrated_from`, `media_type`, `has_multiturn_history`, `has_subtitles`, `task_types`, `exact_train_files` (`path`/`num_samples`/`sampling_weight`/`note`), `val_files`, `verification` (`base_model`/`train_recipe`/`verified_checkpoint`/`official_eval_run_id`/`official_primary_score`), `checks`（6 项布尔核验）。
