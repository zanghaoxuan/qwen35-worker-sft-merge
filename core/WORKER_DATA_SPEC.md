# worker合版数据规范

> 来源文档：[worker合版数据规范（飞书 Wiki）](https://guanxingshuzhi.feishu.cn/wiki/MdDMwm4UBiuWCFkaePTcSFQNn6f)

## 1. 仅验证官方基座

各方向只需在对应的官方基座上进行单训验证。

- **主线**使用 `/share/models/Qwen3.5-9B`
- **轻量线**使用 `/share/models/Qwen3.5-4B`

训练时冻结视觉塔（`train_vision=false` / `freeze_vision=True`），默认按 `1 fps` 采样，长边设为 `448`，关闭 thinking（`export_thinking=false`）。

---

## 2. 统一目录与现有数据迁移对照（按 Bench 命名）

Worker 训练管线即日起**仅从以下唯一公共根目录读取数据**，目录一级名称严格按 Benchmark 名称（全小写 + 连字符）固定，二级目录统一按提交日期 `<YYYYMMDD>` 命名：

- **训练数据唯一目录（必填）**：`/share/train/datasets/worker-submissions/<bench>/<YYYYMMDD>/`
- **配套单训权重目录（可选）**：`/share/models/worker-experts/<bench>/<YYYYMMDD>/`

> 注意：不同版本按照时间命名，不要覆盖旧数据。

### 现有散落路径 → 规范目录迁移对照表

> **迁移与复用说明**：
>
> - **与 JEV 共用的数据须先转换格式，再另存一份**。按第 3 节的 `worker-sft.v1` 规范转换字段和 Prompt，将转换后的 `train.jsonl`（或分片文件）另存到 `/share/train/datasets/worker-submissions/<bench>/<YYYYMMDD>/`，并按第 4 节附上 `SUBMISSION.json`。请勿直接复制 JEV 原始标注文件作为 Worker 训练集。
> - **大体积媒体无需重复拷贝**：原始视频或抽帧 tar 包若已在 `/share/` 公共可读路径下，**直接通过 `/share/...` 绝对路径引用即可**，不必在磁盘上复制双份媒体文件；
> - **旧路径兼容**：若旧目录仍有历史脚本依赖，迁移后可在旧路径留软链接兼容，避免破坏在跑任务。

| 任务大类 | Benchmark 方向 | 规范 `<bench>` 目录名 | 负责人 | 当前历史/散落路径（需收口） | 迁移后唯一目标目录 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 视频理解 | OVO-Bench | `ovo-bench` | @申溱 | `/share/train/datasets/ovobench/trace_release` | `/share/train/datasets/worker-submissions/ovo-bench/` |
| 视频理解 | VideoMME-v2 | `video-mme-v2` | @迟博文 | `/share/train/datasates/video-mme-v2/bwchi`（旧路径含拼写错）<br>`/share/train/datasets/Video-MME-v2` | `/share/train/datasets/worker-submissions/video-mme-v2/` |
| 视频理解 | 内部bench | `scene-bench` | @王乾宇 | `/share/result/xyzhou/scene-bench-data/runs/scene-bench-vu-v2-20261208-f9f5921d/eligible_12000.audit.jsonl`（QVHighlights + EgoIT-99K，8,220 道）<br>`/share/result/xyzhou/scene-bench-data/runs/scene-bench-vu-v2-20261209-b8cf4287/eligible_3780.audit.jsonl`（COIN，3,780 道） | `/share/train/datasets/worker-submissions/scene-bench/` |
| 主动交互 | EgoProactive | `egoproactive` | @向宇飞 | `/share/datasets/EgoProactive/train_dataset/`<br>`/share/datasets/EgoProactive/jev-5000/` | `/share/train/datasets/worker-submissions/egoproactive/` |
| 主动交互 | ProactiveVideoQA | `proactivevideoqa` | @宿含玉 | `/share/datasets/SyncPro-189K/derived/`<br>`/share/datasets/BLIP-Live-780K` | `/share/train/datasets/worker-submissions/proactivevideoqa/` |
| 主动交互 | SPOT-Bench | `spot-bench` | @赵文轩 | `/share/datasets/SPOT-Bench_Combine_Jev_SFT_v*`<br>`/share/datasets/SPOT-Bench_Combine_used` | `/share/train/datasets/worker-submissions/spot-bench/` |
| 主动交互 | IPIBench | `ipibench` | @钟至佳 | `/share/train/datasets/ipibench-curated-v*` | `/share/train/datasets/worker-submissions/ipibench/` |
| 主动交互 | InteractionBench | `interactionbench` | @吉佳浩 | `/share/train/datasets/ib_jev_10k_v2`<br>`/share/train/datasets/ib_jev_os_v3` | `/share/train/datasets/worker-submissions/interactionbench/` |
| 主动交互 | OmniMMI | `omnimmi` | @马慧捷 | `/share/train/datasets/omnimmi-jev-20261208-v1` | `/share/train/datasets/worker-submissions/omnimmi/` |

---

## 3. 统一轻量数据格式规范（`worker-sft.v1`）

> **给 6 个主动交互方向的特别定位说明**：  
> **Worker 模型不训练主动触发/时机判断能力，只训练「给定时机下的视觉推理与高质量回答」**。  
> 时机由上游 JEV 触发（训练时由数据直接截断至目标应答时刻 `decision_time_s` 给出）。因此提交给 Worker 的数据**不需要**静默负例、**不需要**答后静默延展、**不需要**模型判断是否开口，只保留**截到应答时刻的视觉输入 + 视觉推理问答正文**。

### 3.1 核心设计原则：统一 JSONL 字段，兼容视频理解与给定时机视觉推理

所有方向统一输出 UTF-8 编码的 **`train.jsonl`**（如有验证集同步输出 **`val.jsonl`**），每行一条独立训练样本（主动方向按每个应答时刻切出一条视觉推理样本），保留 **8 个主干字段 + 1 个可选扩展字段**：

| 字段 | 类型 | 必填 | 说明 |
| :--- | :--- | :--- | :--- |
| `id` | `string` | 必填 | 全局唯一样本 ID，建议 `<bench>:<原ID>`（同一视频多个应答点展开时加 `:t<秒>`，如 `ipibench:xxx:t54`） |
| `benchmark` | `string` | 必填 | 严格填写第 2 节中的规范 `<bench>` 目录名（如 `video-mme-v2`、`scene-bench`、`ipibench`） |
| `task_category` | `string` | 必填 | 任务大类枚举：`video_understanding`（视频理解）、`given_time_qa`（主动 Bench 给定时机视觉推理）、`text_instruct`（纯文本正则） |
| `task` | `string` | 必填 | 子任务名（如 `action_antonym`、`temporal_grounding`、`C3`、`Reactive_under_Proactive`、`spg`、`pt`） |
| `source_video_id` | `string \| null` | 必填 | 源母片标识（如 `<源库>:<原视频ID>`），用于统一做防测试集泄漏去重；纯文本样本填 `null` |
| `decision_time_s` | `number \| null` | 条件必填 | 在线理解（OVO/OVBench）与 6 个主动 Bench 必填：给定给 Worker 的应答截止时刻（秒），所有输入画面与字幕均截断至该时刻（`<= decision_time_s`）；离线整段理解或纯文本填 `null` |
| `media` | `object \| null` | 必填 | 媒体输入，支持 `video`（视频文件）或 `frames`（抽帧列表）两种形态；含语音/对话的任务（如 PVQA-TV、OmniMMI）可附可选 `subtitles` 因果字幕数组；纯文本样本填 `null` |
| `messages` | `array` | 必填 | 标准对话列表 `[{"role": "user"\|"assistant"\|"system", "content": "...", "t": <可选秒数>, "supervise": <可选布尔>}]`；首条含视觉输入的 `user` 以 `<video>\n` 开头 |
| `meta` | `object` | 可选 | 各方向自有溯源/扩展信息（原字段、权重、原始选项等可原样保留在此，防止信息丢失） |

> **`messages` 多轮历史约定（兼顾连续指导、累计计数与插问场景）**：
>
> - `t`（可选）：记录该条历史提问或历史回复发生的视频秒数，便于追溯时间线；
> - `supervise`（可选，仅 `assistant` 角色有效）：**默认仅最后一条 `assistant` 计算 loss（`true`），前置历史 `assistant` 回复设为 `false`**，既让 Worker 知道前面已经报到几/指导过哪一步，又只监督当前给定时机这一步的视觉推理输出。

#### 两种媒体形态样例（按手头已有素材二选一，无需重抽帧/重编码）

**形态 A：已有视频文件（`type = "video"`，适用于 VideoMME-v2 / MVBench / OVO-Bench / StreamingBench 等）**

```json
{
  "id": "video-mme-v2:timelens_29837",
  "benchmark": "video-mme-v2",
  "task_category": "video_understanding",
  "task": "temporal_grounding",
  "source_video_id": "youtube:RqfF0dzC2oA",
  "decision_time_s": null,
  "media": {
    "type": "video",
    "path": "/share/train/datasets/worker-submissions/video-mme-v2/20261216/media/xxx.mp4",
    "start_s": 0.0,
    "end_s": 42.0,
    "fps": 1.0
  },
  "messages": [
    {"role": "user", "content": "<video>\nShow the part where the rich man uproots the wild flowers.\nReturn the start and end timestamps as [start, end] in seconds."},
    {"role": "assistant", "content": "[33.0, 36.0]", "supervise": true}
  ]
}
```

*(说明：若读取整段视频，`start_s` / `end_s` 可省略或填 `null`；`fps` 缺省默认 `1.0`；如含因果字幕可在 `media` 内增加 `"subtitles": [{"start_s": 10.0, "end_s": 14.5, "speaker": "A", "text": "..."}]`。)*

**形态 B：已有抽帧图片或 `ovwds` tar 引用（`type = "frames"`，适用于 OVBench、Scene-Bench 及 6 个主动 Bench 的给定时机视觉推理）**

```json
{
  "id": "ipibench:f1daaff71bfeddfa651d:t54",
  "benchmark": "ipibench",
  "task_category": "given_time_qa",
  "task": "Reactive_under_Proactive",
  "source_video_id": "TimeLens2-93K:1JEmwKpYnu8",
  "decision_time_s": 54.0,
  "media": {
    "type": "frames",
    "frames": [
      {"t": 14.0, "path": "/share/train/datasets/ipibench-clean-expanded-v2-20261130/frames/f1daaff71bfeddfa651d/14.jpg"},
      {"t": 54.0, "path": "/share/train/datasets/ipibench-clean-expanded-v2-20261130/frames/f1daaff71bfeddfa651d/54.jpg"}
    ]
  },
  "messages": [
    {"role": "user", "t": 14.0, "content": "<video>\nLet me know the moment a paintbrush is used to smooth the stain on a wooden plank."},
    {"role": "user", "t": 45.0, "content": "What is the person holding in the container?"},
    {"role": "assistant", "t": 45.0, "content": "A wooden stick.", "supervise": false},
    {"role": "assistant", "t": 54.0, "content": "A paintbrush is used to smooth stain on a wooden plank.", "supervise": true}
  ]
}
```

*(说明：若现有抽帧打包在 tar 中，每帧对象可将 `path` 替换为原有 `"ref": "ovwds:[...]"`，无需解包；单轮抽帧样本如 OVBench / Scene-Bench 直接写一问一答即可，`input_frames` 中的 `pts_s` 对应这里的 `t`；含语音对话如 PVQA-TV 可在 `media` 内补充截至 `decision_time_s` 的 `subtitles` 数组。)*

---

## 4. 提交目录必附 `SUBMISSION.json` 模板

每次迁移或更新数据时，请在 `/share/train/datasets/worker-submissions/<bench>/<YYYYMMDD>/` 根目录下放置一份 `SUBMISSION.json`：

```json
{
  "schema_version": "worker-submission.v1",
  "data_format": "worker-sft.v1",
  "benchmark": "video-mme-v2",
  "task_category": "video_understanding",
  "owner": "bwchi",
  "date": "20261216",
  "migrated_from": "/share/train/datasates/video-mme-v2/bwchi",
  "media_type": "video",
  "has_multiturn_history": false,
  "has_subtitles": false,
  "task_types": ["mcq", "temporal_grounding"],
  "exact_train_files": [
    {
      "path": "/share/train/datasets/worker-submissions/video-mme-v2/20261216/train.jsonl",
      "num_samples": 20000,
      "sampling_weight": 1.0,
      "note": "含 NExT-QA 6k / PerceptionTest 5k / COIN 3k / TimeLens-100K 6k，已统一转为 worker-sft.v1"
    }
  ],
  "val_files": [],
  "verification": {
    "base_model": "/share/models/Qwen3.5-9B",
    "train_recipe": "full SFT / lr=1e-5 / train_vision=false",
    "verified_checkpoint": "",
    "official_eval_run_id": "<如已单训请填 eval run_id，纯迁移历史已验收数据可填 historical>",
    "official_primary_score": null
  },
  "checks": {
    "format_unified_worker_sft_v1": true,
    "all_media_under_share_readable": true,
    "zero_eval_mother_video_leakage": true,
    "causal_cutoff_at_decision_time_verified": true,
    "timing_only_and_jev_noise_removed": true,
    "answer_text_and_mcq_balance_checked": true
  }
}
```

*(主动 Bench 方向将 `task_category` 填为 `"given_time_qa"`，按需将 `has_multiturn_history` / `has_subtitles` 设为 `true`；如某纯时机子任务跳过，在 `note` 中写明即可。)*
