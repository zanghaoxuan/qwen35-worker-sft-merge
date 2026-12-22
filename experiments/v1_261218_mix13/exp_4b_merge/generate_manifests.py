#!/usr/bin/env python3
"""Generate 6 x 16-GPU MLP job manifests for the Qwen3.5-4B per-bench SFT + Merge ablation on mix-data-20261214."""
from __future__ import annotations

from pathlib import Path
import yaml

OUT_ROOT = "/share/result/ban/exp-4b-merge-20261215"
WORK_ROOT = "/all-flash/tmp/fast-sft-runs/exp-4b-merge-20261215"
MANIFEST_DIR = Path(__file__).resolve().parent / "manifests"
MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

JOBS = [
    ("00_joint_control", "q35-4b-exp-joint-1ep", "", "143595", "500"),
    ("01_mvbench", "q35-4b-exp-mvbench-1ep", "mvbench", "53899", "0"),
    ("02_ovobench", "q35-4b-exp-ovobench-1ep", "ovobench", "17284", "0"),
    ("03_ovbench", "q35-4b-exp-ovbench-1ep", "ovbench-synthesis", "38290", "0"),
    ("04_streamingbench", "q35-4b-exp-streamingbench-1ep", "streamingbench", "14189", "0"),
    (
        "05_videomme",
        "q35-4b-exp-videomme-1ep",
        "video-mme-v2/COIN video-mme-v2/NExT-QA video-mme-v2/PerceptionTest video-mme-v2/TimeLens-100K",
        "19933",
        "0",
    ),
]

for fname, run_name, datasets, total_samples, save_every in JOBS:
    sub_dir = fname.split("_", 1)[1]
    env = {
        "MODEL": "/share/models/Qwen3.5-4B",
        "DATA": "/share/train/SFT_pipeline/data/mix-data-20261214",
        "RUN_NAME": run_name,
        "OUTPUT_DIR": f"{OUT_ROOT}/{sub_dir}",
        "WORK_DIR": f"{WORK_ROOT}/{sub_dir}",
        "NNODES": "2",
        "GPUS": "8",
        "SHARD_SIZE": "8",
        "GLOBAL_BATCH": "64",
        "PACK_MAX_TOKENS": "12288",
        "MAX_SAMPLES_PER_PACK": "16",
        "EPOCHS": "1.0",
        "STEPS": str(int(total_samples) // 64),
        "TOTAL_SAMPLES": total_samples,
        "LR": "1e-5",
        "WEIGHT_DECAY": "0.01",
        "WARMUP_RATIO": "0.03",
        "LR_SCHEDULER": "cosine",
        "SAVE_EVERY": save_every,
        "KEEP_LATEST_CHECKPOINT": "1",
        "SAMPLING": "benchmark",
        "IMAGE_SIZE": "448",
        "MAX_SEQ_LENGTH": "66000",
        "NUM_WORKERS": "4",
        "PREFETCH_FACTOR": "2",
        "AV_THREADS": "1",
        "USE_LIGER": "1",
        "USE_VARLEN_FLASH": "1",
        "ACTIVATION_CHECKPOINTING": "1",
        "OFFLOAD_MIN_TOKENS": "24576",
        "SFT_UNIFY_PROMPT": "1",
        "SFT_UNIFY_EOS": "1",
        "SFT_LOSS_AVERAGE": "sample",
        "SFT_LABEL_SMOOTHING": "0.05",
        "SFT_PURE_TEXT": "1",
        "SFT_SKIP_MEDIA_SHA": "1",
        "SFT_FAST_MME_SEEK": "0",
        "SFT_SWANLAB_PROJECT": "exp-4b-merge-20261215",
        "SFT_SWANLAB_MODE": "online",
    }
    if datasets:
        env["DATASETS"] = datasets

    doc = {
        "name": run_name,
        "queueId": "queue-20261102055440-sc3ia",
        "artifactId": "proj-img-20261109123429-cu7aw",
        "framework": "custom",
        "rdmaEnabled": True,
        "maxRuntimeSeconds": 172800,
        "command": ["bash", "-lc", "bash /all-flash/code/qwen35-fast-sft/run_fast_sft.sh"],
        "mounts": [
            {"directoryId": "pv-20261102055241-7l2m5", "subpath": "zanghaoxuan", "containerPath": "/all-flash", "access": "rw"},
            {"directoryId": "pv-20261102055241-7l2m5", "subpath": "tangduyu/share", "containerPath": "/share", "access": "rw"},
        ],
        "roles": [{"name": "worker", "replicas": 2, "instanceTypeId": "ml.h10096c.8xlarge"}],
        "environment": env,
    }
    out_path = MANIFEST_DIR / f"{fname}.yaml"
    out_path.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"Wrote {out_path} ({total_samples} samples, ~{int(total_samples)//64} steps)")
