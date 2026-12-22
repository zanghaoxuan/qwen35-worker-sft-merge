#!/usr/bin/env python3
"""Generate (and optionally submit) 4 parallel 32-GPU (4x8 H100 RDMA) MLP jobs
for the Qwen3.5-9B 13-bench balanced disjoint domain experts (E1..E4).

Scope: EXPERIMENTAL ONLY under /share/result/ban/exp-9b-worker-mix13-20261217/
(Never touches /share/result/worker-releases/ or /share/train/SFT_pipeline/.)
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import yaml

OUT_ROOT = "/share/result/ban/exp-9b-worker-mix13-20261217"
WORK_ROOT = "/all-flash/tmp/fast-sft-runs/exp-9b-worker-mix13-20261217"
MIX_INDEX = "/share/train/datasets/worker-submissions/_mix-indexes/worker-mix-20261216-v1"
VFC_CACHE = "/all-flash/tmp/video-1fps-448-cache"
MANIFEST_DIR = Path(__file__).resolve().parent / "manifests"
MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

# (filename_stem, mlp_job_name, plan_name, steps, total_samples, save_every)
JOBS = [
    ("01_e1_offline_vu", "q35-9b-mix13-e1-offvu", "e1_offline_vu", 500, 32000, 0),
    ("02_e2_online_vu", "q35-9b-mix13-e2-onvu", "e2_online_vu", 500, 32000, 0),
    ("03_e3_proactive_qa", "q35-9b-mix13-e3-proqa", "e3_proactive_qa", 500, 32000, 0),
    ("04_e4_proactive_reason", "q35-9b-mix13-e4-proreas", "e4_proactive_reason", 500, 32000, 0),
]


def generate_manifests() -> list[Path]:
    paths: list[Path] = []
    for fname, run_name, plan, steps, total_samples, save_every in JOBS:
        sub_dir = plan
        env = {
            "MODEL": "/share/models/Qwen3.5-9B",
            "WORKER_MIX_INDEX": MIX_INDEX,
            "WORKER_PLAN": plan,
            "WORKER_VIDEO_FRAME_CACHE": VFC_CACHE,
            "RUN_NAME": run_name,
            "OUTPUT_DIR": f"{OUT_ROOT}/{sub_dir}",
            "WORK_DIR": f"{WORK_ROOT}/{sub_dir}",
            "NNODES": "4",
            "GPUS": "8",
            "SHARD_SIZE": "8",
            "GLOBAL_BATCH": "64",
            "PACK_MAX_TOKENS": "16384",
            "MAX_SAMPLES_PER_PACK": "16",
            "EPOCHS": "1.0",
            "STEPS": str(steps),
            "TOTAL_SAMPLES": str(total_samples),
            "LR": "8e-6",
            "HEAD_LR_SCALE": "0.3",
            "WEIGHT_DECAY": "0.01",
            "WARMUP_RATIO": "0.05",
            "LR_SCHEDULER": "cosine",
            "SAVE_EVERY": str(save_every),
            "KEEP_LATEST_CHECKPOINT": "1",
            "IMAGE_SIZE": "448",
            "MAX_FRAMES": "64",
            "MAX_SEQ_LENGTH": "16384",
            "NUM_WORKERS": "4",
            "PREFETCH_FACTOR": "2",
            "AV_THREADS": "1",
            "USE_LIGER": "1",
            "USE_VARLEN_FLASH": "1",
            "ACTIVATION_CHECKPOINTING": "1",
            "OFFLOAD_MIN_TOKENS": "24576",
            "SFT_LOSS_AVERAGE": "sample",
            "SFT_LABEL_SMOOTHING": "0.05",
            "SFT_PURE_TEXT": "1",
            "SFT_SWANLAB_PROJECT": "exp-9b-worker-mix13-20261217",
            "SFT_SWANLAB_MODE": "online",
        }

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
            "roles": [{"name": "worker", "replicas": 4, "instanceTypeId": "ml.h10096c.8xlarge"}],
            "environment": env,
        }
        out_path = MANIFEST_DIR / f"{fname}.yaml"
        out_path.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True), encoding="utf-8")
        print(f"[manifest] {out_path} | plan={plan} 32xH100 steps={steps} samples={total_samples}")
        paths.append(out_path)
    return paths


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--submit", action="store_true", help="Also submit all 4 manifests to MLP in parallel")
    p.add_argument("--only", nargs="*", default=None, help="Optional subset of plan names or job names to submit")
    args = p.parse_args()
    paths = generate_manifests()
    if args.submit:
        env = dict(os.environ)
        env["NO_PROXY"] = "zmlp.duckdns.org"
        only = set(args.only) if args.only else None
        for (fname, run_name, plan, *_), mp in zip(JOBS, paths):
            if only and plan not in only and run_name not in only and fname not in only:
                continue
            print(f"[submit] {mp.name} ({run_name}) ...", flush=True)
            res = subprocess.run(
                ["mlp", "job", "submit", "--apply", "-f", str(mp)],
                env=env,
                text=True,
                capture_output=True,
            )
            print(res.stdout.strip())
            if res.returncode != 0:
                print(res.stderr.strip())
                raise SystemExit(res.returncode)


if __name__ == "__main__":
    main()
