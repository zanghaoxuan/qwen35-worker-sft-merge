#!/usr/bin/env python3
"""Run unified-eval (5 official Understanding Benchmarks) locally on 8xH100 or generate MLP 8xH100 eval manifests,
and render the unified scorecard table (MVBench | OVO-Bench Official Total Avg | OVBench | StreamingBench | Video-MME-v2).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import yaml

EVAL_WORK_ROOT = Path("/all-flash/tmp/eval-runs/exp-4b-merge-20261215")
EVAL_DEST_ROOT = Path("/share/result/ban/exp-4b-merge-20261215/eval")

RUNTIME_DIR = "/all-flash/tmp/eval-runs/runtime-py311"
VENV_PY = "/all-flash/.venv/unified-eval-vllm/bin/python"
SRC_ROOT = "/all-flash/tmp/eval-runs/q35-9b-hsdp32-understanding-step2472-261208/source"
WORKER_SHA256 = "76e6c1f1dd8da6aee04d39c508181cdb44575206e9ffc5569c6dd9c1704db791"
RUNTIME_SHA256 = "7c11a000138814192acad90fa1f769e9a60687f7afcc3b5c5cd079a8578b460d"
WORKER_REVISION = "73ba51e445dd84b4a730ed27517b92461d2e1231"

BENCHMARKS = ["mvbench", "ovbench", "ovo-bench", "streamingbench", "video-mme-v2"]


def make_run_id(tag: str) -> str:
    return hashlib.sha256(f"exp-4b-merge-20261215:{tag}".encode("utf-8")).hexdigest()[:32]


def prepare_eval_dir(
    tag: str,
    ckpt_path: Path,
    *,
    benchmarks: list[str] | None = None,
    replicas: int = 8,
    vllm_concurrency: int = 4,
) -> tuple[Path, Path, Path]:
    if not ckpt_path.is_dir():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    work_dir = EVAL_WORK_ROOT / tag
    dest_dir = EVAL_DEST_ROOT / tag
    work_dir.mkdir(parents=True, exist_ok=True)
    dest_dir.mkdir(parents=True, exist_ok=True)

    run_id = make_run_id(tag)
    req = {
        "benchmarks": benchmarks or list(BENCHMARKS),
        "scope": {"mode": "all"},
        "model": {
            "backend": "ckpt",
            "model_name": f"exp4b-{tag}",
            "checkpoint_path": str(ckpt_path),
            "runtime": "vllm",
            "dtype": "auto",
            "temperature": 0,
            "max_tokens": 1024,
            "tensor_parallel_size": 1,
            "enable_thinking": False,
            "reuse_video_cache": True,
        },
        "execution": {
            "target": "cluster",
            "image_id": "local-h100-vllm-0.34.0",
            "gpu_count": 1,
            "replicas": replicas,
            "tensor_parallel_size": 1,
            "vllm_concurrency_per_gpu": vllm_concurrency,
        },
        "release": {
            "worker_sha256": WORKER_SHA256,
            "runtime_sha256": RUNTIME_SHA256,
            "worker_revision": WORKER_REVISION,
        },
    }
    (work_dir / "request.json").write_text(json.dumps(req, indent=2, ensure_ascii=False), encoding="utf-8")

    script = f"""#!/usr/bin/env bash
set -euo pipefail

WORK="{work_dir}"
RT="{RUNTIME_DIR}"
VENV="{VENV_PY}"
SRC="{SRC_ROOT}"
PILOT="$SRC/lmms-eval-pilot"
PLAT="$SRC/unified-eval-platform"
DEST="{dest_dir}"

export UNIFIED_EVAL_WORKSPACE="$WORK"
export EVAL_RUN_ID="{run_id}"
export EVAL_WORKER_SHA256="{WORKER_SHA256}"
export EVAL_RUNTIME_SHA256="{RUNTIME_SHA256}"
export EVAL_RUNTIME_DIR="$RT"
export PYTHONNOUSERSITE=1
export MALLOC_ARENA_MAX=2
export MALLOC_MMAP_THRESHOLD_=131072
shm_avail_mb=$(df -Pm /dev/shm 2>/dev/null | awk 'NR==2 {{print $4}}' || echo 0)
if [[ "${{shm_avail_mb:-0}}" -ge 51200 ]]; then
  LOCAL_SCRATCH="/dev/shm/unified-eval-{tag}"
else
  LOCAL_SCRATCH="/tmp/unified-eval-{tag}"
fi
export FORCE_QWENVL_VIDEO_READER=decord
export TMPDIR="$LOCAL_SCRATCH/tmp"
export UNIFIED_EVAL_JIT_CACHE="$LOCAL_SCRATCH/jit-cache"
export UNIFIED_EVAL_VIDEO_CACHE="/all-flash/tmp/eval-runs/shared-media-cache-py311/v1"
export UNIFIED_EVAL_EPHEMERAL_CACHE_ROOT="$LOCAL_SCRATCH/ephemeral-cache"
export VLLM_CACHE_ROOT="$LOCAL_SCRATCH/vllm-cache"
export FLASHINFER_WORKSPACE_BASE="$LOCAL_SCRATCH/flashinfer"
export TRITON_CACHE_DIR="$LOCAL_SCRATCH/triton"
export TORCHINDUCTOR_CACHE_DIR="$LOCAL_SCRATCH/torchinductor"
export XDG_CACHE_HOME="$LOCAL_SCRATCH/xdg"
export PYTHONPATH="$RT:$PILOT:$PLAT"
export PATH="$RT/bin:$PATH"

unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy

mkdir -p "$TMPDIR" "$UNIFIED_EVAL_JIT_CACHE" "$UNIFIED_EVAL_VIDEO_CACHE" "$UNIFIED_EVAL_EPHEMERAL_CACHE_ROOT" \\
  "$VLLM_CACHE_ROOT" "$FLASHINFER_WORKSPACE_BASE" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$XDG_CACHE_HOME" \\
  "$WORK/logs" "$WORK/outputs" "$WORK/artifacts"

echo "[$(date -u +%FT%TZ)] Launching {replicas} H100 replicas for exp4b-{tag} (scratch=$LOCAL_SCRATCH)..."
pids=()
for gpu in $(seq 0 $(({replicas} - 1))); do
  CUDA_VISIBLE_DEVICES=$gpu "$VENV" -Bu "$PILOT/member_suite_worker.py" \\
    > "$WORK/logs/replica-${{gpu}}.log" 2>&1 &
  pids+=($!)
  echo "  Started replica on GPU $gpu (pid=$!)"
  sleep 1
done

rc=0
for i in "${{!pids[@]}}"; do
  if ! wait "${{pids[$i]}}"; then
    echo "[$(date -u +%FT%TZ)] Replica GPU $i (pid=${{pids[$i]}}) FAILED!"
    rc=1
  else
    echo "[$(date -u +%FT%TZ)] Replica GPU $i (pid=${{pids[$i]}}) DONE."
  fi
done

if [ -f "$WORK/outputs/score.json" ]; then
  mkdir -p "$DEST"
  cp -av "$WORK/outputs/"* "$DEST/"
  chmod 644 "$DEST/"* 2>/dev/null || true
  echo "[$(date -u +%FT%TZ)] Synced official outputs to $DEST"
fi

rm -rf "$LOCAL_SCRATCH" 2>/dev/null || true
echo "[$(date -u +%FT%TZ)] All replicas finished with exit_code=$rc"
exit $rc
"""
    sh_path = work_dir / "run_local_8gpu.sh"
    sh_path.write_text(script, encoding="utf-8")
    sh_path.chmod(0o755)
    return work_dir, dest_dir, sh_path


def write_mlp_eval_manifest(tag: str, sh_path: Path, out_yaml: Path) -> Path:
    safe_name = f"eval-4b-{tag}".replace("_", "-").lower()[:58]
    doc = {
        "name": safe_name,
        "queueId": "queue-20261102055440-sc3ia",
        "artifactId": "proj-img-20261109123429-cu7aw",
        "framework": "custom",
        "rdmaEnabled": False,
        "maxRuntimeSeconds": 21600,
        "command": ["bash", "-lc", f"bash {sh_path}"],
        "mounts": [
            {"directoryId": "pv-20261102055241-7l2m5", "subpath": "zanghaoxuan", "containerPath": "/all-flash", "access": "rw"},
            {"directoryId": "pv-20261102055241-7l2m5", "subpath": "tangduyu/share", "containerPath": "/share", "access": "rw"},
        ],
        "roles": [{"name": "worker", "replicas": 1, "instanceTypeId": "ml.h10096c.8xlarge"}],
        "environment": {},
    }
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    out_yaml.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out_yaml


def parse_score_file(path: Path) -> dict[str, str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    b = data.get("benchmarks", {})

    def _pct(bench: str, key: str) -> str:
        m = (b.get(bench) or {}).get("metrics") or {}
        v = m.get(key)
        if v is None:
            return "-"
        return f"{float(v) * 100.0:.2f}%"

    mv = _pct("mvbench", "accuracy")
    ovo = _pct("ovo-bench", "official_macro_accuracy")
    ovb = _pct("ovbench", "macro16_accuracy")
    sb = _pct("streamingbench", "real_accuracy")

    vm_m = (b.get("video-mme-v2") or {}).get("metrics") or {}
    if vm_m.get("group_rating") is not None and vm_m.get("accuracy") is not None:
        vm = f"{float(vm_m['group_rating']):.2f} / {float(vm_m['accuracy']) * 100.0:.2f}%"
    else:
        vm = "-"

    # Compute simple 5-bench numeric average (using Video-MME-v2 group_rating on 0-100 scale)
    nums = []
    for bench, key, scale in (
        ("mvbench", "accuracy", 100.0),
        ("ovo-bench", "official_macro_accuracy", 100.0),
        ("ovbench", "macro16_accuracy", 100.0),
        ("streamingbench", "real_accuracy", 100.0),
        ("video-mme-v2", "group_rating", 1.0),
    ):
        v = ((b.get(bench) or {}).get("metrics") or {}).get(key)
        if v is not None:
            nums.append(float(v) * scale)
    avg = f"{sum(nums) / len(nums):.2f}" if len(nums) == 5 else "-"
    return {"mvbench": mv, "ovo_bench": ovo, "ovbench": ovb, "streamingbench": sb, "video_mme_v2": vm, "avg5": avg}


def print_summary() -> int:
    rows: list[tuple[str, Path]] = []
    hist_4b = Path("/share/result/ban/q35-4b-hsdp16-understanding-step4928-261211/eval-step2500/score.json")
    if hist_4b.is_file():
        rows.append(("4B SFT v2 1ep (old 1204 data)", hist_4b))
    if EVAL_DEST_ROOT.is_dir():
        for p in sorted(EVAL_DEST_ROOT.glob("*/score.json")):
            rows.append((p.parent.name, p))

    print("| 模型 | MVBench | OVO-Bench (Official Total Avg) | OVBench (Macro-16) | StreamingBench | Video-MME-v2 (Non-Lin / Acc) | 5项均值 |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for name, p in rows:
        s = parse_score_file(p)
        print(f"| {name} | {s['mvbench']} | {s['ovo_bench']} | {s['ovbench']} | {s['streamingbench']} | {s['video_mme_v2']} | {s['avg5']} |")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run-local", help="Prepare & execute local 8xH100 unified-eval")
    p_run.add_argument("--tag", required=True)
    p_run.add_argument("--ckpt", type=Path, required=True)
    p_run.add_argument("--benchmarks", nargs="*", default=None)
    p_run.add_argument("--replicas", type=int, default=8)
    p_run.add_argument("--prepare-only", action="store_true")

    p_mlp = sub.add_parser("gen-mlp", help="Prepare work dir & MLP 8xH100 eval manifest YAML")
    p_mlp.add_argument("--tag", required=True)
    p_mlp.add_argument("--ckpt", type=Path, required=True)
    p_mlp.add_argument("--benchmarks", nargs="*", default=None)
    p_mlp.add_argument("--yaml-out", type=Path, required=True)

    sub.add_parser("summary", help="Print unified 5-bench scorecard table")

    args = ap.parse_args()
    if args.cmd == "summary":
        return print_summary()
    if args.cmd == "run-local":
        work_dir, dest_dir, sh_path = prepare_eval_dir(
            args.tag, args.ckpt, benchmarks=args.benchmarks, replicas=args.replicas
        )
        print(f"Prepared {sh_path} -> dest={dest_dir}", flush=True)
        if args.prepare_only:
            return 0
        proc = subprocess.run(["bash", str(sh_path)], check=False)
        return proc.returncode
    if args.cmd == "gen-mlp":
        _, _, sh_path = prepare_eval_dir(args.tag, args.ckpt, benchmarks=args.benchmarks, replicas=8)
        y = write_mlp_eval_manifest(args.tag, sh_path, args.yaml_out)
        print(f"Prepared {sh_path} and MLP manifest {y}", flush=True)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
