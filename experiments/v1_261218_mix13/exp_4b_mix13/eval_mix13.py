#!/usr/bin/env python3
"""Run unified-eval (5 official Understanding Benchmarks) for exp-4b-worker-mix13-20261216
and print the exact scorecard table vs Qwen3.5-4B Base.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import yaml

EVAL_WORK_ROOT = Path("/all-flash/tmp/eval-runs/exp-4b-worker-mix13-20261216")
EVAL_DEST_ROOT = Path("/share/result/ban/exp-4b-worker-mix13-20261216/eval")

RUNTIME_DIR = "/all-flash/tmp/eval-runs/runtime-py311"
VENV_PY = "/all-flash/.venv/unified-eval-vllm/bin/python"
SRC_ROOT = "/all-flash/tmp/eval-runs/q35-9b-hsdp32-understanding-step2472-261208/source"
WORKER_SHA256 = "76e6c1f1dd8da6aee04d39c508181cdb44575206e9ffc5569c6dd9c1704db791"
RUNTIME_SHA256 = "7c11a000138814192acad90fa1f769e9a60687f7afcc3b5c5cd079a8578b460d"
WORKER_REVISION = "73ba51e445dd84b4a730ed27517b92461d2e1231"

BENCHMARKS = ["mvbench", "ovbench", "ovo-bench", "streamingbench", "video-mme-v2"]


def make_run_id(tag: str) -> str:
    return hashlib.sha256(f"exp-4b-worker-mix13-20261216:{tag}".encode("utf-8")).hexdigest()[:32]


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
            "model_name": f"mix13-{tag}",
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
  LOCAL_SCRATCH="/dev/shm/unified-eval-mix13-{tag}"
else
  LOCAL_SCRATCH="/tmp/unified-eval-mix13-{tag}"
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

echo "[$(date -u +%FT%TZ)] Launching {replicas} H100 replicas for mix13-{tag} (scratch=$LOCAL_SCRATCH)..."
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
    safe_name = f"eval-mix13-{tag}".replace("_", "-").lower()[:58]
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


def parse_score_file(path: Path) -> dict[str, object]:
    data = json.loads(path.read_text(encoding="utf-8"))
    b = data.get("benchmarks", {})

    def _num(bench: str, key: str, scale: float = 100.0) -> float | None:
        v = ((b.get(bench) or {}).get("metrics") or {}).get(key)
        return float(v) * scale if v is not None else None

    mv = _num("mvbench", "accuracy", 100.0)
    ovo = _num("ovo-bench", "official_macro_accuracy", 100.0)
    ovb = _num("ovbench", "macro16_accuracy", 100.0)
    sb = _num("streamingbench", "real_accuracy", 100.0)
    vm_nl = _num("video-mme-v2", "group_rating", 1.0)
    vm_acc = _num("video-mme-v2", "accuracy", 100.0)

    avg_nl = (sum([mv, ovo, ovb, sb, vm_nl]) / 5.0) if None not in (mv, ovo, ovb, sb, vm_nl) else None
    avg_acc = (sum([mv, ovo, ovb, sb, vm_acc]) / 5.0) if None not in (mv, ovo, ovb, sb, vm_acc) else None

    # OVO-Bench subtask breakdown (CRR / SSR / REC / 8-MCQ)
    ovo_sub = ((b.get("ovo-bench") or {}).get("metrics") or {}).get("subtask_accuracy") or {}
    return {
        "mv": mv, "ovo": ovo, "ovb": ovb, "sb": sb, "vm_nl": vm_nl, "vm_acc": vm_acc,
        "avg_nl": avg_nl, "avg_acc": avg_acc, "ovo_sub": ovo_sub,
    }


def _fmt(v: float | None, base: float | None = None, pct: bool = True) -> str:
    if v is None:
        return "-"
    s = f"{v:.2f}%" if pct else f"{v:.2f}"
    if base is not None:
        d = v - base
        sign = "+" if d >= 0 else ""
        s += f" ({sign}{d:.2f})"
    return s


def print_summary() -> int:
    refs = [
        ("Qwen3.5-4B Base", Path("/share/result/ban/exp-4b-merge-20261215/eval/00_qwen35_4b_base/score.json")),
        ("Prev 4B Joint (5-bench)", Path("/share/result/ban/exp-4b-merge-20261215/eval/06_joint_control/score.json")),
        ("Prev 4B Breadcrumbs (5-bench)", Path("/share/result/ban/exp-4b-merge-20261215/eval/m_07_breadcrumbs_d30_g01_lam070/score.json")),
    ]
    rows: list[tuple[str, Path]] = [(n, p) for n, p in refs if p.is_file()]
    if EVAL_DEST_ROOT.is_dir():
        for p in sorted(EVAL_DEST_ROOT.glob("*/score.json")):
            rows.append((p.parent.name, p))

    base_s = parse_score_file(refs[0][1]) if refs[0][1].is_file() else None
    print("| 模型 | MVBench | OVO-Bench (Official Total Avg) | OVBench (Macro-16) | StreamingBench | Video-MME-v2 (Non-Lin / Acc) | 5项均值 (NL / Acc) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for name, p in rows:
        s = parse_score_file(p)
        b = None if name == "Qwen3.5-4B Base" else base_s
        vm_str = f"{_fmt(s['vm_nl'], b['vm_nl'] if b else None, pct=False)} / {_fmt(s['vm_acc'], b['vm_acc'] if b else None, pct=True)}"
        avg_str = f"{_fmt(s['avg_nl'], b['avg_nl'] if b else None, pct=False)} / {_fmt(s['avg_acc'], b['avg_acc'] if b else None, pct=False)}"
        print(
            f"| {name} | {_fmt(s['mv'], b['mv'] if b else None)} | {_fmt(s['ovo'], b['ovo'] if b else None)} | "
            f"{_fmt(s['ovb'], b['ovb'] if b else None)} | {_fmt(s['sb'], b['sb'] if b else None)} | {vm_str} | {avg_str} |"
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run-local")
    p_run.add_argument("--tag", required=True)
    p_run.add_argument("--ckpt", type=Path, required=True)
    p_run.add_argument("--benchmarks", nargs="*", default=None)
    p_run.add_argument("--replicas", type=int, default=8)
    p_run.add_argument("--prepare-only", action="store_true")

    p_mlp = sub.add_parser("gen-mlp")
    p_mlp.add_argument("--tag", required=True)
    p_mlp.add_argument("--ckpt", type=Path, required=True)
    p_mlp.add_argument("--benchmarks", nargs="*", default=None)
    p_mlp.add_argument("--yaml-out", type=Path, required=True)

    sub.add_parser("summary")

    args = ap.parse_args()
    if args.cmd == "summary":
        return print_summary()
    if args.cmd == "run-local":
        _, dest_dir, sh_path = prepare_eval_dir(args.tag, args.ckpt, benchmarks=args.benchmarks, replicas=args.replicas)
        print(f"Prepared {sh_path} -> dest={dest_dir}", flush=True)
        if args.prepare_only:
            return 0
        return subprocess.run(["bash", str(sh_path)], check=False).returncode
    if args.cmd == "gen-mlp":
        _, _, sh_path = prepare_eval_dir(args.tag, args.ckpt, benchmarks=args.benchmarks, replicas=8)
        y = write_mlp_eval_manifest(args.tag, sh_path, args.yaml_out)
        print(f"Prepared {sh_path} and MLP manifest {y}", flush=True)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
