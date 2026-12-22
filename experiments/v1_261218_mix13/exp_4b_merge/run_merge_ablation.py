#!/usr/bin/env python3
"""Run Task-Vector Diagnostics + Full 9-Recipe Merging Suite for the Qwen3.5-4B 5-Bench Experiment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from merge_qwen35 import compute_diagnostics, merge_experts

BASE_4B = Path("/share/models/Qwen3.5-4B")
EXP_ROOT = Path("/share/result/ban/exp-4b-merge-20261215")

DEFAULT_EXPERTS = {
    "mvbench": EXP_ROOT / "mvbench" / "checkpoint-full",
    "ovobench": EXP_ROOT / "ovobench" / "checkpoint-full",
    "ovbench": EXP_ROOT / "ovbench" / "checkpoint-full",
    "streamingbench": EXP_ROOT / "streamingbench" / "checkpoint-full",
    "videomme": EXP_ROOT / "videomme" / "checkpoint-full",
}

RECIPES = [
    ("01_linear_soup", dict(method="linear_soup", lam=1.0, normalize_norms=False)),
    ("02_task_arith_raw_lam035", dict(method="task_arithmetic", lam=0.35, normalize_norms=False)),
    ("03_task_arith_norm_lam035", dict(method="task_arithmetic", lam=0.35, normalize_norms=True)),
    ("04_ties_d30_lam070", dict(method="ties", lam=0.70, density=0.30, normalize_norms=True)),
    ("05_dare_linear_d50_lam030", dict(method="dare_linear", lam=0.30, density=0.50, normalize_norms=True)),
    ("06_dare_ties_d50_lam030", dict(method="dare_ties", lam=0.30, density=0.50, normalize_norms=True)),
    ("07_breadcrumbs_d30_g01_lam070", dict(method="breadcrumbs", lam=0.70, density=0.30, top_gamma=0.01, normalize_norms=True)),
    ("08_della_d50_lam030", dict(method="della", lam=0.30, density=0.50, della_eps=0.15, normalize_norms=True)),
    ("09_dare_ties_head025", dict(method="dare_ties", lam=0.30, density=0.50, normalize_norms=True, head_scale=0.25)),
]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=BASE_4B)
    p.add_argument("--exp-root", type=Path, default=EXP_ROOT)
    p.add_argument("--device", default="cuda")
    p.add_argument("--only", nargs="*", default=None, help="Optional subset of recipe names")
    args = p.parse_args()

    experts = {name: args.exp_root / name / "checkpoint-full" for name in DEFAULT_EXPERTS}
    missing = [f"{k}: {v}" for k, v in experts.items() if not v.exists()]
    if missing:
        raise SystemExit("Missing trained expert checkpoints:\n  " + "\n  ".join(missing))

    merged_root = args.exp_root / "merged"
    merged_root.mkdir(parents=True, exist_ok=True)

    diag_path = merged_root / "task_vector_diagnostics.json"
    if diag_path.is_file():
        print(f"[1/2] Loaded cached task vector diagnostics from {diag_path}", flush=True)
        diag = json.loads(diag_path.read_text(encoding="utf-8"))
    else:
        print("[1/2] Computing 5-expert task vector diagnostics (L2 norms + pairwise cosine)...", flush=True)
        diag = compute_diagnostics(args.base, experts, out_json=diag_path)
    print("  Global L2 norms:", json.dumps(diag["global_l2_norm"], ensure_ascii=False), flush=True)
    print("  Pairwise cosine:", json.dumps(diag["pairwise_cosine"], ensure_ascii=False), flush=True)

    weights = [1.0] * len(experts)
    summary = []
    for name, cfg in RECIPES:
        if args.only and name not in args.only:
            continue
        out_dir = merged_root / name
        print(f"[2/2] Merging recipe '{name}' -> {out_dir} ...", flush=True)
        meta = merge_experts(
            base_dir=args.base,
            experts=experts,
            output_dir=out_dir,
            weights=weights,
            device=args.device,
            precomputed_diag=diag,
            **cfg,
        )
        print(f"      done in {meta['elapsed_s']}s (merged_delta_l2={meta['merged_delta_l2']})", flush=True)
        summary.append({"name": name, "path": str(out_dir), "meta": meta})

    (merged_root / "recipes_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"\nAll {len(summary)} merged checkpoints ready under {merged_root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
