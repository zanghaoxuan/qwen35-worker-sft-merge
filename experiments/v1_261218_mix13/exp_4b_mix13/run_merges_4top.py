#!/usr/bin/env python3
"""Run task-vector diagnostics and build the Top-4 winning parameter merges on E1..E4 (Qwen3.5-4B mix13)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

sys.path.insert(0, "/all-flash/code/qwen35-fast-sft/exp_4b_merge")
from merge_qwen35 import compute_diagnostics, merge_experts

BASE = Path("/share/models/Qwen3.5-4B")
EXP_ROOT = Path("/share/result/ban/exp-4b-worker-mix13-20261216")
MERGED_ROOT = EXP_ROOT / "merged"
MERGED_ROOT.mkdir(parents=True, exist_ok=True)

EXPERTS = {
    "e1_offline_vu": EXP_ROOT / "e1_offline_vu" / "checkpoint-full",
    "e2_online_vu": EXP_ROOT / "e2_online_vu" / "checkpoint-full",
    "e3_proactive_qa": EXP_ROOT / "e3_proactive_qa" / "checkpoint-full",
    "e4_proactive_reason": EXP_ROOT / "e4_proactive_reason" / "checkpoint-full",
}

# Exact Top-4 winning merge methods from the prior 16-model 4B merge study:
RECIPES = [
    (
        "01_breadcrumbs_d30_g01_lam070",
        dict(method="breadcrumbs", density=0.30, top_gamma=0.01, lam=0.70, normalize_norms=True),
    ),
    (
        "02_linear_soup",
        dict(method="linear_soup", lam=1.0, normalize_norms=False),
    ),
    (
        "03_ties_d30_lam070",
        dict(method="ties", density=0.30, lam=0.70, normalize_norms=True),
    ),
    (
        "04_dare_linear_d50_lam030",
        dict(method="dare_linear", density=0.50, lam=0.30, normalize_norms=True, seed=42),
    ),
]


def main() -> None:
    for name, path in EXPERTS.items():
        assert (path / "model.safetensors.index.json").exists(), f"Missing expert checkpoint: {path}"

    print("[1/2] Running E1..E4 task-vector diagnostics (L2 norms + pairwise cosines)...", flush=True)
    diag = compute_diagnostics(BASE, EXPERTS, out_json=MERGED_ROOT / "diagnostics_e1_e4.json")
    print(json.dumps(diag, indent=2), flush=True)

    print("\n[2/2] Building Top-4 winning merges...", flush=True)
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    results = {}
    for tag, kwargs in RECIPES:
        out_dir = MERGED_ROOT / tag
        if (out_dir / "merge_meta.json").exists() and (out_dir / "model.safetensors.index.json").exists():
            print(f"  [skip] {tag} already exists", flush=True)
            continue
        t0 = time.perf_counter()
        meta = merge_experts(
            base_dir=BASE,
            experts=EXPERTS,
            output_dir=out_dir,
            weights=[1.0] * len(EXPERTS),
            precomputed_diag=diag,
            device=dev,
            **kwargs,
        )
        print(f"  [OK] {tag} in {time.perf_counter()-t0:.1f}s -> {out_dir}", flush=True)
        results[tag] = meta
    (MERGED_ROOT / "all_merges_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n[DONE] All 4 merged checkpoints ready under", MERGED_ROOT, flush=True)


if __name__ == "__main__":
    main()
