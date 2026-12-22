#!/usr/bin/env python3
"""Validate and submit all 6 x 16-GPU Qwen3.5-4B 1-epoch SFT + Merge experiment jobs to MLP."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
SUBMIT_HELPER = Path("/all-flash/code/sft-pipeline-understanding/submit_job.py")
MANIFEST_DIR = SCRIPT_DIR / "manifests"
OUT_JSON = SCRIPT_DIR / "submissions.json"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--apply", action="store_true", help="Actually submit to MLP (default: dry-run + check only)")
    p.add_argument("--only", nargs="*", default=None, help="Optional subset of manifest stems, e.g. 00_joint_control")
    args = p.parse_args()

    manifests = sorted(MANIFEST_DIR.glob("*.yaml"))
    if args.only:
        want = set(args.only)
        manifests = [m for m in manifests if m.stem in want]
    if not manifests:
        raise SystemExit("No matching manifests found.")

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    results = []
    for m in manifests:
        per_out = SCRIPT_DIR / f".sub_{m.stem}.json"
        idem_key = f"exp4b-{m.stem.replace('_', '-')}-{ts}"
        cmd = [
            sys.executable,
            str(SUBMIT_HELPER),
            "--manifest",
            str(m),
            "--rdma-enabled",
            "--idempotency-key",
            idem_key,
            "--json-out",
            str(per_out),
        ]
        if args.apply:
            cmd.append("--apply")
        print(f"=== {'SUBMITTING' if args.apply else 'CHECKING'} {m.name} ===", flush=True)
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            raise SystemExit(proc.returncode)
        if args.apply and per_out.exists():
            results.append(json.loads(per_out.read_text(encoding="utf-8")))
            per_out.unlink(missing_ok=True)

    if args.apply:
        OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nSubmitted {len(results)} jobs -> {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
