#!/usr/bin/env python3
"""Evaluate any Qwen3.5-4B checkpoint on the 7 held-out `val.jsonl` splits in `worker-mix-20261216-v1`.

Computes per-benchmark (stratified subsample, default 100 samples/bench -> 700 samples in ~2 min on 1xH100):
  - Mean sample-level cross-entropy loss & perplexity (lower is better; directly compares Base vs Joint vs Merges
    on the 6 proactive/given-time QA benches + OVBench val!)
  - Greedy open-answer generation statistics: mean generated tokens, empty/1-token collapse rate,
    token-F1 vs reference answer (for open QA) and exact-match (for short labels like start/finish or A/B/C/D).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path
import random
import re
import sqlite3
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

sys.path.insert(0, "/all-flash/code/qwen35-fast-sft")
from worker_sft_dataset import WorkerSFTV1Dataset, normalize_reasoning_messages

INDEX_DIR = Path("/share/train/datasets/worker-submissions/_mix-indexes/worker-mix-20261216-v1")


def _norm_tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9\u4e00-\u9fff]+", s.lower())


def _token_f1(pred: str, ref: str) -> float:
    pt = _norm_tokens(pred)
    rt = _norm_tokens(ref)
    if not pt or not rt:
        return 0.0
    pc = collections.Counter(pt)
    rc = collections.Counter(rt)
    common = sum((pc & rc).values())
    if common == 0:
        return 0.0
    p = common / len(pt)
    r = common / len(rt)
    return 2 * p * r / (p + r)


@torch.no_grad()
def evaluate_checkpoint(
    ckpt: Path,
    *,
    per_bench: int = 80,
    gen_per_bench: int = 24,
    max_new_tokens: int = 64,
    seed: int = 42,
    out_json: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    proc = AutoProcessor.from_pretrained(ckpt, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        ckpt, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda().eval()

    ds = WorkerSFTV1Dataset(INDEX_DIR, proc, table="val_samples", max_frames=64, image_size=448, max_seq_length=16384)
    by_bench: dict[str, list[int]] = collections.defaultdict(list)
    for idx, r in enumerate(ds.rows):
        by_bench[r[0]].append(idx)

    rng = random.Random(seed)
    summary: dict[str, Any] = {}
    all_losses = []
    all_f1s = []

    for bench in sorted(by_bench.keys()):
        idxs = list(by_bench[bench])
        rng.shuffle(idxs)
        picked = idxs[: min(per_bench, len(idxs))]

        losses = []
        f1s = []
        em_hits = 0
        gen_lens = []
        collapse_1tok = 0
        n_gen = 0
        samples_preview = []

        for k, idx in enumerate(picked):
            try:
                batch, audit = ds[idx]
            except Exception:
                continue
            inp = {
                k2: v2.cuda(non_blocking=True)
                for k2, v2 in batch.items()
                if k2 in ("input_ids", "attention_mask", "position_ids", "mm_token_type_ids", "pixel_values_videos", "video_grid_thw")
            }
            lbl = batch["labels"][0].cuda(non_blocking=True)
            pos = torch.where(lbl[1:] != -100)[0]
            if pos.numel() == 0:
                continue
            out = model(**inp, use_cache=False, logits_to_keep=pos)
            logits = out.logits.squeeze(0).float()
            loss = float(F.cross_entropy(logits, lbl[pos + 1], reduction="mean").item())
            if math.isfinite(loss):
                losses.append(loss)

            # Optional greedy generation check on first `gen_per_bench` items
            if k < gen_per_bench:
                prompt_len = int(pos[0].item()) + 1
                gen_inp = {
                    "input_ids": inp["input_ids"][:, :prompt_len],
                    "attention_mask": inp["attention_mask"][:, :prompt_len],
                }
                if "pixel_values_videos" in inp:
                    gen_inp["pixel_values_videos"] = inp["pixel_values_videos"]
                    gen_inp["video_grid_thw"] = inp["video_grid_thw"]
                gen_ids = model.generate(
                    **gen_inp,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=proc.tokenizer.pad_token_id or proc.tokenizer.eos_token_id,
                )
                new_ids = gen_ids[0, prompt_len:]
                pred_txt = proc.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
                ref_txt = proc.tokenizer.decode(lbl[pos + 1], skip_special_tokens=True).strip()
                n_tok = int(new_ids.numel())
                gen_lens.append(n_tok)
                if len(pred_txt) <= 2:
                    collapse_1tok += 1
                f1 = _token_f1(pred_txt, ref_txt)
                f1s.append(f1)
                if pred_txt.strip().lower() == ref_txt.strip().lower():
                    em_hits += 1
                n_gen += 1
                if len(samples_preview) < 2:
                    samples_preview.append({"id": audit["trace_id"], "ref": ref_txt[:120], "pred": pred_txt[:120], "f1": round(f1, 3)})

        mean_loss = sum(losses) / max(1, len(losses))
        mean_f1 = sum(f1s) / max(1, len(f1s))
        all_losses.append(mean_loss)
        all_f1s.append(mean_f1)
        summary[bench] = {
            "n_loss": len(losses),
            "val_ce_loss": round(mean_loss, 4),
            "val_ppl": round(math.exp(min(20.0, mean_loss)), 3),
            "n_gen": n_gen,
            "token_f1": round(mean_f1 * 100.0, 2),
            "exact_match": round(em_hits / max(1, n_gen) * 100.0, 2),
            "mean_gen_toks": round(sum(gen_lens) / max(1, len(gen_lens)), 1),
            "short_reply_rate": round(collapse_1tok / max(1, n_gen) * 100.0, 1),
            "samples": samples_preview,
        }
        print(
            f"  [val] {bench:18s} | loss={summary[bench]['val_ce_loss']:.4f} | F1={summary[bench]['token_f1']:5.2f}% | "
            f"EM={summary[bench]['exact_match']:5.2f}% | avg_tok={summary[bench]['mean_gen_toks']:4.1f} | short={summary[bench]['short_reply_rate']:4.1f}%",
            flush=True,
        )

    res = {
        "checkpoint": str(ckpt),
        "wall_s": round(time.perf_counter() - t0, 1),
        "macro_val_ce_loss": round(sum(all_losses) / max(1, len(all_losses)), 4),
        "macro_token_f1": round(sum(all_f1s) / max(1, len(all_f1s)) * 100.0, 2),
        "benchmarks": summary,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] {ckpt.name} macro_loss={res['macro_val_ce_loss']:.4f} macro_F1={res['macro_token_f1']:.2f}% in {res['wall_s']}s", flush=True)
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-bench", type=int, default=80)
    p.add_argument("--gen-per-bench", type=int, default=24)
    args = p.parse_args()
    evaluate_checkpoint(args.ckpt, per_bench=args.per_bench, gen_per_bench=args.gen_per_bench, out_json=args.out)


if __name__ == "__main__":
    main()
