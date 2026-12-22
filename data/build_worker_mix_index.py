#!/usr/bin/env python3
"""Build zero-copy, strictly per-step bench-balanced index `worker-mix-20261216-v1`.

Reads all 13 verified submissions under `/share/train/datasets/worker-submissions/*/20261216/`
and produces:
  - `mix_index.sqlite`: zero-copy byte-offset index (file, offset, size, benchmark, task, est_tokens)
  - `plans.json`: exact per-step 64-sample step lists for:
      * `joint_13bench`: 2,000 steps (every step = 12 benches x 5 + 4 text = 64; 128,000 samples)
      * `e1_offline_vu`: 500 steps (20 mvbench + 20 video-mme-v2 + 20 scene-bench + 4 text = 64)
      * `e2_online_vu`:  500 steps (20 ovo-bench + 20 ovbench + 20 streamingbench + 4 text = 64)
      * `e3_proactive_qa`: 500 steps (20 proactivevideoqa + 20 egoproactive + 20 omnimmi + 4 text = 64)
      * `e4_proactive_reason`: 500 steps (20 ipibench + 20 interactionbench + 20 spot-bench + 4 text = 64)
    Note: E1 U E2 U E3 U E4 == exact 1:1 partition of the 128,000 samples in `joint_13bench`!
  - `audit.json`: exact counts, task distributions, repeat factors, and per-step verification.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import random
import sqlite3
import time
from pathlib import Path
from typing import Any

SUB_ROOT = Path("/share/train/datasets/worker-submissions")
OUT_DIR = SUB_ROOT / "_mix-indexes" / "worker-mix-20261216-v1"
DATE_STR = "20261216"
SEED = 42
PER_BENCH_TARGET = 10_000
TEXT_TARGET = 8_000
MAX_FRAMES = 64

VIDEO_BENCHES = [
    "ovo-bench",
    "video-mme-v2",
    "scene-bench",
    "mvbench",
    "ovbench",
    "streamingbench",
    "proactivevideoqa",
    "egoproactive",
    "omnimmi",
    "ipibench",
    "interactionbench",
    "spot-bench",
]

EXPERT_GROUPS = {
    "e1_offline_vu": ["mvbench", "video-mme-v2", "scene-bench"],
    "e2_online_vu": ["ovo-bench", "ovbench", "streamingbench"],
    "e3_proactive_qa": ["proactivevideoqa", "egoproactive", "omnimmi"],
    "e4_proactive_reason": ["ipibench", "interactionbench", "spot-bench"],
}


def estimate_tokens(row: dict[str, Any]) -> int:
    """Fast zero-I/O token estimate at 448px, 1fps, max_frames=64 for LPT packing."""
    msgs = row.get("messages") or []
    txt_chars = sum(len(str(m.get("content", ""))) for m in msgs)
    txt_toks = max(32, int(txt_chars / 3.2) + 40)
    media = row.get("media")
    if media is None:
        return txt_toks
    mtype = media.get("type")
    if mtype == "frames":
        n_frames = min(MAX_FRAMES, max(2, len(media.get("frames") or [])))
    else:
        st = float(media.get("start_s") or 0.0)
        en = media.get("end_s")
        if en is not None and float(en) > st:
            dur = float(en) - st
        else:
            dur = 12.0  # typical short MVBench clip
        fps = float(media.get("fps") or 1.0)
        n_frames = min(MAX_FRAMES, max(2, int(math.ceil(dur * fps))))
    # At long_side=448 (16:9 -> 448x256 -> 14x8 = 112 visual tokens per 2-frame temporal patch)
    t_patches = (n_frames + 1) // 2
    vis_toks = t_patches * 112
    return vis_toks + txt_toks


def scan_jsonl_offsets(path: Path, benchmark: str) -> list[dict[str, Any]]:
    records = []
    with path.open("rb") as f:
        while True:
            off = f.tell()
            raw = f.readline()
            if not raw:
                break
            if not raw.strip():
                continue
            row = json.loads(raw)
            meta = row.get("meta") or {}
            records.append({
                "file": str(path),
                "offset": off,
                "size": len(raw),
                "id": row["id"],
                "benchmark": benchmark,
                "task": str(row.get("task") or "default"),
                "source_video_id": row.get("source_video_id"),
                "src_ds": str(meta.get("source_dataset") or ""),
                "format": str(meta.get("format") or ""),
                "lang": str(meta.get("lang") or ""),
                "ans": str(row["messages"][-1]["content"]).strip() if row.get("messages") else "",
                "est_tokens": estimate_tokens(row),
            })
    return records


def stratified_sample_exact(
    records: list[dict[str, Any]],
    target: int,
    key_fn,
    rng: random.Random,
    *,
    video_diverse: bool = True,
) -> list[dict[str, Any]]:
    """Sample `target` items balanced across strata `key_fn(r)` (water-filling cap, zero waste)."""
    if target <= 0:
        return []
    if not records:
        raise ValueError(f"Cannot sample target={target} from empty records!")
    by_stratum: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in records:
        by_stratum[str(key_fn(r))].append(r)

    # Order within each stratum to maximize unique mother videos first
    ordered_strata: dict[str, list[dict[str, Any]]] = {}
    for s_key in sorted(by_stratum.keys()):
        bucket = by_stratum[s_key]
        if video_diverse:
            by_vid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
            for item in bucket:
                by_vid[str(item["source_video_id"] or item["id"])].append(item)
            vids = sorted(by_vid.keys())
            rng.shuffle(vids)
            for v in vids:
                rng.shuffle(by_vid[v])
            rr: list[dict[str, Any]] = []
            active_vids = list(vids)
            idx = 0
            while active_vids:
                next_vids = []
                for v in active_vids:
                    lst = by_vid[v]
                    if idx < len(lst):
                        rr.append(lst[idx])
                        if idx + 1 < len(lst):
                            next_vids.append(v)
                active_vids = next_vids
                idx += 1
            ordered_strata[s_key] = rr
        else:
            b_copy = list(bucket)
            rng.shuffle(b_copy)
            ordered_strata[s_key] = b_copy

    strata_keys = sorted(ordered_strata.keys())
    total_avail = sum(len(v) for v in ordered_strata.values())

    if target <= total_avail:
        # Water-filling allocation across strata so smaller strata keep 100% and large strata cap evenly
        alloc = {k: 0 for k in strata_keys}
        rem = target
        active = list(strata_keys)
        while rem > 0 and active:
            share = max(1, rem // len(active))
            next_active = []
            for k in active:
                if rem <= 0:
                    break
                avail = len(ordered_strata[k]) - alloc[k]
                take = min(avail, share, rem)
                alloc[k] += take
                rem -= take
                if len(ordered_strata[k]) - alloc[k] > 0:
                    next_active.append(k)
            active = next_active
        chosen = []
        for k in strata_keys:
            chosen.extend(ordered_strata[k][: alloc[k]])
    else:
        # Upsample cleanly by cycling whole shuffled epochs
        chosen = []
        while len(chosen) < target:
            epoch_pool = list(records)
            rng.shuffle(epoch_pool)
            need = target - len(chosen)
            chosen.extend(epoch_pool[:need])

    assert len(chosen) == target, f"Expected {target}, got {len(chosen)}"
    rng.shuffle(chosen)
    return chosen


def select_bench_pool(bench: str, files: list[dict[str, Any]], target: int, rng: random.Random) -> list[dict[str, Any]]:
    by_file: dict[str, list[dict[str, Any]]] = {}
    all_recs: list[dict[str, Any]] = []
    for fspec in files:
        p = Path(fspec["path"])
        recs = scan_jsonl_offsets(p, bench)
        by_file[p.name] = recs
        all_recs.extend(recs)

    if bench == "mvbench":
        # 8,000 balanced MCQ across 20 tasks (400/task) + ALL 2,000 CoT
        cot = list(by_file.get("train_cot.jsonl", []))
        mcq = list(by_file.get("train.jsonl", []))
        mcq_pick = stratified_sample_exact(mcq, target - len(cot), lambda r: r["task"], rng)
        pool = mcq_pick + cot
        rng.shuffle(pool)
        return pool

    if bench == "ovo-bench":
        # 2,500 each of ACR / ASI / OJR / SSR (within SSR preserve Yes/No balance)
        return stratified_sample_exact(
            all_recs, target, lambda r: f"{r['task']}:{r['ans']}" if r["task"] == "SSR" else r["task"], rng
        )

    if bench == "video-mme-v2":
        # 2,500 each of COIN / NExT-QA / PerceptionTest / TimeLens-100K
        return stratified_sample_exact(all_recs, target, lambda r: r["src_ds"] or r["task"], rng)

    if bench == "scene-bench":
        # 5,000 MCQ + 5,000 open QA, each balanced across C1-C9
        mcq = [r for r in all_recs if r["format"] == "mcq"]
        qa = [r for r in all_recs if r["format"] != "mcq"]
        p1 = stratified_sample_exact(mcq, target // 2, lambda r: r["task"], rng)
        p2 = stratified_sample_exact(qa, target - len(p1), lambda r: r["task"], rng)
        pool = p1 + p2
        rng.shuffle(pool)
        return pool

    if bench == "ovbench":
        # 9-task water-filling cap (rare tasks 100% kept, Step Verification & Object Position capped)
        return stratified_sample_exact(all_recs, target, lambda r: r["task"], rng)

    if bench == "streamingbench":
        # Keep 100% of NExT-QA & ActivityNet, fill remainder from EgoIT balanced by answer letter
        non_ego = [r for r in all_recs if "ego" not in r["task"].lower()]
        ego = [r for r in all_recs if "ego" in r["task"].lower()]
        need_ego = max(0, target - len(non_ego))
        ego_pick = stratified_sample_exact(ego, need_ego, lambda r: r["ans"], rng)
        pool = non_ego[:target] + ego_pick
        rng.shuffle(pool)
        return pool[:target]

    if bench == "interactionbench":
        # Keep 100% of counting & procedural_step (boosts OVO REC & streaming state), balance captions & MCQ
        priority = [r for r in all_recs if r["task"] in ("cumulative_count", "sports_count", "procedural_step")]
        other = [r for r in all_recs if r["task"] not in ("cumulative_count", "sports_count", "procedural_step")]
        if len(priority) >= target:
            return stratified_sample_exact(priority, target, lambda r: r["task"], rng)
        rem = target - len(priority)
        other_pick = stratified_sample_exact(other, rem, lambda r: r["task"], rng)
        pool = priority + other_pick
        rng.shuffle(pool)
        return pool

    if bench == "spot-bench":
        # Rich open-ended 4 tasks (sqa/spg/si/ui: 1,352) -> 4,000 (~2.96x); balanced abd (4,000) -> 6,000 (1.5x)
        open4 = list(by_file.get("train.jsonl", []))
        abd = list(by_file.get("train_abd_balanced.jsonl", []))
        p_open = stratified_sample_exact(open4, 4000, lambda r: r["task"], rng)
        # Keep start/finish strictly 50/50 in abd (3,000 + 3,000)
        abd_s = [r for r in abd if r["ans"] == "start"]
        abd_f = [r for r in abd if r["ans"] == "finish"]
        p_abd = (
            stratified_sample_exact(abd_s, 3000, lambda r: r["src_ds"], rng)
            + stratified_sample_exact(abd_f, 3000, lambda r: r["src_ds"], rng)
        )
        pool = p_open + p_abd
        rng.shuffle(pool)
        return pool

    if bench == "egoproactive":
        # Zero repeat (12,834 -> 10,000), balanced across 20261215-v1 and jev935
        return stratified_sample_exact(all_recs, target, lambda r: r["task"], rng)

    if bench == "omnimmi":
        # 2,710 -> 10,000 (3.69x) cycling whole shuffled epochs (preserving pa/pt + 4-task balance)
        return stratified_sample_exact(all_recs, target, lambda r: r["task"], rng)

    if bench == "general-text-instruct":
        # 6,000 -> 8,000 (4,000 EN + 4,000 ZH)
        en = [r for r in all_recs if r["lang"] == "en"]
        zh = [r for r in all_recs if r["lang"] == "zh"]
        if en and zh:
            p_en = stratified_sample_exact(en, target // 2, lambda r: r["task"], rng, video_diverse=False)
            p_zh = stratified_sample_exact(zh, target - len(p_en), lambda r: r["task"], rng, video_diverse=False)
            pool = p_en + p_zh
            rng.shuffle(pool)
            return pool
        return stratified_sample_exact(all_recs, target, lambda r: r["task"], rng, video_diverse=False)

    # Default (proactivevideoqa, ipibench)
    return stratified_sample_exact(all_recs, target, lambda r: r["task"], rng)


def main() -> None:
    t0 = time.time()
    rng = random.Random(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Select exact balanced pools per benchmark
    selected: dict[str, list[dict[str, Any]]] = {}
    audit_benches: dict[str, Any] = {}

    for bench in VIDEO_BENCHES + ["general-text-instruct"]:
        sub = json.loads((SUB_ROOT / bench / DATE_STR / "SUBMISSION.json").read_text(encoding="utf-8"))
        tgt = TEXT_TARGET if bench == "general-text-instruct" else PER_BENCH_TARGET
        raw_total = sum(x["num_samples"] for x in sub["exact_train_files"])
        pool = select_bench_pool(bench, sub["exact_train_files"], tgt, rng)
        selected[bench] = pool
        uniq_ids = len({r["id"] for r in pool})
        task_dist = dict(collections.Counter(r["task"] for r in pool).most_common(12))
        audit_benches[bench] = {
            "raw_total": raw_total,
            "selected": len(pool),
            "unique_selected": uniq_ids,
            "effective_repeat": round(len(pool) / max(1, raw_total), 3),
            "mean_est_tokens": round(sum(r["est_tokens"] for r in pool) / len(pool), 1),
            "top_tasks": task_dist,
        }
        print(f"[select] {bench:22s}: raw={raw_total:6d} -> sel={len(pool):5d} (uniq={uniq_ids:5d}, rep={audit_benches[bench]['effective_repeat']:.2f}x, est_tok={audit_benches[bench]['mean_est_tokens']:.0f})", flush=True)

    # 2. Write flat unique rows table + plan index mappings into SQLite
    db_path = OUT_DIR / "mix_index.sqlite"
    if db_path.exists():
        db_path.unlink()
    con = sqlite3.connect(str(db_path))
    con.execute("""
        CREATE TABLE samples (
            idx INTEGER PRIMARY KEY,
            benchmark TEXT NOT NULL,
            task TEXT NOT NULL,
            sample_id TEXT NOT NULL,
            file TEXT NOT NULL,
            offset INTEGER NOT NULL,
            size INTEGER NOT NULL,
            est_tokens INTEGER NOT NULL
        )
    """)
    con.execute("""
        CREATE TABLE val_samples (
            idx INTEGER PRIMARY KEY,
            benchmark TEXT NOT NULL,
            task TEXT NOT NULL,
            sample_id TEXT NOT NULL,
            file TEXT NOT NULL,
            offset INTEGER NOT NULL,
            size INTEGER NOT NULL,
            est_tokens INTEGER NOT NULL
        )
    """)

    # Assign contiguous indices per bench (each bench gets its own exact 10,000 slots; text gets 8,000 slots -> 128,000 rows!)
    bench_indices: dict[str, list[int]] = {}
    rows_to_insert = []
    cur_idx = 0
    for bench in VIDEO_BENCHES + ["general-text-instruct"]:
        idxs = []
        for r in selected[bench]:
            rows_to_insert.append((cur_idx, bench, r["task"], r["id"], r["file"], r["offset"], r["size"], r["est_tokens"]))
            idxs.append(cur_idx)
            cur_idx += 1
        bench_indices[bench] = idxs
    con.executemany("INSERT INTO samples VALUES (?,?,?,?,?,?,?,?)", rows_to_insert)

    # Also index all val.jsonl files across all 13 benches
    val_rows = []
    val_counts: dict[str, int] = {}
    v_idx = 0
    for bench in VIDEO_BENCHES + ["general-text-instruct"]:
        sub = json.loads((SUB_ROOT / bench / DATE_STR / "SUBMISSION.json").read_text(encoding="utf-8"))
        cnt = 0
        for vf in sub.get("val_files", []):
            recs = scan_jsonl_offsets(Path(vf["path"]), bench)
            for r in recs:
                val_rows.append((v_idx, bench, r["task"], r["id"], r["file"], r["offset"], r["size"], r["est_tokens"]))
                v_idx += 1
                cnt += 1
        if cnt:
            val_counts[bench] = cnt
    con.executemany("INSERT INTO val_samples VALUES (?,?,?,?,?,?,?,?)", val_rows)
    con.execute("CREATE INDEX idx_samples_bench ON samples(benchmark)")
    con.execute("CREATE INDEX idx_val_bench ON val_samples(benchmark)")
    con.commit()
    con.close()

    # 3. Build exact per-step plans (64 samples/step)
    # 3a. Joint 13-bench plan: 2,000 steps; each step = 12 benches x 5 + 4 text = 64
    joint_steps: list[list[int]] = []
    for s in range(2000):
        step_ids: list[int] = []
        for b in VIDEO_BENCHES:
            step_ids.extend(bench_indices[b][s * 5 : (s + 1) * 5])
        step_ids.extend(bench_indices["general-text-instruct"][s * 4 : (s + 1) * 4])
        assert len(step_ids) == 64
        joint_steps.append(step_ids)

    # 3b. 4 Disjoint Balanced Domain Experts: 500 steps each; exact partition of ALL 128,000 indices!
    expert_plans: dict[str, list[list[int]]] = {}
    text_pool = bench_indices["general-text-instruct"]
    for ei, (ename, benches3) in enumerate(EXPERT_GROUPS.items()):
        t_slice = text_pool[ei * 2000 : (ei + 1) * 2000]
        steps: list[list[int]] = []
        for s in range(500):
            step_ids = []
            for b in benches3:
                step_ids.extend(bench_indices[b][s * 20 : (s + 1) * 20])
            step_ids.extend(t_slice[s * 4 : (s + 1) * 4])
            assert len(step_ids) == 64
            steps.append(step_ids)
        expert_plans[ename] = steps

    # Verify EXACT 1:1 set equality between Joint SFT and E1 U E2 U E3 U E4!
    joint_set = {i for st in joint_steps for i in st}
    union_set = {i for pl in expert_plans.values() for st in pl for i in st}
    assert len(joint_set) == 128_000 and joint_set == union_set, "Partition mismatch!"

    plans = {
        "schema_version": "worker-mix-plans.v1",
        "seed": SEED,
        "global_batch": 64,
        "total_samples": 128_000,
        "plans": {
            "joint_13bench": {"num_steps": len(joint_steps), "composition": "12 benches x 5 + 4 text = 64/step", "steps": joint_steps},
            **{
                ename: {
                    "num_steps": len(steps),
                    "benches": EXPERT_GROUPS[ename],
                    "composition": f"3 benches x 20 + 4 text = 64/step",
                    "steps": steps,
                }
                for ename, steps in expert_plans.items()
            },
        },
    }
    (OUT_DIR / "plans.json").write_text(json.dumps(plans), encoding="utf-8")

    audit = {
        "index_name": "worker-mix-20261216-v1",
        "source_root": str(SUB_ROOT),
        "source_date": DATE_STR,
        "seed": SEED,
        "global_batch": 64,
        "total_train_samples": 128_000,
        "total_val_samples": len(val_rows),
        "val_counts": val_counts,
        "exact_partition_verified": True,
        "benches": audit_benches,
        "plans_summary": {
            k: {"num_steps": v["num_steps"], "composition": v["composition"]}
            for k, v in plans["plans"].items()
        },
    }
    (OUT_DIR / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    os.chmod(OUT_DIR, 0o755)
    for ch in OUT_DIR.iterdir():
        os.chmod(ch, 0o644)

    print(f"\n[DONE] Built {OUT_DIR} in {time.time() - t0:.1f}s | 128,000 train + {len(val_rows)} val | Joint == E1 U E2 U E3 U E4 verified!")


if __name__ == "__main__":
    main()
