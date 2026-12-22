#!/usr/bin/env python3
"""Pre-extract 1-fps 448px JPEG frame caches (.vfc) for heavy long raw videos (OVO-Bench + long StreamingBench).

Zero mutation of /share/train/datasets/worker-submissions/ — stores compact single-file `.vfc` blobs under
`/all-flash/tmp/video-1fps-448-cache/<sha16>.vfc` so every MLP training worker reads 64 frames via `os.pread`
in ~35ms instead of 17,000-28,000ms of redundant 1080p 30fps CPU H.264 decoding!
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
import struct
import sys
import time

import av
from PIL import Image

INDEX_DB = Path("/share/train/datasets/worker-submissions/_mix-indexes/worker-mix-20261216-v1/mix_index.sqlite")
CACHE_DIR = Path("/all-flash/tmp/video-1fps-448-cache")
IMAGE_SIZE = 448
JPEG_QUALITY = 90
MAGIC = b"VFC1"


def canvas_size(width: int, height: int, limit: int = IMAGE_SIZE) -> tuple[int, int]:
    scale = min(1.0, float(limit) / max(1, max(width, height))) if limit else 1.0
    cw = max(32, int(round(width * scale / 32.0)) * 32)
    ch = max(32, int(round(height * scale / 32.0)) * 32)
    return cw, ch


def video_cache_key(path: str) -> str:
    return hashlib.sha256(path.encode("utf-8")).hexdigest()[:16]


def extract_one(task: tuple[str, float]) -> tuple[str, int, int, float, str]:
    path, max_end = task
    key = video_cache_key(path)
    out_path = CACHE_DIR / f"{key}.vfc"
    if out_path.exists() and out_path.stat().st_size > 64:
        return (key, 0, 0, 0.0, "cached")

    t0 = time.perf_counter()
    target_wh: tuple[int, int] | None = None
    jpegs: list[tuple[float, bytes]] = []

    def _run(skip_mode: str | None) -> list[tuple[float, bytes]]:
        nonlocal target_wh
        out: list[tuple[float, bytes]] = []
        with av.open(path, metadata_errors="surrogateescape") as container:
            vstreams = container.streams.video
            if not vstreams:
                return out
            st = vstreams[0]
            st.codec_context.thread_count = 1
            if skip_mode:
                try:
                    st.codec_context.skip_frame = skip_mode
                except Exception:
                    pass
            tb = float(st.time_base) if st.time_base else 1e-3
            ori = float(st.start_time or 0) * tb
            next_t = 0.0
            stop_t = (max_end + 2.0) if max_end > 0 else 1e9
            fc = 0
            for f in container.decode(st):
                if f.pts is not None:
                    ft = float(f.pts) * tb - ori
                else:
                    avg_fps = float(st.average_rate) if st.average_rate else 25.0
                    ft = fc / max(1.0, avg_fps)
                fc += 1
                if ft > stop_t:
                    break
                if ft + 0.04 >= next_t:
                    im = f.to_image().convert("RGB")
                    if target_wh is None:
                        target_wh = canvas_size(*im.size, IMAGE_SIZE)
                    im = im.resize(target_wh, Image.Resampling.BICUBIC)
                    buf = io.BytesIO()
                    im.save(buf, format="JPEG", quality=JPEG_QUALITY)
                    out.append((round(max(0.0, ft), 3), buf.getvalue()))
                    next_t = max(ft + 0.96, next_t + 1.0)
        return out

    try:
        jpegs = _run("NONREF")
        if len(jpegs) < 2:
            jpegs = _run(None)
    except Exception as exc:
        try:
            jpegs = _run(None)
        except Exception as exc2:
            return (key, 0, 0, time.perf_counter() - t0, f"err:{exc2}")

    if not jpegs or target_wh is None:
        return (key, 0, 0, time.perf_counter() - t0, "empty")

    # Pack into single VFC1 file: [4B magic][4B header_len][JSON header][JPEG bytes...]
    # Compute header with exact file offsets (2-pass because header_len depends on offset string digits)
    def _build_header(base_off: int) -> bytes:
        entries = []
        off = base_off
        for ts, blob in jpegs:
            entries.append([ts, off, len(blob)])
            off += len(blob)
        hdr = {
            "path": path,
            "w": target_wh[0],
            "h": target_wh[1],
            "fps": 1.0,
            "max_end": round(max_end, 2),
            "frames": entries,
        }
        return json.dumps(hdr, separators=(",", ":")).encode("utf-8")

    # Converge exact header length (at most 2 iterations)
    hdr_bytes = _build_header(8)
    for _ in range(4):
        new_hdr = _build_header(8 + len(hdr_bytes))
        if len(new_hdr) == len(hdr_bytes):
            hdr_bytes = new_hdr
            break
        # Pad header with spaces to fixed length if digits grew
        pad = len(new_hdr) - len(hdr_bytes)
        if pad > 0:
            hdr_bytes = new_hdr
        else:
            hdr_bytes = new_hdr + b" " * (-pad)
            break

    tmp_path = CACHE_DIR / f".{key}.vfc.tmp.{os.getpid()}"
    total_bytes = 8 + len(hdr_bytes) + sum(len(b) for _, b in jpegs)
    with tmp_path.open("wb") as wf:
        wf.write(MAGIC)
        wf.write(struct.pack("<I", len(hdr_bytes)))
        wf.write(hdr_bytes)
        for _, blob in jpegs:
            wf.write(blob)
    os.chmod(tmp_path, 0o644)
    os.replace(tmp_path, out_path)
    return (key, len(jpegs), total_bytes, time.perf_counter() - t0, "ok")


def main() -> None:
    t_all = time.perf_counter()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    os.chmod(CACHE_DIR, 0o755)

    con = sqlite3.connect(f"file:{INDEX_DB}?mode=ro", uri=True)
    targets: dict[str, float] = {}

    # 1. ALL unique ovo-bench videos (1,077 raw 1080p YouCook2/Ego4D videos)
    for fp, off, sz in con.execute("SELECT file, offset, size FROM samples WHERE benchmark='ovo-bench'"):
        with open(fp, "rb") as f:
            f.seek(off)
            r = json.loads(f.read(sz))
        m = r["media"]
        p = m["path"]
        en = float(m.get("end_s") or 0.0)
        targets[p] = max(targets.get(p, 0.0), en)

    # 2. Long streamingbench videos (clip > 90s or file > 80MB with end_s <= 600s)
    sb_long = 0
    for fp, off, sz in con.execute("SELECT file, offset, size FROM samples WHERE benchmark='streamingbench'"):
        with open(fp, "rb") as f:
            f.seek(off)
            r = json.loads(f.read(sz))
        m = r["media"]
        st = float(m.get("start_s") or 0.0)
        en = float(m.get("end_s") or 0.0)
        if en - st > 90.0 and en <= 900.0:
            p = m["path"]
            if p not in targets:
                sb_long += 1
            targets[p] = max(targets.get(p, 0.0), en)
    con.close()

    tasks = sorted(targets.items(), key=lambda kv: -kv[1])
    workers = min(96, max(16, (os.cpu_count() or 32) // 2))
    print(f"[vfc] Caching {len(tasks)} heavy videos (ovo-bench + {sb_long} long streamingbench) with {workers} workers -> {CACHE_DIR}", flush=True)

    done = 0
    ok_cnt = 0
    cached_cnt = 0
    err_cnt = 0
    tot_frames = 0
    tot_bytes = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(extract_one, t) for t in tasks]
        for fut in as_completed(futs):
            key, nf, nb, dt, status = fut.result()
            done += 1
            if status == "ok":
                ok_cnt += 1
                tot_frames += nf
                tot_bytes += nb
            elif status == "cached":
                cached_cnt += 1
            else:
                err_cnt += 1
                print(f"  [warn] {key}: {status}", flush=True)
            if done % 100 == 0 or done == len(tasks):
                elapsed = time.perf_counter() - t_all
                print(
                    f"  [vfc] {done:4d}/{len(tasks)} | ok={ok_cnt} cached={cached_cnt} err={err_cnt} | "
                    f"frames={tot_frames:,} size={tot_bytes/1e9:.2f}GB | elapsed={elapsed:.1f}s",
                    flush=True,
                )

    print(f"[vfc DONE] {done} videos in {time.perf_counter()-t_all:.1f}s | {tot_bytes/1e9:.2f}GB | err={err_cnt}", flush=True)


if __name__ == "__main__":
    main()
