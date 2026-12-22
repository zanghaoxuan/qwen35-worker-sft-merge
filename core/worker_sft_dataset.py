"""High-throughput worker-sft.v1 Dataset & strict per-step bench-balanced packing for Qwen3.5 Fast-SFT.

Supports all 3 worker-sft.v1 media modes seamlessly in a single unified loader:
1. `media.type == "video"`: single-threaded PyAV (AV_THREADS=1) with `start_s` keyframe seek,
   1 fps sampling, tail-preserving `max_frames` (last 32s dense + earlier uniform), 448px 32-grid resize.
2. `media.type == "frames"`: zero-copy `os.pread` on `ovwds` tar byte slices (with per-PID LRU fd cache)
   and direct JPEG files, tail-preserving `max_frames`, 1-frame -> 2-frame temporal_patch_size=2 guard, 448px resize.
3. `media is None`: pure text instruction-following (zero vision tensors; exact 3D position_ids).

Message serialization (pure visual reasoning, zero proactive-trigger boilerplate):
- Auto-prepends `<video>\\n` if multimodal and missing on first user message (guards omnimmi qa-four-tasks-v1).
- Standard alternating multi-turn dialogues keep native Qwen3.5 turns (only final assistant supervised).
- Consecutive assistant history (multi-step records) is folded cleanly into a neutral `Previously answered:`
  block on the preceding user turn so Qwen3.5 always receives strictly alternating user/assistant turns.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import io
from itertools import groupby
import json
import math
import os
from pathlib import Path
import random
import re
import sqlite3
import struct
from typing import Any

import av
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from fast_dataset import _equalize_pack_count, _pack_rank_samples

OVWDS_RE = re.compile(r'^ovwds:\["([^"]+)",\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]$')
VFC_MAGIC = b"VFC1"
DEFAULT_VFC_DIR = Path(os.environ.get("WORKER_VIDEO_FRAME_CACHE", "/all-flash/tmp/video-1fps-448-cache"))
DEFAULT_EXTRA_VFC_DIRS = os.environ.get("WORKER_EXTRA_VFC_DIRS", "/all-flash/tmp/video-v2-cache")


def _resolve_vfc_dirs() -> list[Path]:
    dirs: list[Path] = []
    raw_spec = ":".join(
        s for s in (
            os.environ.get("WORKER_VIDEO_FRAME_CACHE", str(DEFAULT_VFC_DIR)),
            os.environ.get("WORKER_EXTRA_VFC_DIRS", DEFAULT_EXTRA_VFC_DIRS),
        ) if s
    )
    seen: set[str] = set()
    for part in raw_spec.split(":"):
        p_str = part.strip()
        if not p_str or p_str in seen:
            continue
        seen.add(p_str)
        p = Path(p_str)
        if p.is_dir():
            dirs.append(p)
    return dirs


def select_uniform_indices(n: int, max_frames: int) -> list[int]:
    """Select <= max_frames uniformly spaced indices across [0..n-1] (matches Video-MME-v2 offline sampling)."""
    if n <= max_frames:
        return list(range(n))
    if max_frames <= 1:
        return [n - 1]
    seen: set[int] = set()
    out: list[int] = []
    for i in range(max_frames):
        idx = int(round(i * (n - 1) / (max_frames - 1)))
        if idx not in seen:
            seen.add(idx)
            out.append(idx)
    return out


def _try_decode_vfc_cache(
    path: str,
    *,
    start_s: float | None,
    end_s: float | None,
    max_frames: int,
    image_size: int,
    fd_cache: _LRUFdCache,
    vfc_dir: Path | list[Path] | None,
    hdr_cache: dict[str, dict[str, Any]],
    uniform: bool = False,
) -> tuple[list[np.ndarray], list[float]] | None:
    """Fast O(1) read from pre-extracted 448px `.vfc` cache (~25-35ms vs 20,000ms raw 1080p decode)."""
    vfc_path: str | None = None
    if path.endswith(".vfc"):
        if os.path.exists(path):
            vfc_path = path
        else:
            return None
    else:
        if vfc_dir is None:
            return None
        vfc_dirs = [vfc_dir] if isinstance(vfc_dir, Path) else list(vfc_dir)
        if not vfc_dirs:
            return None
        key = hashlib.sha256(path.encode("utf-8")).hexdigest()[:16]
        for d in vfc_dirs:
            cand = str(d / f"{key}.vfc")
            if cand in hdr_cache or os.path.exists(cand):
                vfc_path = cand
                break
        if vfc_path is None:
            return None

    hdr = hdr_cache.get(vfc_path)
    if hdr is None:
        try:
            prefix = fd_cache.pread(vfc_path, 0, 8)
            if len(prefix) < 8 or prefix[:4] != VFC_MAGIC:
                return None
            hlen = struct.unpack("<I", prefix[4:8])[0]
            hdr = json.loads(fd_cache.pread(vfc_path, 8, hlen))
            if len(hdr_cache) > 4096:
                hdr_cache.clear()
            hdr_cache[vfc_path] = hdr
        except Exception:
            return None

    entries = hdr.get("frames") or []
    if not entries:
        return None
    t_start = max(0.0, float(start_s)) if start_s is not None else 0.0
    t_end = float(end_s) if end_s is not None else None
    # Verify cache covers requested end_s (within 2s slack); direct .vfc paths always trust stored frames
    if not path.endswith(".vfc") and t_end is not None and hdr.get("max_end", 0.0) > 0 and t_end > float(hdr["max_end"]) + 2.0:
        return None

    sel = [e for e in entries if e[0] >= t_start - 0.5 and (t_end is None or e[0] <= t_end + 0.5)]
    if not sel and path.endswith(".vfc"):
        sel = entries
    if not sel:
        return None
    if uniform or hdr.get("sampling") == "uniform":
        keep = select_uniform_indices(len(sel), max_frames)
    else:
        keep = select_tail_preserving_indices(len(sel), max_frames)
    chosen = [sel[i] for i in keep]

    cw, ch = canvas_size(int(hdr["w"]), int(hdr["h"]), image_size)
    need_resize = (cw != int(hdr["w"]) or ch != int(hdr["h"]))
    frames_out: list[np.ndarray] = []
    times_out: list[float] = []
    for ts, off, sz in chosen:
        raw = fd_cache.pread(vfc_path, int(off), int(sz))
        with Image.open(io.BytesIO(raw)) as im:
            rgb = im.convert("RGB")
            if need_resize:
                rgb = rgb.resize((cw, ch), Image.Resampling.BICUBIC)
            frames_out.append(np.asarray(rgb))
        times_out.append(max(0.0, float(ts) - t_start))

    if len(frames_out) == 1:
        frames_out = [frames_out[0], frames_out[0]]
        times_out = [times_out[0], times_out[0] + 0.5]
    return frames_out, times_out


def canvas_size(width: int, height: int, limit: int = 448) -> tuple[int, int]:
    """Scale (w, h) so max(w, h) <= limit, rounded to Qwen3.5's 32-pixel spatial merge grid."""
    scale = min(1.0, float(limit) / max(1, max(width, height))) if limit else 1.0
    cw = max(32, int(round(width * scale / 32.0)) * 32)
    ch = max(32, int(round(height * scale / 32.0)) * 32)
    return cw, ch


def select_tail_preserving_indices(n: int, max_frames: int, tail_dense: int = 32) -> list[int]:
    """Select <= max_frames indices from [0..n-1], prioritizing the final `tail_dense` frames & always keeping n-1."""
    if n <= max_frames:
        return list(range(n))
    tail_k = min(tail_dense, max_frames // 2)
    head_k = max_frames - tail_k
    tail_start = n - tail_k
    if head_k <= 0:
        return list(range(tail_start, n))
    if head_k == 1:
        head_idxs = [0]
    else:
        head_idxs = [int(round(i * (tail_start - 1) / (head_k - 1))) for i in range(head_k)]
    # Deduplicate while preserving order
    seen = set()
    out = []
    for idx in head_idxs + list(range(tail_start, n)):
        if idx not in seen:
            seen.add(idx)
            out.append(idx)
    return out


def compute_video_position_ids(batch: dict[str, torch.Tensor], merge_size: int) -> torch.Tensor:
    """Compute exact Qwen3.5 3D M-RoPE position_ids [3, 1, L] for 1 video sample (mirrors native_video.py)."""
    if "video_grid_thw" not in batch:
        L = int(batch["input_ids"].shape[1])
        return torch.arange(L, dtype=torch.long).view(1, 1, L).expand(3, 1, L).contiguous()

    (temporal, height, width), = batch["video_grid_thw"].tolist()
    height, width = height // merge_size, width // merge_size
    cells = height * width
    spatial = torch.stack((
        torch.zeros(cells, dtype=torch.long),
        torch.arange(height, dtype=torch.long).repeat_interleave(width),
        torch.arange(width, dtype=torch.long).repeat(height),
    ))
    parts, offset, patches = [], 0, 0
    for kind, run in groupby(batch["mm_token_type_ids"][0].tolist()):
        length = sum(1 for _ in run)
        if kind == 0:
            parts.append(torch.arange(offset, offset + length, dtype=torch.long).expand(3, -1))
            offset += length
        else:
            if kind != 2 or length != cells:
                raise RuntimeError(f"Unexpected video placeholder run: kind={kind} len={length} cells={cells}")
            parts.append(spatial + offset)
            offset += max(height, width)
            patches += 1
    if patches != temporal:
        raise RuntimeError(f"Video timestamps ({patches}) and temporal grid ({temporal}) disagree")
    return torch.cat(parts, dim=1).unsqueeze(1)


class _LRUFdCache:
    """Process-local LRU cache of read-only file descriptors for blazing-fast os.pread on ovwds tars."""

    def __init__(self, max_open: int = 128):
        self.max_open = max_open
        self._fds: OrderedDict[str, int] = OrderedDict()
        self._pid = os.getpid()

    def _reset_if_forked(self) -> None:
        pid = os.getpid()
        if pid != self._pid:
            # Never close inherited fds prematurely; just drop dict and reopen cleanly in child
            self._fds.clear()
            self._pid = pid

    def pread(self, path: str, offset: int, size: int) -> bytes:
        self._reset_if_forked()
        fd = self._fds.get(path)
        if fd is None:
            fd = os.open(path, os.O_RDONLY)
            self._fds[path] = fd
            while len(self._fds) > self.max_open:
                _, old_fd = self._fds.popitem(last=False)
                try:
                    os.close(old_fd)
                except OSError:
                    pass
        else:
            self._fds.move_to_end(path)
        return os.pread(fd, size, offset)

    def close_all(self) -> None:
        for fd in self._fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()


def _decode_video_clip(
    path: str,
    *,
    start_s: float | None,
    end_s: float | None,
    fps: float,
    max_frames: int,
    image_size: int,
    uniform: bool = False,
) -> tuple[list[np.ndarray], list[float]]:
    """Decode video segment [start_s, end_s] at `fps` using single-threaded PyAV with safe keyframe seek."""
    t_start = max(0.0, float(start_s)) if start_s is not None else 0.0
    t_end = float(end_s) if end_s is not None else None
    step_s = 1.0 / max(0.1, float(fps or 1.0))

    # For very long durations, pre-compute sparse target timestamps so we skip decoding unused seconds
    def _decode_pass(do_seek: bool, skip_mode: str | None = None) -> tuple[list[np.ndarray], list[float]]:
        frames_out: list[np.ndarray] = []
        times_out: list[float] = []
        target_wh: tuple[int, int] | None = None

        with av.open(path, metadata_errors="surrogateescape") as container:
            vstreams = container.streams.video
            if not vstreams:
                raise RuntimeError(f"No video stream in {path}")
            stream = vstreams[0]
            if not stream.codec_context.is_open:
                stream.codec_context.thread_count = 1
                if skip_mode:
                    try:
                        stream.codec_context.skip_frame = skip_mode
                    except Exception:
                        pass
            tb = float(stream.time_base) if stream.time_base else 1e-3
            origin = float(stream.start_time or 0) * tb
            avg_fps = float(stream.average_rate) if stream.average_rate else 25.0

            # Estimate clip duration to avoid decoding >max_frames when clip is long
            dur_s = None
            if t_end is not None:
                dur_s = max(0.1, t_end - t_start)
            elif stream.duration is not None and stream.time_base:
                dur_s = max(0.1, float(stream.duration) * tb - t_start)
            elif container.duration is not None:
                dur_s = max(0.1, float(container.duration) / 1e6 - t_start)

            # Auto-upgrade heavy 4K/60fps/long clips to keyframe-only scan (~30x faster: 3s vs 100s!)
            if skip_mode is None and dur_s is not None:
                w = int(stream.width or 640)
                h = int(stream.height or 360)
                est_mpx = (w * h / 1e6) * dur_s * min(120.0, max(1.0, avg_fps))
                if est_mpx > 1200.0 and dur_s >= 8.0:
                    try:
                        stream.codec_context.skip_frame = "NONKEY"
                        skip_mode = "NONKEY"
                    except Exception:
                        pass

            # Build target sample timestamps (tail-preserving if > max_frames!)
            if dur_s is not None and dur_s > 0:
                n_dense = max(1, int(math.floor(dur_s / step_s)) + 1)
                dense_ts = [t_start + i * step_s for i in range(n_dense)]
                if t_end is not None and (not dense_ts or t_end - dense_ts[-1] > 0.25):
                    dense_ts.append(t_end)
                keep_idxs = (
                    select_uniform_indices(len(dense_ts), max_frames)
                    if uniform
                    else select_tail_preserving_indices(len(dense_ts), max_frames)
                )
                target_ts = [dense_ts[i] for i in keep_idxs]
            else:
                target_ts = None

            if do_seek and t_start > 2.0:
                try:
                    seek_pts = int((origin + max(0.0, t_start - 1.5)) / tb)
                    container.seek(seek_pts, stream=stream, backward=True, any_frame=False)
                except Exception:
                    pass

            next_idx = 0
            next_t = target_ts[0] if target_ts is not None else t_start
            last_frame_img: Image.Image | None = None
            last_frame_t: float = t_start
            frame_counter = 0

            for frame in container.decode(stream):
                if frame.pts is not None:
                    ft = float(frame.pts) * tb - origin
                else:
                    ft = frame_counter / max(1.0, avg_fps)
                frame_counter += 1

                if ft < t_start - 0.05:
                    continue
                if t_end is not None and ft > t_end + 0.25:
                    break

                last_frame_t = ft
                if skip_mode == "NONKEY":
                    # Keep every keyframe in-window (usually 1 every 1-3s); tail-preserving downsample below
                    im = frame.to_image().convert("RGB")
                    if target_wh is None:
                        target_wh = canvas_size(*im.size, image_size)
                    frames_out.append(np.asarray(im.resize(target_wh, Image.Resampling.BICUBIC)))
                    times_out.append(max(0.0, ft - t_start))
                elif target_ts is not None:
                    if ft + 0.04 >= next_t:
                        im = frame.to_image().convert("RGB")
                        if target_wh is None:
                            target_wh = canvas_size(*im.size, image_size)
                        arr = np.asarray(im.resize(target_wh, Image.Resampling.BICUBIC))
                        frames_out.append(arr)
                        times_out.append(max(0.0, ft - t_start))
                        next_idx += 1
                        while next_idx < len(target_ts) and ft >= target_ts[next_idx] - 0.04:
                            next_idx += 1
                        if next_idx >= len(target_ts):
                            break
                        next_t = target_ts[next_idx]
                    else:
                        last_frame_img = None  # keep lean
                else:
                    if ft + 0.04 >= next_t:
                        im = frame.to_image().convert("RGB")
                        if target_wh is None:
                            target_wh = canvas_size(*im.size, image_size)
                        arr = np.asarray(im.resize(target_wh, Image.Resampling.BICUBIC))
                        frames_out.append(arr)
                        times_out.append(max(0.0, ft - t_start))
                        next_t = ft + step_s
                        if len(frames_out) >= max_frames * 2:
                            break
                    elif not frames_out:
                        last_frame_img = frame.to_image().convert("RGB")

            if not frames_out and last_frame_img is not None:
                target_wh = canvas_size(*last_frame_img.size, image_size)
                frames_out.append(np.asarray(last_frame_img.resize(target_wh, Image.Resampling.BICUBIC)))
                times_out.append(max(0.0, last_frame_t - t_start))

        return frames_out, times_out

    frames_out, times_out = _decode_pass(do_seek=True, skip_mode=None)
    if len(frames_out) < 2:
        # Retry with NONREF (keeps all I/P frames) in case sparse keyframes missed a short clip
        f2, t2 = _decode_pass(do_seek=True, skip_mode="NONREF")
        if len(f2) > len(frames_out):
            frames_out, times_out = f2, t2
    if not frames_out and t_start > 2.0:
        frames_out, times_out = _decode_pass(do_seek=False, skip_mode="NONKEY")
    if not frames_out:
        frames_out, times_out = _decode_pass(do_seek=False, skip_mode="DEFAULT")
    if not frames_out:
        raise RuntimeError(f"Decoded 0 frames from {path} [{t_start}, {t_end}]")

    if len(frames_out) > max_frames:
        keep = (
            select_uniform_indices(len(frames_out), max_frames)
            if uniform
            else select_tail_preserving_indices(len(frames_out), max_frames)
        )
        frames_out = [frames_out[i] for i in keep]
        times_out = [times_out[i] for i in keep]

    # Qwen3.5 temporal_patch_size == 2 requires at least 2 frames
    if len(frames_out) == 1:
        frames_out = [frames_out[0], frames_out[0]]
        times_out = [times_out[0], times_out[0] + 0.5]
    return frames_out, times_out


def _decode_frames_list(
    frames_spec: list[dict[str, Any]],
    *,
    max_frames: int,
    image_size: int,
    fd_cache: _LRUFdCache,
) -> tuple[list[np.ndarray], list[float]]:
    """Decode `media.type == 'frames'` (JPEG path or ovwds tar byte slice) with tail-preserving cap."""
    keep = select_tail_preserving_indices(len(frames_spec), max_frames)
    chosen = [frames_spec[i] for i in keep]

    t0 = float(chosen[0]["t"])
    frames_out: list[np.ndarray] = []
    times_out: list[float] = []
    target_wh: tuple[int, int] | None = None

    for fr in chosen:
        if "ref" in fr:
            m = OVWDS_RE.match(fr["ref"])
            if not m:
                raise RuntimeError(f"Malformed ovwds ref: {fr['ref']!r}")
            raw = fd_cache.pread(m.group(1), int(m.group(2)), int(m.group(3)))
        else:
            raw = Path(fr["path"]).read_bytes()
        with Image.open(io.BytesIO(raw)) as im:
            rgb = im.convert("RGB")
            if target_wh is None:
                target_wh = canvas_size(*rgb.size, image_size)
            frames_out.append(np.asarray(rgb.resize(target_wh, Image.Resampling.BICUBIC)))
        times_out.append(max(0.0, float(fr["t"]) - t0))

    if len(frames_out) == 1:
        frames_out = [frames_out[0], frames_out[0]]
        times_out = [times_out[0], times_out[0] + 0.5]
    return frames_out, times_out


def normalize_reasoning_messages(
    raw_messages: list[dict[str, Any]],
    *,
    is_multimodal: bool,
    max_folded_history: int = 8,
) -> tuple[list[dict[str, Any]], str]:
    """Normalize worker-sft.v1 messages into strict alternating Qwen3.5 chat turns + target assistant text.

    - Pure visual reasoning framing: zero streaming/proactive trigger boilerplate.
    - Auto-prepends `<video>\\n` on first user message when `is_multimodal` is True.
    - Consecutive non-supervised `assistant` messages (multi-step records) are folded into a clean
      neutral `Previously answered:` block on the preceding user turn so the template strictly alternates.
    """
    if not raw_messages or raw_messages[-1].get("role") != "assistant":
        raise ValueError("Final message must be assistant")

    target_text = str(raw_messages[-1]["content"]).strip()
    if not target_text:
        raise ValueError("Empty target assistant text")

    prefix = raw_messages[:-1]
    def _append_user(msg_text: str) -> None:
        if normalized and normalized[-1]["role"] == "user":
            normalized[-1]["content"] = normalized[-1]["content"] + "\n" + msg_text
        else:
            normalized.append({"role": "user", "content": msg_text})

    # Walk prefix, folding runs of consecutive assistant messages when no user follows before target
    normalized: list[dict[str, Any]] = []
    i = 0
    while i < len(prefix):
        m = prefix[i]
        role = m["role"]
        content = str(m["content"]).strip()
        if role == "system":
            normalized.append({"role": "system", "content": content})
            i += 1
        elif role == "user":
            # Look ahead: are there consecutive assistant turns right after this user turn that are NOT
            # followed by another user turn (or multiple assistants in a row)?
            j = i + 1
            asst_run = []
            while j < len(prefix) and prefix[j]["role"] == "assistant":
                asst_run.append(str(prefix[j]["content"]).strip())
                j += 1

            has_following_user = (j < len(prefix) and prefix[j]["role"] == "user")
            if len(asst_run) == 1 and has_following_user:
                # Standard clean alternating multi-turn: user -> assistant -> next user
                _append_user(content)
                normalized.append({"role": "assistant", "content": asst_run[0]})
            elif len(asst_run) >= 1:
                # Multi-step consecutive assistant history: fold cleanly into neutral background on user turn
                kept = asst_run[-max_folded_history:]
                hist_lines = "\n".join(f"- {a}" for a in kept if a)
                if hist_lines:
                    content = f"{content}\n\nPreviously answered:\n{hist_lines}"
                _append_user(content)
            else:
                # Merge consecutive user turns cleanly if any exist
                _append_user(content)
            i = j
        else:
            # Orphan assistant turn (should not happen) -> attach to previous user if possible
            if normalized and normalized[-1]["role"] == "user":
                normalized[-1]["content"] += f"\n\nPreviously answered:\n- {content}"
            i += 1

    # Ensure we end with a user turn right before the supervised assistant reply
    if not normalized or normalized[-1]["role"] != "user":
        raise ValueError(f"Normalized prefix does not end with user turn: {[m['role'] for m in normalized]}")

    # Build Qwen3.5 structured content list on first user turn if multimodal
    qwen_msgs: list[dict[str, Any]] = []
    video_inserted = False
    for m in normalized:
        role = m["role"]
        txt = m["content"]
        if role == "user" and is_multimodal and not video_inserted:
            txt_clean = txt.removeprefix("<video>\n").removeprefix("<video>").lstrip("\n")
            qwen_msgs.append({
                "role": "user",
                "content": [{"type": "video"}, {"type": "text", "text": txt_clean}],
            })
            video_inserted = True
        else:
            txt_clean = txt.replace("<video>\n", "").replace("<video>", "")
            qwen_msgs.append({"role": role, "content": txt_clean})

    return qwen_msgs, target_text


class WorkerSFTV1Dataset(Dataset):
    """Map-style dataset reading directly from `worker-mix-20261216-v1/mix_index.sqlite`."""

    has_timing = False

    def __init__(
        self,
        index_dir: Path,
        processor: Any,
        *,
        table: str = "samples",
        max_frames: int = 64,
        image_size: int = 448,
        max_seq_length: int = 16384,
    ):
        self.index_dir = Path(index_dir)
        self.db_path = self.index_dir / "mix_index.sqlite"
        self.proc = processor
        self.max_frames = max_frames
        self.image_size = image_size
        self.max_seq_length = max_seq_length
        self.merge_size = int(getattr(processor.video_processor, "merge_size", 2))

        con = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        self.rows: list[tuple[str, str, str, str, int, int, int]] = list(
            con.execute(
                f"SELECT benchmark, task, sample_id, file, offset, size, est_tokens FROM {table} ORDER BY idx"
            )
        )
        con.close()

        self._fd_cache = _LRUFdCache(max_open=128)
        self._vfc_dirs = _resolve_vfc_dirs()
        self._vfc_dir = self._vfc_dirs[0] if self._vfc_dirs else None
        self._vfc_hdr_cache: dict[str, dict[str, Any]] = {}
        self._offline_uniform = os.environ.get("WORKER_OFFLINE_UNIFORM", "0") == "1"

    def __len__(self) -> int:
        return len(self.rows)

    def estimated_lengths(self) -> list[int]:
        return [r[6] for r in self.rows]

    def _read_row_json(self, idx: int) -> dict[str, Any]:
        _, _, _, fpath, offset, size, _ = self.rows[idx]
        raw = self._fd_cache.pread(fpath, offset, size)
        return json.loads(raw)

    def _encode_one(self, row: dict[str, Any], frame_cap: int) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        media = row.get("media")
        is_mm = media is not None
        qwen_msgs, target_text = normalize_reasoning_messages(row["messages"], is_multimodal=is_mm)

        prompt = self.proc.apply_chat_template(
            qwen_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        full = self.proc.apply_chat_template(
            qwen_msgs + [{"role": "assistant", "content": target_text}],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        if not full.startswith(prompt):
            raise RuntimeError(f"Chat template prefix mismatch on {row['id']}")
        tail_str = full[len(prompt):]
        tail_ids = self.proc.tokenizer.encode(tail_str, add_special_tokens=False)
        if not tail_ids:
            raise RuntimeError(f"Empty supervised tail on {row['id']}")
        tail_t = torch.tensor([tail_ids], dtype=torch.long)

        if is_mm:
            mtype = media["type"]
            if mtype == "video":
                use_uniform = (
                    media.get("sampling") == "uniform"
                    or (self._offline_uniform and row.get("decision_time_s") is None)
                )
                cached = _try_decode_vfc_cache(
                    media["path"],
                    start_s=media.get("start_s"),
                    end_s=media.get("end_s"),
                    max_frames=frame_cap,
                    image_size=self.image_size,
                    fd_cache=self._fd_cache,
                    vfc_dir=self._vfc_dirs,
                    hdr_cache=self._vfc_hdr_cache,
                    uniform=use_uniform,
                )
                if cached is not None:
                    frames, times = cached
                else:
                    frames, times = _decode_video_clip(
                        media["path"],
                        start_s=media.get("start_s"),
                        end_s=media.get("end_s"),
                        fps=float(media.get("fps") or 1.0),
                        max_frames=frame_cap,
                        image_size=self.image_size,
                        uniform=use_uniform,
                    )
            elif mtype == "frames":
                frames, times = _decode_frames_list(
                    media["frames"],
                    max_frames=frame_cap,
                    image_size=self.image_size,
                    fd_cache=self._fd_cache,
                )
            else:
                raise ValueError(f"Unsupported media.type={mtype!r}")

            stamps = [int(round(t * 1000.0)) for t in times]
            # Guarantee strictly non-decreasing integer timestamps
            for i in range(1, len(stamps)):
                if stamps[i] < stamps[i - 1]:
                    stamps[i] = stamps[i - 1]
            video_np = np.stack(frames, axis=0)
            vmeta = {
                "fps": 1000.0,
                "frames_indices": stamps,
                "total_num_frames": max(stamps[-1] + 1, len(stamps) + 1),
            }
            batch = self.proc(
                text=[prompt],
                videos=[video_np],
                video_metadata=[vmeta],
                do_resize=False,
                do_sample_frames=False,
                return_tensors="pt",
            )
            n_frames_used = len(frames)
        else:
            enc = self.proc.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
            batch = {
                "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
                "mm_token_type_ids": torch.zeros_like(enc["input_ids"]),
            }
            n_frames_used = 0

        ids = batch["input_ids"]
        batch["input_ids"] = torch.cat([ids, tail_t], dim=1)
        for name, fill in (("attention_mask", 1), ("mm_token_type_ids", 0)):
            if name in batch:
                batch[name] = torch.cat([batch[name], torch.full_like(tail_t, fill)], dim=1)
        batch["labels"] = torch.cat([torch.full_like(ids, -100), tail_t], dim=1)
        batch["position_ids"] = compute_video_position_ids(batch, self.merge_size)

        audit = {
            "dataset": row["benchmark"],
            "task": row["task"],
            "trace_id": row["id"],
            "n_frames": n_frames_used,
            "supervised_tokens": int(tail_t.shape[1]),
            "total_tokens": int(batch["input_ids"].shape[1]),
        }
        return dict(batch), audit

    def __getitem__(self, idx: int) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        row = self._read_row_json(idx)
        batch, audit = self._encode_one(row, self.max_frames)
        # If sequence slightly exceeds max_seq_length on an unusually verbose sample, retry once with 32 frames
        if int(batch["input_ids"].shape[1]) > self.max_seq_length and row.get("media") is not None:
            batch, audit = self._encode_one(row, min(32, self.max_frames))
        if int(batch["input_ids"].shape[1]) > self.max_seq_length:
            # Truncate only non-vision tail text if pure-text exceeds max_seq_length
            if row.get("media") is None:
                L = self.max_seq_length
                batch["input_ids"] = batch["input_ids"][:, -L:]
                batch["attention_mask"] = batch["attention_mask"][:, -L:]
                batch["mm_token_type_ids"] = batch["mm_token_type_ids"][:, -L:]
                batch["labels"] = batch["labels"][:, -L:]
                batch["position_ids"] = compute_video_position_ids(batch, self.merge_size)
                audit["total_tokens"] = L
                audit["supervised_tokens"] = int((batch["labels"][0, 1:] != -100).sum().item())
            else:
                raise ValueError(
                    f"Sample {row['id']} exceeds max_seq_length={self.max_seq_length} even at 32 frames "
                    f"(len={batch['input_ids'].shape[1]})"
                )
        return batch, audit


def build_fixed_step_micro_plan(
    step_lists: list[list[int]],
    lengths: list[int],
    *,
    epoch: int,
    seed: int,
    world_size: int,
    rank: int,
    global_batch: int,
    pack_max_tokens: int = 16384,
    max_samples_per_pack: int = 16,
) -> list[tuple[int, int, int, list[int]]]:
    """Pack pre-defined exact per-step sample lists across ranks with LPT length balance.

    Guarantees:
    - Every global step `s` preserves the EXACT bench-balanced 64-sample composition from `plans.json`
      (e.g., 12 benches x 5 + 4 text = 64 for joint_13bench; 3 benches x 20 + 4 text = 64 for E1..E4).
    - Within each step, samples are snake-assigned to GPUs by estimated token length and varlen-packed
      with strictly synchronized `K` micro-steps across all ranks.
    """
    if global_batch % world_size != 0:
        raise ValueError(f"global_batch={global_batch} must be divisible by world_size={world_size}")

    rng = random.Random(seed + 1000003 * epoch)
    steps_order = list(range(len(step_lists)))
    rng.shuffle(steps_order)

    my_micros: list[tuple[int, int, int, list[int]]] = []
    for step_in_epoch, orig_s in enumerate(steps_order):
        step_idxs = step_lists[orig_s]
        if len(step_idxs) != global_batch:
            raise ValueError(f"Step {orig_s} has {len(step_idxs)} samples != global_batch={global_batch}")

        step_sorted = sorted(step_idxs, key=lambda i: -lengths[i])
        rank_perm = list(range(world_size))
        rng.shuffle(rank_perm)

        rank_bins: list[list[tuple[int, int]]] = [[] for _ in range(world_size)]
        for pos, idx in enumerate(step_sorted):
            round_id, slot = divmod(pos, world_size)
            r = rank_perm[slot if (round_id % 2 == 0) else (world_size - 1 - slot)]
            rank_bins[r].append((idx, lengths[idx]))

        all_packs = [
            _pack_rank_samples(rank_bins[r], pack_max_tokens, max_samples_per_pack)
            for r in range(world_size)
        ]
        k = max(len(p) for p in all_packs)
        my_packs = _equalize_pack_count(all_packs[rank], k)
        assert len(my_packs) == k

        for m_idx, sample_idxs in enumerate(my_packs):
            my_micros.append((step_in_epoch, m_idx, k, sample_idxs))

    return my_micros
