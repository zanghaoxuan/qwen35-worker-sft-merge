#!/usr/bin/env python3
"""Qwen3.5 High-Throughput Multimodal Fast-SFT Engine (PyTorch FSDP2 + HSDP + Varlen Packing + Liger + FA2).

Drop-in high-speed replacement for SFT_pipeline's FSDP1 trainer on Qwen3.5-2B/4B/9B/27B Dense models:
- PyTorch FSDP2 (`fully_shard` + DTensor) with 2D HSDP DeviceMesh `(dp_replicate, dp_shard)`
  and explicit forward/backward prefetch (`set_modules_to_forward_prefetch` / `backward_prefetch`).
- Exact gradient-accumulation sync suppression (`set_requires_gradient_sync(is_last_micro)`).
- True Hybrid Multimodal Varlen Sequence Packing (FullAttn native FA2 varlen + GatedDeltaNet FLA
  `cu_seqlens` + `causal_conv1d` `seq_idx` + Vision varlen FA2 + per-sample M-RoPE).
- Liger-Kernel (`apply_liger_kernel_to_qwen3_5`: fused Triton RMSNorm, SwiGLU, Text & Vision RoPE).
- Fused `AdamW(fused=True)` + supervised-only LM head (`logits_to_keep`) + sample-level loss + label smoothing.
- Multi-worker async PyAV video decoding (`num_workers=4`, multi-thread PyAV, seek-accelerated Video-MME-v2)
  + length-balanced rank-synchronized packing plan (eliminates 60x straggler stalls).
- Mixed pure-text + video FSDP2 visual-unit sync guard (zero deadlock when `SFT_PURE_TEXT=1`).
- Resumable DCP checkpoints (`state-N/`) + verified full HuggingFace `checkpoint-full/` safetensors export.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import shutil
import socket
import sys
import time
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    apply_activation_checkpointing,
    checkpoint_wrapper,
)
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_optimizer_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from safetensors import safe_open
from transformers import (
    AutoProcessor,
    AutoTokenizer,
    GenerationConfig,
    Qwen3_5ForConditionalGeneration,
    set_seed,
)

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from fast_dataset import (
    build_epoch_micro_plan,
    estimate_dataset_lengths,
    make_packed_dataloader,
)
from qwen35_kernels import apply_qwen35_fast_kernels, pack_context


def _rank0(rank: int, msg: str) -> None:
    if rank == 0:
        print(msg, flush=True)


def _assistant_eos_id(tokenizer) -> int:
    for tok in ("<|im_end|>", tokenizer.eos_token):
        if tok:
            tid = tokenizer.convert_tokens_to_ids(tok)
            if isinstance(tid, int) and tid >= 0:
                return tid
    return int(tokenizer.eos_token_id)


def _compute_lr_multiplier(step: int, total_steps: int, scheduler: str, warmup_ratio: float) -> float:
    warmup_steps = int(round(total_steps * warmup_ratio))
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    if scheduler == "constant":
        return 1.0
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    if scheduler == "linear":
        return max(0.0, 1.0 - progress)
    if scheduler == "cosine":
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    raise ValueError(f"Unsupported lr_scheduler: {scheduler}")


def _set_step_lr(opt: torch.optim.Optimizer, initial_lrs: list[float], step: int, total_steps: int, scheduler: str, warmup_ratio: float) -> float:
    mult = _compute_lr_multiplier(step, total_steps, scheduler, warmup_ratio)
    for grp, base_lr in zip(opt.param_groups, initial_lrs):
        grp["lr"] = base_lr * mult
    return float(opt.param_groups[0]["lr"])


def _make_checkpoint_fn(offload_min_tokens: int | None):
    """Non-reentrant checkpoint function with optional CPU offload ONLY for ultra-long sequences."""
    def _ckpt_fn(module, *args, **kwargs):
        hidden = args[0] if args else kwargs.get("hidden_states")
        use_offload = (
            offload_min_tokens is not None
            and offload_min_tokens > 0
            and isinstance(hidden, torch.Tensor)
            and hidden.ndim >= 2
            and hidden.shape[-2] >= offload_min_tokens
        )
        ctx = torch.autograd.graph.save_on_cpu(pin_memory=False) if use_offload else nullcontext()
        with ctx:
            return checkpoint(module, *args, use_reentrant=False, **kwargs)

    return _ckpt_fn


def _attach_visual_memory_and_sync_guard(
    model: Qwen3_5ForConditionalGeneration,
    device: torch.device,
    compute_dtype: torch.dtype,
    *,
    train_vision: bool,
    pure_text_sync: bool,
    max_vision_patches_per_chunk: int = 16384,
) -> None:
    """Wrap model.model.forward to:
    1. Run frozen vision under torch.no_grad() and chunk giant multi-video patch batches so
       packed long-video microsteps never spike HBM or thrash the CUDA allocator.
    2. Keep FSDP2-sharded `model.visual` deadlock-free when ranks mix video and pure-text packs.
    """
    orig_model_forward = model.model.forward
    orig_get_video_features = model.model.get_video_features
    vcfg = model.config.vision_config
    vm = vcfg.spatial_merge_size
    vdim = vcfg.in_channels * vcfg.temporal_patch_size * (vcfg.patch_size ** 2)

    if not train_vision:
        def _chunked_frozen_get_video_features(pixel_values_videos, video_grid_thw=None, **kwargs):
            with torch.no_grad():
                if (
                    video_grid_thw is None
                    or pixel_values_videos.shape[0] <= max_vision_patches_per_chunk
                    or video_grid_thw.shape[0] <= 1
                ):
                    return orig_get_video_features(pixel_values_videos, video_grid_thw, **kwargs)
                # Chunk across individual videos/grids to cap Vision Encoder peak activation VRAM
                grid_list = video_grid_thw.tolist()
                patch_counts = [int(t * h * w) for t, h, w in grid_list]
                chunks = []
                cur_start_g = 0
                cur_patches = 0
                for gi, pc in enumerate(patch_counts):
                    if cur_patches > 0 and cur_patches + pc > max_vision_patches_per_chunk:
                        chunks.append((cur_start_g, gi))
                        cur_start_g = gi
                        cur_patches = 0
                    cur_patches += pc
                chunks.append((cur_start_g, len(patch_counts)))
                if len(chunks) == 1:
                    return orig_get_video_features(pixel_values_videos, video_grid_thw, **kwargs)
                all_pooler = []
                p_off = 0
                last_out = None
                for gs, ge in chunks:
                    n_p = sum(patch_counts[gs:ge])
                    sub_px = pixel_values_videos[p_off : p_off + n_p]
                    sub_grid = video_grid_thw[gs:ge]
                    p_off += n_p
                    out_c = orig_get_video_features(sub_px, sub_grid, **kwargs)
                    last_out = out_c
                    po = out_c.pooler_output
                    if isinstance(po, (tuple, list)):
                        all_pooler.extend(po)
                    else:
                        all_pooler.append(po)
                last_out.pooler_output = tuple(all_pooler)
                return last_out

        model.model.get_video_features = _chunked_frozen_get_video_features

    def _synced_model_forward(*args, **kwargs):
        pv = kwargs.get("pixel_values")
        pvv = kwargs.get("pixel_values_videos")
        dummy_term = None
        if pure_text_sync:
            has_vis = torch.tensor(int(pv is not None or pvv is not None), device=device, dtype=torch.int32)
            dist.all_reduce(has_vis, op=dist.ReduceOp.MAX)
            if has_vis.item() > 0 and pv is None and pvv is None:
                dummy_px = torch.zeros((vm * vm, vdim), device=device, dtype=compute_dtype)
                dummy_grid = torch.tensor([[1, vm, vm]], device=device, dtype=torch.long)
                ctx_ng = nullcontext() if train_vision else torch.no_grad()
                with ctx_ng:
                    vout = model.model.visual(dummy_px, grid_thw=dummy_grid, return_dict=True)
                dummy_term = vout.pooler_output.sum() * 0.0
        out = orig_model_forward(*args, **kwargs)
        if dummy_term is not None and dummy_term.requires_grad:
            out.last_hidden_state = out.last_hidden_state + dummy_term.to(out.last_hidden_state.dtype)
        return out

    model.model.forward = _synced_model_forward


def setup_fsdp2_model(
    model: Qwen3_5ForConditionalGeneration,
    *,
    mesh,
    device: torch.device,
    train_vision: bool,
    activation_checkpointing: bool,
    offload_min_tokens: int | None,
    use_liger: bool,
    use_varlen_flash: bool,
    pure_text_sync: bool,
    lr: float,
    vision_lr: float | None,
    head_lr_scale: float = 1.0,
    weight_decay: float,
    precision: str,
) -> tuple[Qwen3_5ForConditionalGeneration, torch.optim.Optimizer, dict[str, Any]]:
    model.config.use_cache = False
    model.requires_grad_(True)
    model.model.visual.requires_grad_(train_vision)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # 1. Apply Qwen3.5 Hopper fast kernels (Liger RMSNorm/SwiGLU/RoPE + native varlen FA2 + GDN varlen)
    kernel_report = apply_qwen35_fast_kernels(
        model, use_liger=use_liger, use_varlen_flash=use_varlen_flash
    )

    # 2. Activation checkpointing BEFORE FSDP2 fully_shard (official TorchTitan order:
    #    CheckpointWrapper wraps each block so FSDP2 hooks unshard/reshard on BOTH fwd and bwd recompute,
    #    and get_model_state_dict cleanly strips _checkpoint_wrapped_module prefixes!)
    if activation_checkpointing:
        dec_cls = type(model.model.language_model.layers[0])
        dec_ckpt_fn = _make_checkpoint_fn(offload_min_tokens)
        apply_activation_checkpointing(
            model.model.language_model,
            checkpoint_wrapper_fn=lambda m: checkpoint_wrapper(m, checkpoint_fn=dec_ckpt_fn),
            check_fn=lambda m: isinstance(m, dec_cls),
        )
        if train_vision:
            vis_cls = type(model.model.visual.blocks[0])
            apply_activation_checkpointing(
                model.model.visual,
                checkpoint_wrapper_fn=lambda m: checkpoint_wrapper(m, checkpoint_impl=CheckpointImpl.NO_REENTRANT),
                check_fn=lambda m: isinstance(m, vis_cls),
            )

    # 3. FSDP2 sharding:
    #    - When train_vision=False, keep frozen visual (~0.45B = 0.9GB bf16) replicated on GPU via ignored_params!
    #      This eliminates FSDP2 vision AllGather overhead AND guarantees ZERO deadlock when ranks mix
    #      pure-text packs (0 visual calls) and chunked long-video packs (1..N visual calls).
    #    - When train_vision=True, shard vision blocks + visual with FSDP2 and keep sync guard active.
    compute_dtype = torch.bfloat16 if precision == "bf16" else torch.float32
    mp_policy = MixedPrecisionPolicy(param_dtype=compute_dtype, reduce_dtype=torch.float32)

    ignored_params: set[torch.nn.Parameter] = set()
    if train_vision:
        for vb in list(model.model.visual.blocks):
            fully_shard(vb, mesh=mesh, mp_policy=mp_policy, reshard_after_forward=True)
        fully_shard(model.model.visual, mesh=mesh, mp_policy=mp_policy, reshard_after_forward=True)
    else:
        model.model.visual.to(device=device)
        for p in model.model.visual.parameters():
            p.data = p.data.to(dtype=compute_dtype)
        ignored_params = set(model.model.visual.parameters())

    decoder_layers = list(model.model.language_model.layers)
    for dl in decoder_layers:
        fully_shard(dl, mesh=mesh, mp_policy=mp_policy, reshard_after_forward=True)

    # Root module (embed_tokens, norm, lm_head)
    fully_shard(
        model,
        mesh=mesh,
        mp_policy=mp_policy,
        reshard_after_forward=True,
        ignored_params=ignored_params or None,
    )

    # 4. Explicit FSDP2 forward & backward prefetch (depth=1 overlaps AllGather w/ compute while keeping HBM lean)
    for i, dl in enumerate(decoder_layers):
        if i + 1 < len(decoder_layers):
            dl.set_modules_to_forward_prefetch([decoder_layers[i + 1]])
        if i > 0:
            dl.set_modules_to_backward_prefetch([decoder_layers[i - 1]])

    _attach_visual_memory_and_sync_guard(
        model,
        device,
        compute_dtype,
        train_vision=train_vision,
        pure_text_sync=(pure_text_sync and train_vision),
    )

    # 5. Fused AdamW optimizer (optional separate head/embed lr group to prevent single-letter collapse)
    head_params, vis_params, lang_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if head_lr_scale != 1.0 and ("embed_tokens" in name or "lm_head" in name):
            head_params.append(p)
        elif vision_lr is not None and train_vision and "visual." in name:
            vis_params.append(p)
        else:
            lang_params.append(p)

    param_groups: list[dict[str, Any]] = []
    if lang_params:
        param_groups.append({"params": lang_params, "lr": lr})
    if head_params:
        param_groups.append({"params": head_params, "lr": lr * head_lr_scale})
    if vis_params:
        param_groups.append({"params": vis_params, "lr": vision_lr})

    # PyTorch 2.8 fused AdamW supports FSDP2 DTensors directly on CUDA
    try:
        opt = torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95), fused=True)
        opt_impl = "AdamW(fused=True)"
    except Exception:
        opt = torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95), foreach=True)
        opt_impl = "AdamW(foreach=True)"

    model.train()
    if not train_vision:
        model.model.visual.eval()

    info = {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "optimizer": opt_impl,
        "kernels": kernel_report,
    }
    return model, opt, info


def set_fsdp2_grad_sync(model: torch.nn.Module, enabled: bool) -> None:
    """Toggle FSDP2 gradient reduce-scatter/all-reduce across all FSDP2 submodules."""
    for mod in model.modules():
        if isinstance(mod, FSDPModule):
            mod.set_requires_gradient_sync(enabled)


def save_dcp_checkpoint(
    output_dir: Path,
    model: torch.nn.Module,
    opt: torch.optim.Optimizer,
    step: int,
    epoch: int,
    step_in_epoch: int,
    rank: int,
    cpu_group,
    previous: Path | None = None,
) -> Path:
    ckpt_dir = output_dir / f"state-{step}"
    tmp_dir = output_dir / f".state-{step}.tmp"
    if rank == 0:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier(group=cpu_group)
    torch.cuda.empty_cache()

    state = {
        "model": get_model_state_dict(model),
        "optimizer": get_optimizer_state_dict(model, opt),
    }
    dcp.save(state, checkpoint_id=str(tmp_dir), process_group=cpu_group)
    dist.barrier(group=cpu_group)

    if rank == 0:
        meta = {"step": step, "epoch": epoch, "step_in_epoch": step_in_epoch}
        (tmp_dir / "trainer_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if ckpt_dir.exists():
            shutil.rmtree(ckpt_dir)
        tmp_dir.rename(ckpt_dir)
        if previous is not None and previous.exists() and previous.resolve() != ckpt_dir.resolve():
            shutil.rmtree(previous, ignore_errors=True)
    dist.barrier(group=cpu_group)
    return ckpt_dir


def load_dcp_checkpoint(
    resume_dir: Path,
    model: torch.nn.Module,
    opt: torch.optim.Optimizer,
    cpu_group,
) -> tuple[int, int, int]:
    meta = json.loads((resume_dir / "trainer_meta.json").read_text(encoding="utf-8"))
    state = {
        "model": get_model_state_dict(model),
        "optimizer": get_optimizer_state_dict(model, opt),
    }
    dcp.load(state, checkpoint_id=str(resume_dir), process_group=cpu_group)
    set_model_state_dict(model, state["model"])
    set_optimizer_state_dict(model, opt, state["optimizer"])
    dist.barrier(group=cpu_group)
    return int(meta["step"]), int(meta["epoch"]), int(meta["step_in_epoch"])


def export_full_hf_checkpoint(
    model: Qwen3_5ForConditionalGeneration,
    proc,
    output_dir: Path,
    rank: int,
    subdir: str = "checkpoint-full",
) -> dict[str, Any]:
    """Gather sharded FSDP2 weights onto rank 0 CPU and export verified HF checkpoint."""
    opts = StateDictOptions(full_state_dict=True, cpu_offload=True)
    full_state = get_model_state_dict(model, options=opts)
    dist.barrier()

    info: dict[str, Any] = {}
    if rank == 0:
        # Save weights in BF16 (half the disk size & faster vLLM load, matches Qwen3.5 HF convention)
        bf16_state = {
            k: (v.to(torch.bfloat16) if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
            for k, v in full_state.items()
        }
        del full_state
        end_id = _assistant_eos_id(proc.tokenizer)
        existing_eos = model.generation_config.eos_token_id
        if isinstance(existing_eos, int):
            existing_eos = [existing_eos]
        eos_ids = list(dict.fromkeys([end_id, *(existing_eos or [])]))
        model.generation_config.eos_token_id = eos_ids

        tmp = output_dir / f".{subdir}.tmp"
        final = output_dir / subdir
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True, exist_ok=True)

        model.save_pretrained(tmp, state_dict=bf16_state, max_shard_size="4GB")
        proc.save_pretrained(tmp)

        # Readback verification (EOS + sample language & vision tensor integrity)
        saved_gen = GenerationConfig.from_pretrained(tmp, local_files_only=True)
        saved_tok = AutoTokenizer.from_pretrained(tmp, local_files_only=True)
        assert saved_gen.eos_token_id == eos_ids and _assistant_eos_id(saved_tok) == end_id, "EOS readback mismatch"
        index = json.loads((tmp / "model.safetensors.index.json").read_text())["weight_map"]
        checked_names = []
        for marker in ("language_model.", "visual."):
            cand = next((k for k in index if marker in k and bf16_state[k].ndim == 2), None)
            if cand is not None:
                with safe_open(tmp / index[cand], framework="pt", device="cpu") as f:
                    assert torch.equal(f.get_slice(cand)[:2], bf16_state[cand][:2]), f"Readback mismatch: {cand}"
                checked_names.append(cand)
        shards = sorted(set(index.values()))
        total_bytes = sum((tmp / n).stat().st_size for n in shards)
        for ch in tmp.iterdir():
            if ch.is_file():
                os.chmod(ch, 0o644)
        if final.exists():
            shutil.rmtree(final)
        tmp.rename(final)
        os.chmod(final, 0o755)
        info = {
            "path": str(final),
            "shards": len(shards),
            "bytes": total_bytes,
            "readback_tensors": checked_names,
            "eos_token_ids": eos_ids,
        }
    dist.barrier()
    return info


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Qwen3.5 Fast-SFT (FSDP2 + HSDP + Varlen Packing + Liger + FA2)")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--release", type=Path, default=None)
    p.add_argument("--worker-mix-index", type=Path, default=None, help="worker-sft.v1 SQLite mix index directory")
    p.add_argument("--worker-plan", type=str, default="joint_13bench", help="Plan name in plans.json")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, default=None)
    p.add_argument("--datasets", nargs="*", default=[])
    p.add_argument("--tasks", nargs="*", default=["video_understanding"])
    p.add_argument("--sampling", choices=("legacy", "benchmark"), default="benchmark")
    p.add_argument("--benchmark-frame-cap", type=int, default=None)
    p.add_argument("--max-seq-length", type=int, default=66000)
    p.add_argument("--max-frames", type=int, default=4)
    p.add_argument("--image-size", type=int, default=448)
    p.add_argument("--global-batch", type=int, default=64)
    p.add_argument("--pack-max-tokens", type=int, default=16384)
    p.add_argument("--max-samples-per-pack", type=int, default=16)
    p.add_argument("--length-jitter", type=float, default=0.15)
    p.add_argument("--steps", type=int, default=0, help="Optimizer steps (0 = derive from --epochs)")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--vision-lr", type=float, default=None)
    p.add_argument("--head-lr-scale", type=float, default=1.0, help="LR multiplier for embed_tokens/lm_head")
    p.add_argument("--train-vision", action="store_true")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--lr-scheduler", choices=("cosine", "linear", "constant"), default="cosine")
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--loss-average", choices=("sample", "token"), default="sample")
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    p.add_argument("--shard-size", type=int, default=8, help="HSDP intra-node shard group size")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--prefetch-factor", type=int, default=2)
    p.add_argument("--use-liger", type=int, default=1)
    p.add_argument("--use-varlen-flash", type=int, default=1)
    p.add_argument("--activation-checkpointing", type=int, default=1)
    p.add_argument("--offload-min-tokens", type=int, default=40960)
    p.add_argument("--pure-text-sync", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--export-steps", type=str, default="", help="Comma-separated intermediate steps to export HF checkpoints")
    p.add_argument("--keep-latest-checkpoint", type=int, default=1)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--skip-export", action="store_true", help="Skip final HF checkpoint-full export (for benchmarks)")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    t_wall_start = time.perf_counter()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    import torch.distributed.constants as dist_constants
    dist_constants.default_pg_nccl_timeout = timedelta(minutes=30)
    dist.init_process_group("nccl", timeout=timedelta(minutes=30), device_id=device)
    cpu_group = dist.new_group(backend="gloo", timeout=timedelta(minutes=30))
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))

    try:
        set_seed(args.seed)
        args.output.mkdir(parents=True, exist_ok=True)
        cache_dir = (args.work_dir or args.output) / "length-cache"

        # 1. Build 2D HSDP DeviceMesh (or 1D FSDP2 on single node)
        shard_size = min(args.shard_size, world_size)
        if world_size % shard_size != 0:
            raise ValueError(f"world_size={world_size} must be divisible by shard_size={shard_size}")
        replicate_size = world_size // shard_size
        if replicate_size > 1:
            mesh = init_device_mesh("cuda", (replicate_size, shard_size), mesh_dim_names=("dp_replicate", "dp_shard"))
            strategy_name = f"FSDP2-HSDP({replicate_size}x{shard_size})"
        else:
            mesh = init_device_mesh("cuda", (shard_size,), mesh_dim_names=("dp_shard",))
            strategy_name = f"FSDP2-FULL({shard_size})"

        _rank0(rank, f"[fast-sft] {strategy_name} world={world_size} host={socket.gethostname()} gpu={torch.cuda.get_device_name(local_rank)}")

        # 2. Open dataset (either worker-sft.v1 mix index OR legacy SFT_pipeline release)
        proc = AutoProcessor.from_pretrained(args.model, local_files_only=True)
        worker_step_lists: list[list[int]] | None = None
        if args.worker_mix_index is not None:
            from worker_sft_dataset import WorkerSFTV1Dataset, build_fixed_step_micro_plan

            plans_doc = json.loads((args.worker_mix_index / "plans.json").read_text(encoding="utf-8"))
            if args.worker_plan not in plans_doc["plans"]:
                raise ValueError(f"Unknown worker plan {args.worker_plan!r}; choices={list(plans_doc['plans'])}")
            worker_step_lists = plans_doc["plans"][args.worker_plan]["steps"]
            base_ds = WorkerSFTV1Dataset(
                args.worker_mix_index,
                proc,
                max_frames=args.max_frames,
                image_size=args.image_size,
                max_seq_length=args.max_seq_length,
            )
            n_samples = len(worker_step_lists) * args.global_batch
            steps_per_epoch = len(worker_step_lists)
            total_steps = args.steps if args.steps > 0 else max(1, int(round(steps_per_epoch * args.epochs)))
            t_est0 = time.perf_counter()
            lengths = base_ds.estimated_lengths()
            _rank0(
                rank,
                f"[fast-sft] WorkerSFTV1 plan={args.worker_plan} ({steps_per_epoch} steps/ep, {n_samples} samples/ep), "
                f"total_steps={total_steps}, max_frames={args.max_frames}, head_lr_scale={args.head_lr_scale}, "
                f"len_est={time.perf_counter()-t_est0:.2f}s",
            )
        else:
            from sft_pipeline.data_pool import TrainingRelease
            from sft_pipeline.training_data import InputConfig, training_dataset

            release = TrainingRelease.open(args.release)
            if rank == 0:
                release.validate()
            dist.barrier()

            cfg = InputConfig(
                model=args.model,
                datasets=tuple(args.datasets),
                tasks=tuple(args.tasks),
                max_seq_length=args.max_seq_length,
                max_frames=args.max_frames,
                image_size=args.image_size,
                sampling=args.sampling,
                benchmark_frame_cap=args.benchmark_frame_cap,
            )
            base_ds = training_dataset(release, cfg, recover_decode_errors=True)
            if getattr(base_ds, "has_timing", False):
                base_ds.prepare_processor(proc)
            n_samples = len(base_ds)
            steps_per_epoch = n_samples // args.global_batch
            total_steps = args.steps if args.steps > 0 else max(1, int(round(steps_per_epoch * args.epochs)))

            t_est0 = time.perf_counter()
            lengths = estimate_dataset_lengths(base_ds, cache_dir=cache_dir, rank=rank)
            dist.barrier()
            _rank0(
                rank,
                f"[fast-sft] Dataset={n_samples} samples, steps/epoch={steps_per_epoch}, total_steps={total_steps}, "
                f"global_batch={args.global_batch}, pack_max_tokens={args.pack_max_tokens}, len_est={time.perf_counter()-t_est0:.2f}s",
            )

        # 3. Load model (FP32 master weights sharded cleanly across FSDP2 mesh)
        t_m0 = time.perf_counter()
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            args.model,
            local_files_only=True,
            dtype=torch.float32,
            attn_implementation="sdpa",
        )
        model, opt, m_info = setup_fsdp2_model(
            model,
            mesh=mesh,
            device=device,
            train_vision=args.train_vision,
            activation_checkpointing=bool(args.activation_checkpointing),
            offload_min_tokens=args.offload_min_tokens if args.offload_min_tokens > 0 else None,
            use_liger=bool(args.use_liger),
            use_varlen_flash=bool(args.use_varlen_flash),
            pure_text_sync=bool(args.pure_text_sync),
            lr=args.lr,
            vision_lr=args.vision_lr,
            head_lr_scale=args.head_lr_scale,
            weight_decay=args.weight_decay,
            precision=args.precision,
        )
        initial_lrs = [g["lr"] for g in opt.param_groups]
        _rank0(
            rank,
            f"[fast-sft] Model ready in {time.perf_counter()-t_m0:.1f}s | "
            f"trainable={m_info['trainable_params']:,}/{m_info['total_params']:,} | "
            f"opt={m_info['optimizer']} | kernels={json.dumps(m_info['kernels'])}",
        )

        # Save run config
        if rank == 0:
            run_cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
            run_cfg.update(strategy=strategy_name, world_size=world_size, n_samples=n_samples, total_steps=total_steps, model_info=m_info)
            (args.output / "run_config.json").write_text(json.dumps(run_cfg, indent=2, ensure_ascii=False), encoding="utf-8")

        # Optional resume
        step = 0
        start_epoch = 0
        skip_steps_in_epoch = 0
        latest_ckpt: Path | None = None
        if args.resume is not None:
            step, start_epoch, skip_steps_in_epoch = load_dcp_checkpoint(args.resume, model, opt, cpu_group)
            latest_ckpt = args.resume
            _rank0(rank, f"[fast-sft] Resumed from {args.resume} at step={step} epoch={start_epoch} step_in_epoch={skip_steps_in_epoch}")

        history: list[dict[str, Any]] = []
        step_wall_times: list[float] = []
        audit_path = args.output / f"rank-{rank:03d}.jsonl"
        audit_mode = "a" if args.resume is not None and audit_path.exists() else "w"

        export_steps_set = {
            int(x.strip()) for x in (args.export_steps or "").split(",") if x.strip().isdigit()
        }
        epoch = start_epoch
        with audit_path.open(audit_mode, encoding="utf-8") as audit_f:
            while step < total_steps:
                if worker_step_lists is not None:
                    micro_plan = build_fixed_step_micro_plan(
                        worker_step_lists,
                        lengths,
                        epoch=epoch,
                        seed=args.seed,
                        world_size=world_size,
                        rank=rank,
                        global_batch=args.global_batch,
                        pack_max_tokens=args.pack_max_tokens,
                        max_samples_per_pack=args.max_samples_per_pack,
                    )
                else:
                    micro_plan = build_epoch_micro_plan(
                        lengths,
                        epoch=epoch,
                        seed=args.seed,
                        world_size=world_size,
                        rank=rank,
                        global_batch=args.global_batch,
                        pack_max_tokens=args.pack_max_tokens,
                        max_samples_per_pack=args.max_samples_per_pack,
                        length_jitter=args.length_jitter,
                    )
                if epoch == start_epoch and skip_steps_in_epoch > 0:
                    micro_plan = [m for m in micro_plan if m[0] >= skip_steps_in_epoch]

                if rank == 0:
                    avg_k = len(micro_plan) / max(1, steps_per_epoch - (skip_steps_in_epoch if epoch == start_epoch else 0))
                    _rank0(rank, f"[fast-sft] Epoch {epoch} plan: {len(micro_plan)} micro-packs/rank (avg {avg_k:.2f} packs/step)")

                loader = make_packed_dataloader(
                    base_ds,
                    micro_plan,
                    num_workers=args.num_workers,
                    prefetch_factor=args.prefetch_factor,
                )

                # Accumulators for current optimizer step
                step_t0 = time.perf_counter()
                data_wait_s = 0.0
                # [0]=weighted loss sum, [1]=denom weight (samples or tokens), [2]=true supervised tokens, [3]=total input tokens
                totals = torch.zeros(4, device=device, dtype=torch.float64)
                step_audits: list[dict[str, Any]] = []
                step_micros = 0
                prev_end = time.perf_counter()

                for micro in loader:
                    data_wait_s += time.perf_counter() - prev_end
                    step_micros += 1
                    is_last = bool(micro["is_last_micro"])
                    seq_lengths: list[int] = micro["seq_lengths"]
                    n_pack_samples: int = micro["num_samples"]
                    n_sup_toks: int = micro["supervised_tokens"]
                    n_in_toks: int = micro["total_tokens"]

                    # Move packed tensors asynchronously to GPU
                    model_inputs = {
                        k: v.to(device, non_blocking=True) for k, v in micro["model_inputs"].items()
                    }
                    sup_pos = micro["sup_positions"].to(device, non_blocking=True)
                    sup_tgt = micro["sup_targets"].to(device, non_blocking=True)
                    sup_sid = micro["sup_sample_ids"].to(device, non_blocking=True)

                    # FSDP2 zero-redundant-sync gradient accumulation!
                    set_fsdp2_grad_sync(model, is_last)

                    # Keep pack_context active across BOTH forward AND backward (required for activation checkpointing!)
                    with pack_context(seq_lengths, device):
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(args.precision == "bf16")):
                            out = model(**model_inputs, use_cache=False, logits_to_keep=sup_pos)
                        logits = out.logits.squeeze(0).float()

                        if args.loss_average == "sample":
                            tok_losses = F.cross_entropy(
                                logits, sup_tgt, reduction="none", label_smoothing=args.label_smoothing
                            )
                            counts = torch.bincount(sup_sid, minlength=n_pack_samples).to(tok_losses.dtype)
                            sums = torch.zeros(n_pack_samples, device=device, dtype=tok_losses.dtype)
                            sums.scatter_add_(0, sup_sid, tok_losses)
                            valid = counts > 0
                            sample_loss_sum = (sums[valid] / counts[valid]).sum()
                            # Exact gradient scaling: FSDP2 averages grads by world_size; divide by (global_batch / world_size)
                            # so global mean across all ranks == (1 / global_batch) * sum(sample_losses)!
                            per_rank_samples = float(args.global_batch // world_size)
                            scaled_loss = sample_loss_sum / per_rank_samples
                            totals[0] += sample_loss_sum.detach().double()
                            totals[1] += float(n_pack_samples)
                        else:
                            tok_loss_sum = F.cross_entropy(
                                logits, sup_tgt, reduction="sum", label_smoothing=args.label_smoothing
                            )
                            # Will normalize after all_reduce if token-averaged
                            scaled_loss = tok_loss_sum
                            totals[0] += tok_loss_sum.detach().double()
                            totals[1] += float(n_sup_toks)

                        totals[2] += float(n_sup_toks)
                        totals[3] += float(n_in_toks)
                        scaled_loss.backward()

                    for a in micro["audits"]:
                        step_audits.append(a)

                    if is_last:
                        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
                        if args.loss_average == "token":
                            # Rescale FSDP2-averaged gradients by (world_size / global_supervised_tokens)
                            tok_scale = float(world_size) / max(1.0, float(totals[1].item()))
                            for p in model.parameters():
                                if p.grad is not None:
                                    p.grad.mul_(tok_scale)

                        lr_now = _set_step_lr(opt, initial_lrs, step, total_steps, args.lr_scheduler, args.warmup_ratio)
                        trainable = [p for p in model.parameters() if p.requires_grad]
                        grad_norm_t = torch.nn.utils.clip_grad_norm_(
                            trainable, args.max_grad_norm if args.max_grad_norm > 0 else float("inf")
                        )
                        grad_norm = float(
                            grad_norm_t.full_tensor().item()
                            if hasattr(grad_norm_t, "full_tensor")
                            else grad_norm_t.item()
                        )
                        if not math.isfinite(grad_norm):
                            raise RuntimeError(f"Non-finite grad_norm={grad_norm} at step {step + 1}")

                        opt.step()
                        opt.zero_grad(set_to_none=True)
                        if torch.cuda.memory_reserved(device) > 68 * (1024 ** 3):
                            torch.cuda.empty_cache()

                        torch.cuda.synchronize()
                        step_dt = time.perf_counter() - step_t0
                        step += 1
                        if step > 1:
                            step_wall_times.append(step_dt)

                        total_in_tokens = int(totals[3].item())
                        metric = {
                            "step": step,
                            "loss": float(totals[0].item() / max(1.0, totals[1].item())),
                            "global_tokens": int(totals[2].item()),
                            "grad_norm": grad_norm,
                            "learning_rate": lr_now,
                            "input_tokens": total_in_tokens,
                            "micros": step_micros,
                            "step_s": round(step_dt, 3),
                            "data_wait_s": round(data_wait_s, 3),
                            "tok_s": round(total_in_tokens / max(1e-6, step_dt), 1),
                            "gpu_tok_s": round(total_in_tokens / max(1e-6, step_dt) / world_size, 1),
                            "samples_s": round(args.global_batch / max(1e-6, step_dt), 2),
                            "gpu_mem_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 2),
                        }

                        for a in step_audits:
                            audit_f.write(json.dumps({"step": step, "rank": rank, **a}) + "\n")
                        audit_f.flush()

                        if rank == 0:
                            history.append(metric)
                            print(json.dumps(metric), flush=True)

                        if step in export_steps_set and step < total_steps:
                            _rank0(rank, f"[fast-sft] Exporting intermediate HF checkpoint-step-{step}/...")
                            ic_info = export_full_hf_checkpoint(
                                model, proc, args.output, rank, subdir=f"checkpoint-step-{step}"
                            )
                            _rank0(rank, f"[fast-sft] Intermediate HF checkpoint ready: {json.dumps(ic_info)}")

                        if args.save_every > 0 and step % args.save_every == 0 and step < total_steps:
                            latest_ckpt = save_dcp_checkpoint(
                                args.output,
                                model,
                                opt,
                                step=step,
                                epoch=epoch,
                                step_in_epoch=micro["step_in_epoch"] + 1,
                                rank=rank,
                                cpu_group=cpu_group,
                                previous=latest_ckpt if args.keep_latest_checkpoint else None,
                            )
                            _rank0(rank, f"[fast-sft] Saved resumable DCP checkpoint: {latest_ckpt}")

                        if step >= total_steps:
                            break

                        # Reset step accumulators
                        totals.zero_()
                        step_audits.clear()
                        step_micros = 0
                        data_wait_s = 0.0
                        step_t0 = time.perf_counter()

                    prev_end = time.perf_counter()

                epoch += 1
                skip_steps_in_epoch = 0

        # Final HF safetensors export
        del opt
        torch.cuda.empty_cache()
        ckpt_info: dict[str, Any] = {}
        if not args.skip_export:
            _rank0(rank, "[fast-sft] Exporting verified HuggingFace checkpoint-full/...")
            ckpt_info = export_full_hf_checkpoint(model, proc, args.output, rank)
            _rank0(rank, f"[fast-sft] Full weights exported and read back: {json.dumps(ckpt_info)}")

        wall_s = time.perf_counter() - t_wall_start
        if rank == 0:
            mean_step_s = sum(step_wall_times) / max(1, len(step_wall_times))
            median_step_s = sorted(step_wall_times)[len(step_wall_times) // 2] if step_wall_times else 0.0
            result = {
                "status": "succeeded",
                "framework": "qwen35-fast-sft (FSDP2+HSDP+VarlenPacking+Liger+FA2)",
                "strategy": strategy_name,
                "world_size": world_size,
                "optimizer_steps": step,
                "global_batch": args.global_batch,
                "pack_max_tokens": args.pack_max_tokens,
                "num_workers": args.num_workers,
                "train_vision": args.train_vision,
                "end_to_end_wall_s": round(wall_s, 2),
                "steady_step_mean_wall_s": round(mean_step_s, 3),
                "steady_step_median_wall_s": round(median_step_s, 3),
                "gpu_peak_allocated_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 2),
                "checkpoint": ckpt_info,
                "metrics": history,
            }
            (args.output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            _rank0(
                rank,
                f"[fast-sft] DONE! steps={step} wall={wall_s:.1f}s "
                f"steady_step_mean={mean_step_s:.2f}s median={median_step_s:.2f}s "
                f"peak_gpu={result['gpu_peak_allocated_gb']}GB",
            )
        dist.barrier()
        return 0
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
