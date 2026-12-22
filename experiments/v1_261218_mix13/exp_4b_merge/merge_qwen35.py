#!/usr/bin/env python3
"""Offline Task-Vector Diagnostics & Multi-Method Parameter Merging for Qwen3.5-VL Experts.

Reads HuggingFace safetensors checkpoints directly (shard-by-shard, low CPU RAM) and supports:
  - diagnose       : Per-expert & per-module L2 norms + pairwise cosine similarity matrix.
  - linear_soup    : Weighted Model Soup (sum_i w_i * theta_i).
  - task_arithmetic: theta_0 + lam * sum_i w_i * tau_i (optional L2 norm equalization).
  - ties           : Trim top-k% magnitude -> Elect Sign -> Disjoint Mean -> scale by lam.
  - dare_linear    : Random drop (1-density) & rescale -> weighted sum -> scale by lam.
  - dare_ties      : DARE drop & rescale -> TIES Elect Sign + Disjoint Mean -> scale by lam.
  - breadcrumbs    : Dual-tail pruning (drop bottom noise + top outlier gamma%) -> merge -> scale.
  - della          : Magnitude-adaptive dropout (DELLA-Merging) -> Elect Sign + Disjoint Mean.

All methods support Qwen3.5 hybrid module-wise scaling:
  --head-scale        (lm_head / embed_tokens, e.g. 0.25 to prevent MCQ single-letter collapse)
  --linear-attn-scale (24 GatedDeltaNet layers)
  --full-attn-scale   (8 Full-Attention layers)
  --mlp-scale         (MLP layers)
Frozen vision weights (`visual.*`) remain bit-identical to base when all experts have frozen vision.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import shutil
import time
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def _load_weight_map(ckpt_dir: Path) -> tuple[dict[str, Path], list[str]]:
    idx_path = ckpt_dir / "model.safetensors.index.json"
    if idx_path.exists():
        wmap = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        return {k: ckpt_dir / v for k, v in wmap.items()}, sorted(set(wmap.values()))
    single = ckpt_dir / "model.safetensors"
    if single.exists():
        with safe_open(single, framework="pt", device="cpu") as f:
            keys = list(f.keys())
        return {k: single for k in keys}, ["model.safetensors"]
    raise FileNotFoundError(f"No safetensors weights found in {ckpt_dir}")


def _module_bucket(key: str) -> str:
    if "visual." in key:
        return "visual"
    if "lm_head" in key or "embed_tokens" in key:
        return "head_embed"
    if ".linear_attn." in key:
        return "linear_attn"
    if ".self_attn." in key:
        return "full_attn"
    if ".mlp." in key:
        return "mlp"
    return "norm_other"


class _ShardCache:
    """Keep safetensors file handles cached cleanly for fast per-tensor reads."""

    def __init__(self, ckpt_dir: Path):
        self.ckpt_dir = ckpt_dir
        self.wmap, self.shards = _load_weight_map(ckpt_dir)
        self._handles: dict[Path, Any] = {}

    def get(self, key: str) -> torch.Tensor:
        if key not in self.wmap and key == "lm_head.weight" and "model.language_model.embed_tokens.weight" in self.wmap:
            key = "model.language_model.embed_tokens.weight"
        p = self.wmap[key]
        h = self._handles.get(p)
        if h is None:
            h = safe_open(p, framework="pt", device="cpu")
            self._handles[p] = h
        return h.get_tensor(key)

    def has(self, key: str) -> bool:
        if key in self.wmap:
            return True
        return key == "lm_head.weight" and "model.language_model.embed_tokens.weight" in self.wmap

    def keys(self) -> list[str]:
        return list(self.wmap.keys())

    def close(self) -> None:
        self._handles.clear()


def compute_diagnostics(base_dir: Path, experts: dict[str, Path], out_json: Path | None = None) -> dict[str, Any]:
    names = list(experts.keys())
    base = _ShardCache(base_dir)
    caches = {n: _ShardCache(p) for n, p in experts.items()}
    # Intersect with all experts (skips unused base mtp.* auxiliary head keys absent in SFT checkpoints)
    common = set(base.keys())
    for c in caches.values():
        common &= set(c.keys())
    keys = sorted(common)

    sq_norms = {n: 0.0 for n in names}
    bucket_sq = {n: defaultdict(float) for n in names}
    dot_mat = {a: {b: 0.0 for b in names} for a in names}

    for k in keys:
        b_t = base.get(k).float()
        bkt = _module_bucket(k)
        taus = {}
        for n in names:
            d = caches[n].get(k).float() - b_t
            sn = float(d.pow(2).sum().item())
            sq_norms[n] += sn
            bucket_sq[n][bkt] += sn
            taus[n] = d
        for i, a in enumerate(names):
            for b in names[i:]:
                dp = float((taus[a] * taus[b]).sum().item())
                dot_mat[a][b] += dp
                if a != b:
                    dot_mat[b][a] += dp

    norms = {n: math.sqrt(v) for n, v in sq_norms.items()}
    bucket_norms = {n: {bk: round(math.sqrt(v), 5) for bk, v in sorted(d.items())} for n, d in bucket_sq.items()}
    cos_mat = {
        a: {
            b: round(dot_mat[a][b] / max(1e-12, norms[a] * norms[b]), 4)
            for b in names
        }
        for a in names
    }
    report = {
        "base": str(base_dir),
        "experts": {n: str(p) for n, p in experts.items()},
        "global_l2_norm": {n: round(v, 5) for n, v in norms.items()},
        "module_l2_norm": bucket_norms,
        "pairwise_cosine": cos_mat,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    base.close()
    for c in caches.values():
        c.close()
    return report


def _topk_mask(t: torch.Tensor, density: float) -> torch.Tensor:
    if density >= 1.0 or t.numel() <= 1:
        return t
    flat = t.abs().reshape(-1)
    k = max(1, int(round(flat.numel() * density)))
    if k >= flat.numel():
        return t
    # kthvalue finds the (N - k)-th smallest element -> threshold for top-k
    thresh = torch.kthvalue(flat, flat.numel() - k).values
    return torch.where(t.abs() > thresh, t, torch.zeros_like(t))


def _breadcrumbs_prune(t: torch.Tensor, density: float, top_gamma: float) -> torch.Tensor:
    if t.numel() <= 2:
        return t
    flat = t.abs().reshape(-1)
    n = flat.numel()
    lo_idx = max(1, min(n - 1, int(round(n * (1.0 - density - top_gamma)))))
    hi_idx = max(lo_idx + 1, min(n, int(round(n * (1.0 - top_gamma)))))
    lo = torch.kthvalue(flat, lo_idx).values
    hi = torch.kthvalue(flat, hi_idx).values if top_gamma > 0 else flat.max() + 1.0
    keep = (t.abs() > lo) & (t.abs() <= hi)
    return torch.where(keep, t, torch.zeros_like(t))


def _dare_prune(t: torch.Tensor, density: float, seed: int) -> torch.Tensor:
    if density >= 1.0:
        return t
    gen = torch.Generator(device=t.device)
    gen.manual_seed(seed)
    mask = torch.rand(t.shape, generator=gen, device=t.device, dtype=torch.float32) < density
    return torch.where(mask, t / density, torch.zeros_like(t))


def _della_prune(t: torch.Tensor, density: float, epsilon: float, seed: int) -> torch.Tensor:
    """DELLA magnitude-adaptive pruning: larger weights have lower drop probability."""
    if density >= 1.0 or t.numel() <= 1:
        return t
    p_drop = 1.0 - density
    eps = min(epsilon, p_drop, 1.0 - p_drop) * 0.99
    flat_abs = t.abs().reshape(-1)
    # Approximate normalized magnitude rank in [0, 1] via argsort on flat tensor
    order = torch.argsort(flat_abs)
    ranks = torch.empty_like(flat_abs)
    ranks[order] = torch.linspace(0.0, 1.0, steps=flat_abs.numel(), device=t.device, dtype=torch.float32)
    # High magnitude (rank=1) -> drop_prob = p_drop - eps; low magnitude (rank=0) -> p_drop + eps
    drop_probs = (p_drop + eps * (1.0 - 2.0 * ranks)).clamp(0.01, 0.99).reshape(t.shape)
    keep_probs = 1.0 - drop_probs
    gen = torch.Generator(device=t.device)
    gen.manual_seed(seed)
    keep = torch.rand(t.shape, generator=gen, device=t.device, dtype=torch.float32) < keep_probs
    return torch.where(keep, t / keep_probs, torch.zeros_like(t))


def _ties_disjoint_merge(taus: list[torch.Tensor], weights: list[float], *, average_agreeing: bool = True) -> torch.Tensor:
    """Elect sign from weighted sum, then combine agreeing non-zero entries (streaming O(1) memory).

    - average_agreeing=True  (TIES / Breadcrumbs): disjoint mean over agreeing non-zero entries.
    - average_agreeing=False (DARE-TIES / DELLA): weighted sum over agreeing entries, because
      DARE/DELLA already rescale surviving entries by 1/p_keep (dividing by agreeing count would
      double-amplify the delta by ~1/density!).
    """
    weighted_sum = torch.zeros_like(taus[0])
    for d, wi in zip(taus, weights):
        weighted_sum.add_(d, alpha=wi)
    elected_sign = torch.sign(weighted_sum)
    del weighted_sum

    agree_sum = torch.zeros_like(taus[0])
    w_denom = torch.zeros_like(taus[0]) if average_agreeing else None
    zero = torch.zeros((), device=taus[0].device, dtype=taus[0].dtype)
    for d, wi in zip(taus, weights):
        agree = (torch.sign(d) == elected_sign) & (d != 0)
        agree_sum.add_(torch.where(agree, d, zero), alpha=wi)
        if w_denom is not None:
            w_denom.add_(agree.to(d.dtype), alpha=wi)
        del agree
    if w_denom is None:
        return agree_sum
    out = torch.where(w_denom > 0, agree_sum / w_denom.clamp(min=1e-12), zero)
    return out


def merge_experts(
    *,
    base_dir: Path,
    experts: dict[str, Path],
    output_dir: Path,
    method: str,
    weights: list[float],
    lam: float = 1.0,
    density: float = 0.3,
    top_gamma: float = 0.01,
    della_eps: float = 0.15,
    normalize_norms: bool = False,
    head_scale: float = 1.0,
    linear_attn_scale: float = 1.0,
    full_attn_scale: float = 1.0,
    mlp_scale: float = 1.0,
    seed: int = 42,
    device: str = "cpu",
    precomputed_diag: dict[str, Any] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    names = list(experts.keys())
    assert len(weights) == len(names), "weights length must match experts"
    w_sum = sum(weights)
    norm_weights = [w / w_sum for w in weights]

    # Optional global L2 norm equalization (critical when bench dataset sizes differ 5x-10x!)
    norm_factors = [1.0] * len(names)
    diag = precomputed_diag
    if normalize_norms:
        if diag is None:
            diag = compute_diagnostics(base_dir, experts)
        l2s = [diag["global_l2_norm"][n] for n in names]
        mean_l2 = sum(l2s) / max(1, len(l2s))
        norm_factors = [mean_l2 / max(1e-12, v) for v in l2s]

    base = _ShardCache(base_dir)
    caches = {n: _ShardCache(p) for n, p in experts.items()}
    dev = torch.device(device)

    # Use first expert's shard layout (clean SFT-exported keys without unused base mtp.* tensors)
    first_expert_dir = next(iter(experts.values()))
    idx_path = first_expert_dir / "model.safetensors.index.json"
    if idx_path.exists():
        wmap = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        shard_to_keys: dict[str, list[str]] = defaultdict(list)
        for k, sname in wmap.items():
            shard_to_keys[sname].append(k)
    else:
        shard_to_keys = {"model.safetensors": sorted(caches[names[0]].keys())}

    tmp_dir = output_dir.parent / f".{output_dir.name}.tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Copy all non-safetensors metadata/tokenizer/config files from first expert (preserves verified EOS + shard index)
    for item in first_expert_dir.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors"):
            shutil.copy2(item, tmp_dir / item.name)
    # Fill any extra base config files not present in expert dir
    for item in base_dir.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors") and not (tmp_dir / item.name).exists():
            shutil.copy2(item, tmp_dir / item.name)

    scale_by_bucket = {
        "visual": 1.0,
        "head_embed": head_scale,
        "linear_attn": linear_attn_scale,
        "full_attn": full_attn_scale,
        "mlp": mlp_scale,
        "norm_other": 1.0,
    }
    merged_delta_sq = 0.0

    for shard_name in sorted(shard_to_keys):
        out_tensors: dict[str, torch.Tensor] = {}
        for key in shard_to_keys[shard_name]:
            b_orig = base.get(key)
            orig_dtype = b_orig.dtype
            if not b_orig.is_floating_point():
                out_tensors[key] = b_orig.clone()
                continue

            bkt = _module_bucket(key)
            b_t = b_orig.to(device=dev, dtype=torch.float32)

            # Fast path for frozen visual tower: verify exact equality and copy straight from base
            taus = []
            max_delta = 0.0
            for i, n in enumerate(names):
                e_t = caches[n].get(key).to(device=dev, dtype=torch.float32)
                d = (e_t - b_t) * norm_factors[i]
                md = float(d.abs().max().item())
                if md > max_delta:
                    max_delta = md
                taus.append(d)

            if max_delta == 0.0:
                out_tensors[key] = b_orig.clone()
                continue

            eff_lam = lam * scale_by_bucket[bkt]
            seed_key = "model.language_model.embed_tokens.weight" if key == "lm_head.weight" else key
            key_seed = seed + int(hashlib.sha256(seed_key.encode("utf-8")).hexdigest()[:8], 16)

            if method == "linear_soup":
                # Convex combination (mean when weights are equal, lam=1.0)
                delta = sum(w * d for w, d in zip(norm_weights, taus))
            elif method == "task_arithmetic":
                # Standard Task Arithmetic: base + lam * sum_i (w_i * tau_i)
                delta = sum(w * d for w, d in zip(weights, taus))
            elif method == "ties":
                pruned = [_topk_mask(d, density) for d in taus]
                delta = _ties_disjoint_merge(pruned, weights, average_agreeing=True)
            elif method == "dare_linear":
                pruned = [_dare_prune(d, density, key_seed + i * 31) for i, d in enumerate(taus)]
                delta = sum(w * d for w, d in zip(weights, pruned))
            elif method == "dare_ties":
                pruned = [_dare_prune(d, density, key_seed + i * 31) for i, d in enumerate(taus)]
                delta = _ties_disjoint_merge(pruned, weights, average_agreeing=False)
            elif method == "breadcrumbs":
                pruned = [_breadcrumbs_prune(d, density, top_gamma) for d in taus]
                delta = _ties_disjoint_merge(pruned, weights, average_agreeing=True)
            elif method == "della":
                pruned = [_della_prune(d, density, della_eps, key_seed + i * 31) for i, d in enumerate(taus)]
                delta = _ties_disjoint_merge(pruned, weights, average_agreeing=False)
            else:
                raise ValueError(f"Unsupported merge method: {method}")

            scaled_delta = eff_lam * delta
            merged_delta_sq += float(torch.sum(scaled_delta * scaled_delta).item())
            merged = b_t + scaled_delta
            out_tensors[key] = merged.to(device="cpu", dtype=orig_dtype).contiguous()

        save_file(out_tensors, str(tmp_dir / shard_name), metadata={"format": "pt"})
        del out_tensors

    merged_l2 = math.sqrt(merged_delta_sq)
    meta = {
        "method": method,
        "base": str(base_dir),
        "experts": {n: str(p) for n, p in experts.items()},
        "weights": dict(zip(names, weights)),
        "norm_weights": dict(zip(names, norm_weights)),
        "norm_factors": dict(zip(names, [round(x, 4) for x in norm_factors])),
        "lambda": lam,
        "density": density,
        "top_gamma": top_gamma,
        "della_eps": della_eps,
        "normalize_norms": normalize_norms,
        "module_scales": scale_by_bucket,
        "merged_delta_l2": round(merged_l2, 5),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (tmp_dir / "merge_recipe.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if output_dir.exists():
        shutil.rmtree(output_dir)
    tmp_dir.rename(output_dir)

    base.close()
    for c in caches.values():
        c.close()
    return meta


def main() -> int:
    p = argparse.ArgumentParser(description="Qwen3.5 Multi-Method Task-Vector Merging & Diagnostics")
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--experts", nargs="+", required=True, help="List of name=/path/to/checkpoint-full")
    p.add_argument("--method", choices=(
        "diagnose", "linear_soup", "task_arithmetic", "ties", "dare_linear", "dare_ties", "breadcrumbs", "della"
    ), required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--weights", nargs="*", type=float, default=None)
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--density", type=float, default=0.3)
    p.add_argument("--top-gamma", type=float, default=0.01)
    p.add_argument("--della-eps", type=float, default=0.15)
    p.add_argument("--normalize-norms", action="store_true")
    p.add_argument("--head-scale", type=float, default=1.0)
    p.add_argument("--linear-attn-scale", type=float, default=1.0)
    p.add_argument("--full-attn-scale", type=float, default=1.0)
    p.add_argument("--mlp-scale", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    experts: dict[str, Path] = {}
    for spec in args.experts:
        if "=" in spec:
            name, path = spec.split("=", 1)
        else:
            path = spec
            name = Path(spec).parent.name
        experts[name] = Path(path)

    if args.method == "diagnose":
        rep = compute_diagnostics(args.base, experts, out_json=args.output)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0

    weights = args.weights if args.weights else [1.0] * len(experts)
    meta = merge_experts(
        base_dir=args.base,
        experts=experts,
        output_dir=args.output,
        method=args.method,
        weights=weights,
        lam=args.lam,
        density=args.density,
        top_gamma=args.top_gamma,
        della_eps=args.della_eps,
        normalize_norms=args.normalize_norms,
        head_scale=args.head_scale,
        linear_attn_scale=args.linear_attn_scale,
        full_attn_scale=args.full_attn_scale,
        mlp_scale=args.mlp_scale,
        seed=args.seed,
        device=args.device,
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
