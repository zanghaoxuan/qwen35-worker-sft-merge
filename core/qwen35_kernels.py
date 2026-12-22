"""High-throughput Hopper H100 kernel & exact varlen sequence-packing patches for Qwen3.5-VL.

Implements the fastest Dense Qwen3.5 SFT kernel stack on PyTorch 2.8 + CUDA 12.8 + Transformers 5.3:
1. Liger-Kernel (`apply_liger_kernel_to_qwen3_5`): fused Triton RMSNorm (offset=1.0), SwiGLU, M-RoPE & Vision RoPE.
2. Native PyTorch FlashAttention-2 Varlen (`aten._flash_attention_forward/_backward`) with direct GQA:
   - Accelerates ALL 8 Qwen3.5 Full-Attention layers (`head_dim=256`, causal varlen) with ZERO cross-sample bleed.
   - Accelerates ALL Qwen3.5 Vision Encoder blocks (`head_dim=72`, non-causal varlen) in 1 fused kernel launch
     instead of splitting every frame in a Python loop!
3. Exact Hybrid Gated DeltaNet Varlen Isolation (all 24 linear-attention layers):
   - Wires `seq_idx` into `causal_conv1d_fn` AND `cu_seqlens` into `fla.ops.gated_delta_rule.chunk_gated_delta_rule`
     so packed variable-length multimodal sequences have ZERO recurrent-state or conv1d bleed across boundaries.
   - Works seamlessly inside non-reentrant `torch.utils.checkpoint` (Activation Checkpointing) and FSDP2!
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import types
from typing import Any

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class PackContext:
    cu_seqlens_i32: torch.Tensor   # [N + 1], int32 on CUDA (for FlashAttention varlen)
    cu_seqlens_i64: torch.Tensor   # [N + 1], int64 on CUDA (for fla chunk_gated_delta_rule)
    cu_seqlens_cpu: torch.Tensor   # [N + 1], int64 on CPU  (avoids host sync inside fla)
    seq_idx_i32: torch.Tensor      # [1, total_len], int32 on CUDA (for causal_conv1d_fn)
    max_seqlen: int                # Python int max sample length in pack


_ACTIVE_PACK_CTX: PackContext | None = None


def get_pack_context() -> PackContext | None:
    return _ACTIVE_PACK_CTX


@contextmanager
def pack_context(lengths: list[int] | tuple[int, ...], device: torch.device):
    """Activate exact varlen packing context across FullAttn + GatedDeltaNet + Conv1D.

    Note: PyTorch non-reentrant activation checkpointing executes backward recomputation
    *outside* the forward `with pack_context(...)` block. Therefore, callers that use
    activation checkpointing should keep `pack_context` active across BOTH forward AND
    backward of the microstep (or call `build_pack_context` + `use_pack_context`)!
    """
    global _ACTIVE_PACK_CTX
    prev = _ACTIVE_PACK_CTX
    _ACTIVE_PACK_CTX = build_pack_context(lengths, device)
    try:
        yield _ACTIVE_PACK_CTX
    finally:
        _ACTIVE_PACK_CTX = prev


def build_pack_context(lengths: list[int] | tuple[int, ...], device: torch.device) -> PackContext:
    if not lengths or any(l <= 0 for l in lengths):
        raise ValueError(f"Invalid packed sequence lengths: {lengths}")
    cum = [0]
    for l in lengths:
        cum.append(cum[-1] + int(l))
    cu_cpu = torch.tensor(cum, dtype=torch.int64, device="cpu")
    cu_i64 = cu_cpu.to(device=device, non_blocking=True)
    cu_i32 = cu_i64.to(dtype=torch.int32)
    # Build seq_idx [1, total_len] in int32: [0,0,..., 1,1,..., N-1,N-1,...]
    lens_t = torch.tensor(lengths, dtype=torch.int64, device=device)
    seq_ids = torch.arange(len(lengths), dtype=torch.int32, device=device)
    seq_idx = torch.repeat_interleave(seq_ids, lens_t).unsqueeze(0).contiguous()
    return PackContext(
        cu_seqlens_i32=cu_i32,
        cu_seqlens_i64=cu_i64,
        cu_seqlens_cpu=cu_cpu,
        seq_idx_i32=seq_idx,
        max_seqlen=max(int(l) for l in lengths),
    )


class _NativeVarlenFlashAttn(torch.autograd.Function):
    """Zero-overhead autograd wrapper around PyTorch 2.8 built-in FlashAttention-2 varlen ops."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_q: torch.Tensor,
        cu_k: torch.Tensor,
        max_q: int,
        max_k: int,
        causal: bool,
        scale: float,
    ) -> torch.Tensor:
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        out, lse, rng_state, unused, _ = torch.ops.aten._flash_attention_forward(
            q, k, v, cu_q, cu_k, max_q, max_k, 0.0, causal, False, scale=scale
        )
        ctx.save_for_backward(q, k, v, out, lse, cu_q, cu_k, rng_state, unused)
        ctx.max_q = max_q
        ctx.max_k = max_k
        ctx.causal = causal
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        q, k, v, out, lse, cu_q, cu_k, rng_state, unused = ctx.saved_tensors
        dq, dk, dv = torch.ops.aten._flash_attention_backward(
            dout.contiguous(),
            q,
            k,
            v,
            out,
            lse,
            cu_q,
            cu_k,
            ctx.max_q,
            ctx.max_k,
            0.0,
            ctx.causal,
            rng_state,
            unused,
            scale=ctx.scale,
        )
        return dq, dk, dv, None, None, None, None, None, None


def varlen_flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    *,
    causal: bool,
    scale: float,
) -> torch.Tensor:
    """Run built-in FlashAttention-2 varlen on [total_seq, n_heads, head_dim] bf16/fp16 tensors."""
    if q.dtype not in (torch.bfloat16, torch.float16):
        q = q.to(torch.bfloat16)
        k = k.to(torch.bfloat16)
        v = v.to(torch.bfloat16)
    return _NativeVarlenFlashAttn.apply(
        q, k, v, cu_seqlens_q, cu_seqlens_k, int(max_seqlen_q), int(max_seqlen_k), bool(causal), float(scale)
    )


def _varlen_text_attention_interface(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    is_causal: bool | None = None,
    **kwargs,
):
    """Transformers ALL_ATTENTION_FUNCTIONS interface using native varlen FlashAttention-2.

    Inputs from Qwen3_5Attention: query/key/value are [B, H, L, D].
    Returns (attn_output [B, L, H, D], None).
    """
    scale = float(scaling) if scaling is not None else float(query.shape[-1] ** -0.5)
    causal = True if is_causal is None else bool(is_causal)
    ctx = _ACTIVE_PACK_CTX
    if ctx is not None and query.shape[0] == 1:
        # Packed varlen sequence: [1, H, total_L, D] -> [total_L, H, D]
        q = query.squeeze(0).transpose(0, 1)
        k = key.squeeze(0).transpose(0, 1)
        v = value.squeeze(0).transpose(0, 1)
        out = varlen_flash_attention(
            q, k, v,
            ctx.cu_seqlens_i32, ctx.cu_seqlens_i32,
            ctx.max_seqlen, ctx.max_seqlen,
            causal=causal, scale=scale,
        )
        return out.unsqueeze(0), None

    # Unpacked path (or B > 1): PyTorch SDPA dispatches to cuDNN Hopper TMA / FlashAttention automatically.
    enable_gqa = query.shape[1] != key.shape[1]
    out = F.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=attention_mask,
        dropout_p=0.0,
        is_causal=(attention_mask is None and causal and query.shape[2] > 1),
        scale=scale,
        enable_gqa=enable_gqa,
    )
    return out.transpose(1, 2).contiguous(), None


def _patch_vision_attention_varlen(model: torch.nn.Module) -> int:
    """Patch Qwen3_5VisionAttention to execute all frames in 1 fused varlen FlashAttention kernel."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qm

    count = 0
    for mod in model.modules():
        if isinstance(mod, qm.Qwen3_5VisionAttention):
            def _fast_vision_attn_forward(
                self,
                hidden_states: torch.Tensor,
                cu_seqlens: torch.Tensor,
                rotary_pos_emb: torch.Tensor | None = None,
                position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
                **kwargs,
            ) -> torch.Tensor:
                seq_length = hidden_states.shape[0]
                query_states, key_states, value_states = (
                    self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
                )
                cos, sin = position_embeddings
                query_states, key_states = qm.apply_rotary_pos_emb_vision(query_states, key_states, cos, sin)
                cu_i32 = cu_seqlens.to(device=query_states.device, dtype=torch.int32)
                max_seqlen = int((cu_i32[1:] - cu_i32[:-1]).max().item())
                attn_output = varlen_flash_attention(
                    query_states,
                    key_states,
                    value_states,
                    cu_i32,
                    cu_i32,
                    max_seqlen,
                    max_seqlen,
                    causal=False,
                    scale=self.scaling,
                )
                attn_output = attn_output.reshape(seq_length, -1).contiguous()
                return self.proj(attn_output)

            mod.forward = types.MethodType(_fast_vision_attn_forward, mod)
            count += 1
    return count


def _patch_gated_deltanet_varlen(model: torch.nn.Module) -> int:
    """Patch Qwen3_5GatedDeltaNet to pass seq_idx (Conv1D) & cu_seqlens (FLA DeltaNet) when packing."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qm

    count = 0
    for mod in model.modules():
        if isinstance(mod, qm.Qwen3_5GatedDeltaNet):
            def _varlen_gdn_forward(
                self,
                hidden_states: torch.Tensor,
                cache_params=None,
                cache_position: torch.LongTensor | None = None,
                attention_mask: torch.Tensor | None = None,
            ):
                ctx = _ACTIVE_PACK_CTX
                if ctx is None:
                    hidden_states = qm.apply_mask_to_padding_states(hidden_states, attention_mask)

                batch_size, seq_len, _ = hidden_states.shape
                use_precomputed_states = (
                    cache_params is not None
                    and cache_params.has_previous_state
                    and seq_len == 1
                    and cache_position is not None
                )
                if cache_params is not None:
                    conv_state = cache_params.conv_states[self.layer_idx]
                    recurrent_state = cache_params.recurrent_states[self.layer_idx]

                mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
                z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
                b = self.in_proj_b(hidden_states)
                a = self.in_proj_a(hidden_states)

                if use_precomputed_states:
                    mixed_qkv = self.causal_conv1d_update(
                        mixed_qkv,
                        conv_state,
                        self.conv1d.weight.squeeze(1),
                        self.conv1d.bias,
                        self.activation,
                    )
                else:
                    if cache_params is not None:
                        conv_state = F.pad(mixed_qkv, (self.conv_kernel_size - mixed_qkv.shape[-1], 0))
                        cache_params.conv_states[self.layer_idx] = conv_state
                    if self.causal_conv1d_fn is not None:
                        seq_idx = ctx.seq_idx_i32 if (ctx is not None and batch_size == 1) else None
                        mixed_qkv = self.causal_conv1d_fn(
                            x=mixed_qkv,
                            weight=self.conv1d.weight.squeeze(1),
                            bias=self.conv1d.bias,
                            activation=self.activation,
                            seq_idx=seq_idx,
                        )
                    else:
                        if ctx is not None and batch_size == 1:
                            # Fallback safe per-segment conv1d if causal_conv1d_fn is absent
                            cu = ctx.cu_seqlens_cpu.tolist()
                            segs = [
                                F.silu(self.conv1d(mixed_qkv[:, :, s:e])[:, :, : e - s])
                                for s, e in zip(cu[:-1], cu[1:])
                            ]
                            mixed_qkv = torch.cat(segs, dim=2)
                        else:
                            mixed_qkv = F.silu(self.conv1d(mixed_qkv)[:, :, :seq_len])

                mixed_qkv = mixed_qkv.transpose(1, 2)
                query, key, value = torch.split(
                    mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1
                )
                query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
                key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
                value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

                beta = b.sigmoid()
                g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
                if self.num_v_heads // self.num_k_heads > 1:
                    query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
                    key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)

                if not use_precomputed_states:
                    if ctx is not None and batch_size == 1:
                        core_attn_out, last_recurrent_state = self.chunk_gated_delta_rule(
                            query,
                            key,
                            value,
                            g=g,
                            beta=beta,
                            initial_state=None,
                            output_final_state=cache_params is not None,
                            use_qk_l2norm_in_kernel=True,
                            cu_seqlens=ctx.cu_seqlens_i64,
                            cu_seqlens_cpu=ctx.cu_seqlens_cpu,
                        )
                    else:
                        core_attn_out, last_recurrent_state = self.chunk_gated_delta_rule(
                            query,
                            key,
                            value,
                            g=g,
                            beta=beta,
                            initial_state=None,
                            output_final_state=cache_params is not None,
                            use_qk_l2norm_in_kernel=True,
                        )
                else:
                    core_attn_out, last_recurrent_state = self.recurrent_gated_delta_rule(
                        query,
                        key,
                        value,
                        g=g,
                        beta=beta,
                        initial_state=recurrent_state,
                        output_final_state=cache_params is not None,
                        use_qk_l2norm_in_kernel=True,
                    )

                if cache_params is not None:
                    cache_params.recurrent_states[self.layer_idx] = last_recurrent_state

                core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
                z = z.reshape(-1, self.head_v_dim)
                core_attn_out = self.norm(core_attn_out, z)
                core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)
                return self.out_proj(core_attn_out)

            mod.forward = types.MethodType(_varlen_gdn_forward, mod)
            count += 1
    return count


def _patch_text_model_skip_dense_mask(model: torch.nn.Module) -> None:
    """When varlen packing is active, skip building O(L^2) causal masks in Qwen3_5TextModel."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qm

    text_model = model.model.language_model
    orig_forward = text_model.forward

    def _fast_text_forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        cache_position=None,
        **kwargs,
    ):
        if _ACTIVE_PACK_CTX is None or use_cache or past_key_values is not None:
            return orig_forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                cache_position=cache_position,
                **kwargs,
            )

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if cache_position is None:
            cache_position = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device)
        if position_ids is None:
            position_ids = cache_position.view(1, 1, -1).expand(4, inputs_embeds.shape[0], -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(4, position_ids.shape[0], -1)
        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            position_ids = position_ids[1:]

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
            hidden_states = decoder_layer(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=None,
                position_ids=position_ids,
                past_key_values=None,
                use_cache=False,
                cache_position=cache_position,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)
        return qm.Qwen3_5ModelOutputWithPast(last_hidden_state=hidden_states, past_key_values=None)

    text_model.forward = types.MethodType(_fast_text_forward, text_model)


def _patch_fla_eliminate_nb_recompile() -> int:
    """Eliminate 28s+ per-length Triton re-autotuning in fla l2norm & fused_norm_gate.

    In fla_core 0.4.2, l2norm_{fwd,bwd}_kernel and layer_norm_gated_{fwd,bwd}_kernel declare a dummy
    `NB: tl.constexpr` (unused in the kernel body!) in `@triton.autotune(key=[..., "NB"])`, where
    `NB = cdiv(seq_len * 32, 65536) = cdiv(seq_len, 2048)`. Every new 2K-token bucket triggers a
    ~30s Triton recompilation + autotune stall! Pinning `NB=1` at dispatch preserves bit-exact math
    while compiling each kernel ONCE for all sequence lengths [1..65536].
    """
    patched = 0
    targets = []
    try:
        from fla.modules import l2norm as _l2
        for name in ("l2norm_fwd_kernel", "l2norm_bwd_kernel"):
            if hasattr(_l2, name):
                targets.append(getattr(_l2, name))
    except Exception:
        pass
    try:
        from fla.modules import fused_norm_gate as _fng
        for name in (
            "layer_norm_gated_fwd_kernel",
            "layer_norm_gated_bwd_kernel",
            "layer_norm_gated_fwd_kernel1",
            "layer_norm_gated_bwd_kernel1",
        ):
            if hasattr(_fng, name):
                targets.append(getattr(_fng, name))
    except Exception:
        pass

    for fn in targets:
        # Unwrap heuristics -> autotuner if nested, and intercept `.run` at the outermost callable
        if getattr(fn, "_nb_pinned", False):
            continue
        orig_run = fn.run

        def _make_pinned(orig):
            def _pinned_run(*args, **kwargs):
                if "NB" in kwargs:
                    kwargs["NB"] = 1
                return orig(*args, **kwargs)
            return _pinned_run

        fn.run = _make_pinned(orig_run)
        fn._nb_pinned = True
        patched += 1
    return patched


def apply_qwen35_fast_kernels(
    model: torch.nn.Module,
    *,
    use_liger: bool = True,
    use_varlen_flash: bool = True,
) -> dict[str, Any]:
    """Apply all Qwen3.5 Hopper fast-training patches in-place onto a loaded Qwen3_5ForConditionalGeneration."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    report: dict[str, Any] = {
        "liger_applied": False,
        "varlen_text_attn": False,
        "varlen_vision_layers": 0,
        "varlen_gdn_layers": 0,
        "fla_nb_pinned": 0,
    }
    report["fla_nb_pinned"] = _patch_fla_eliminate_nb_recompile()

    if use_liger:
        from liger_kernel.transformers import apply_liger_kernel_to_qwen3_5

        apply_liger_kernel_to_qwen3_5(
            rope=True,
            rms_norm=True,
            swiglu=True,
            cross_entropy=False,
            fused_linear_cross_entropy=False,
            model=model,
        )
        report["liger_applied"] = True

    if use_varlen_flash:
        ALL_ATTENTION_FUNCTIONS.register("qwen35_varlen_flash", _varlen_text_attention_interface)
        model.config._attn_implementation = "qwen35_varlen_flash"
        model.config.text_config._attn_implementation = "qwen35_varlen_flash"
        model.config.vision_config._attn_implementation = "qwen35_varlen_flash"
        for mod in model.modules():
            cfg = getattr(mod, "config", None)
            if cfg is not None and hasattr(cfg, "_attn_implementation"):
                cfg._attn_implementation = "qwen35_varlen_flash"
        report["varlen_text_attn"] = True
        report["varlen_vision_layers"] = _patch_vision_attention_varlen(model)

    report["varlen_gdn_layers"] = _patch_gated_deltanet_varlen(model)
    _patch_text_model_skip_dense_mask(model)
    return report
