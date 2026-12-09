"""Runtime-probed Ascend NPU operators with exact mathematical fallbacks."""
from __future__ import annotations

import logging
import os
from typing import Any, Optional, Sequence

import torch
import torch.nn.functional as F

try:
    import torch_npu  # type: ignore
except ImportError:
    torch_npu = None  # type: ignore

logger = logging.getLogger(__name__)

_ROPE_CACHE: dict[tuple[tuple[int, ...], tuple[int, ...], float], tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
_RF_SPARSE_FN: Any = None


def init_npu_runtime(local_rank: int) -> torch.device:
    """Bind local NPU device and configure non-JIT execution."""
    if torch_npu is None:
        return torch.device("cpu")
    torch.npu.set_device(local_rank)
    torch.npu.set_compile_mode(jit_compile=False)
    try:
        torch.npu.config.allow_internal_format = False
    except Exception as exc:
        logger.warning("Failed to set allow_internal_format=False: %s", exc)
    return torch.device(f"npu:{local_rank}")


def cast_weight_nz(tensor: torch.Tensor) -> torch.Tensor:
    """Cast 2D/3D weights (bf16/fp16/int8) to FRACTAL_NZ (format 29) when supported."""
    t = tensor.contiguous()
    if torch_npu is None or not hasattr(torch_npu, "npu_format_cast"):
        return t
    if t.device.type != "npu" or t.dtype not in (torch.bfloat16, torch.float16, torch.int8) or t.ndim not in (2, 3):
        return t
    prev_fmt = bool(getattr(torch.npu.config, "allow_internal_format", False))
    try:
        torch.npu.config.allow_internal_format = True
        return torch_npu.npu_format_cast(t, 29)
    except Exception:
        return t
    finally:
        torch.npu.config.allow_internal_format = prev_fmt


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """RMSNorm matching LingBotVideoRMSNorm; direct BF16 NPU path avoids FP32 cast round-trips."""
    if torch_npu is not None and x.device.type == "npu" and hasattr(torch_npu, "npu_rms_norm"):
        if x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16:
            return torch_npu.npu_rms_norm(x.contiguous(), weight, eps)[0]
        orig_dtype = x.dtype
        x_f32 = x if x.dtype == torch.float32 else x.float()
        w_f32 = weight if weight.dtype == torch.float32 else weight.float()
        out = torch_npu.npu_rms_norm(x_f32, w_f32, eps)[0]
        return out if orig_dtype == torch.float32 else out.to(orig_dtype)

    orig_dtype = x.dtype
    x_f32 = x if x.dtype == torch.float32 else x.float()
    w_f32 = weight if weight.dtype == torch.float32 else weight.float()
    var = x_f32.pow(2).mean(dim=-1, keepdim=True)
    out = x_f32 * torch.rsqrt(var + eps) * w_f32
    return out if orig_dtype == torch.float32 else out.to(orig_dtype)


def add_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused (x + residual) and RMSNorm returning (normed, updated_x)."""
    if (
        torch_npu is not None
        and x.device.type == "npu"
        and x.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and hasattr(torch_npu, "npu_add_rms_norm")
    ):
        y, _, x_out = torch_npu.npu_add_rms_norm(x.contiguous(), residual.contiguous(), weight, eps)
        return y, x_out
    x_out = x + residual
    return rms_norm(x_out, weight, eps), x_out


def _get_rope_axis_tables(
    axes_dims: tuple[int, int, int],
    axes_lens: tuple[int, int, int],
    theta: float,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    key = (axes_dims, axes_lens, float(theta))
    cached = _ROPE_CACHE.get(key)
    if cached is not None:
        return cached
    cos_axes: list[torch.Tensor] = []
    sin_axes: list[torch.Tensor] = []
    for d, end in zip(axes_dims, axes_lens):
        inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float64, device="cpu") / d))
        pos = torch.arange(end, dtype=torch.float64, device="cpu")
        angles = torch.outer(pos, inv_freq)
        cos_axes.append(torch.cos(angles).float())
        sin_axes.append(torch.sin(angles).float())
    _ROPE_CACHE[key] = (cos_axes, sin_axes)
    return cos_axes, sin_axes


def build_real_3d_rope(
    text_len: int,
    gt: int,
    gh: int,
    gw: int,
    axes_dims: tuple[int, int, int] = (32, 48, 48),
    theta: float = 256.0,
    device: Optional[torch.device] = None,
    pad_to_multiple: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Build real-valued (cos, sin) 3D RoPE tensors of shape (1, S_pad, 1, D)."""
    max_t = text_len + gt + 2
    max_h = gh + 2
    max_w = gw + 2
    t_len = max(8192, ((max_t + 1023) // 1024) * 1024)
    h_len = max(1024, ((max_h + 255) // 256) * 256)
    w_len = max(1024, ((max_w + 255) // 256) * 256)
    cos_axes, sin_axes = _get_rope_axis_tables(axes_dims, (t_len, h_len, w_len), theta)

    tt = torch.arange(gt, dtype=torch.int64, device="cpu") + (text_len + 1)
    hh = torch.arange(gh, dtype=torch.int64, device="cpu")
    ww = torch.arange(gw, dtype=torch.int64, device="cpu")
    vid_pos = torch.stack(torch.meshgrid(tt, hh, ww, indexing="ij"), dim=-1).flatten(0, 2)

    text_t = torch.arange(text_len, dtype=torch.int64, device="cpu") + 1
    zeros = torch.zeros_like(text_t)
    txt_pos = torch.stack((text_t, zeros, zeros), dim=-1)
    pos_ids = torch.cat((vid_pos, txt_pos), dim=0)  # (S_orig, 3)

    cos_half = torch.cat([cos_axes[i][pos_ids[:, i]] for i in range(3)], dim=-1)
    sin_half = torch.cat([sin_axes[i][pos_ids[:, i]] for i in range(3)], dim=-1)
    cos = cos_half.repeat_interleave(2, dim=-1)
    sin = sin_half.repeat_interleave(2, dim=-1)

    s_orig = int(cos.shape[0])
    pad = (pad_to_multiple - (s_orig % pad_to_multiple)) % pad_to_multiple
    if pad > 0:
        cos_pad = torch.ones((pad, cos.shape[-1]), dtype=cos.dtype)
        sin_pad = torch.zeros((pad, sin.shape[-1]), dtype=sin.dtype)
        cos = torch.cat((cos, cos_pad), dim=0)
        sin = torch.cat((sin, sin_pad), dim=0)

    cos = cos.unsqueeze(0).unsqueeze(2).contiguous()  # (1, S_pad, 1, head_dim)
    sin = sin.unsqueeze(0).unsqueeze(2).contiguous()
    if device is not None:
        cos = cos.to(device=device, non_blocking=True)
        sin = sin.to(device=device, non_blocking=True)
    return cos, sin, s_orig


def apply_rope_interleave(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply interleaved RoPE, using native dtype on NPU when cos/sin match x.dtype."""
    if torch_npu is not None and x.device.type == "npu" and hasattr(torch_npu, "npu_rotary_mul"):
        if x.dtype == cos.dtype == sin.dtype:
            return torch_npu.npu_rotary_mul(x, cos, sin, rotary_mode="interleave")
        orig_dtype = x.dtype
        x_f32 = x if x.dtype == torch.float32 else x.float()
        cos_f32 = cos if cos.dtype == torch.float32 else cos.float()
        sin_f32 = sin if sin.dtype == torch.float32 else sin.float()
        out = torch_npu.npu_rotary_mul(x_f32, cos_f32, sin_f32, rotary_mode="interleave")
        return out if orig_dtype == torch.float32 else out.to(orig_dtype)

    orig_dtype = x.dtype
    x_f32 = x if x.dtype == torch.float32 else x.float()
    cos_f32 = cos if cos.dtype == torch.float32 else cos.float()
    sin_f32 = sin if sin.dtype == torch.float32 else sin.float()
    x_even = x_f32[..., ::2]
    x_odd = x_f32[..., 1::2]
    c_half = cos_f32[..., ::2]
    s_half = sin_f32[..., ::2]
    out = torch.stack((x_even * c_half - x_odd * s_half, x_even * s_half + x_odd * c_half), dim=-1).flatten(-2)
    return out if orig_dtype == torch.float32 else out.to(orig_dtype)


def fused_attention_bnsd(
    q_bnsd: torch.Tensor,
    k_bnsd: torch.Tensor,
    v_bnsd: torch.Tensor,
    scale: float,
    valid_seq_len: Optional[int] = None,
) -> torch.Tensor:
    """Full-sequence attention over (B, H_local, S_pad, D) BNSD tensors without 2.4GB mask."""
    _, num_heads, seq_len, _ = q_bnsd.shape
    has_pad = valid_seq_len is not None and valid_seq_len < seq_len
    if has_pad:
        q_v = q_bnsd[:, :, :valid_seq_len].contiguous()
        k_v = k_bnsd[:, :, :valid_seq_len].contiguous()
        v_v = v_bnsd[:, :, :valid_seq_len].contiguous()
    else:
        q_v, k_v, v_v = q_bnsd, k_bnsd, v_bnsd

    if torch_npu is not None and q_v.device.type == "npu" and hasattr(torch_npu, "npu_fusion_attention"):
        out = torch_npu.npu_fusion_attention(
            q_v,
            k_v,
            v_v,
            head_num=num_heads,
            input_layout="BNSD",
            scale=scale,
            keep_prob=1.0,
            inner_precise=0,
        )[0]
    else:
        out = F.scaled_dot_product_attention(q_v, k_v, v_v, scale=scale)

    if has_pad:
        out = F.pad(out, (0, 0, 0, seq_len - valid_seq_len))
    return out


def fused_attention_bsnd(
    q_bsnd: torch.Tensor,
    k_bsnd: torch.Tensor,
    v_bsnd: torch.Tensor,
    scale: float,
    valid_seq_len: Optional[int] = None,
    use_fp16: bool = False,
) -> torch.Tensor:
    """Full-sequence attention over (B, S_pad, H_local, D) BSND tensors without 2.4GB mask."""
    _, seq_len, num_heads, _ = q_bsnd.shape
    orig_dtype = q_bsnd.dtype
    has_pad = valid_seq_len is not None and valid_seq_len < seq_len

    if torch_npu is not None and q_bsnd.device.type == "npu" and hasattr(torch_npu, "npu_fusion_attention"):
        if use_fp16:
            q_in = (q_bsnd[:, :valid_seq_len] if has_pad else q_bsnd).half()
            k_in = (k_bsnd[:, :valid_seq_len] if has_pad else k_bsnd).half()
            v_in = (v_bsnd[:, :valid_seq_len] if has_pad else v_bsnd).half()
        else:
            q_in = q_bsnd[:, :valid_seq_len].contiguous() if has_pad else q_bsnd
            k_in = k_bsnd[:, :valid_seq_len].contiguous() if has_pad else k_bsnd
            v_in = v_bsnd[:, :valid_seq_len].contiguous() if has_pad else v_bsnd
        out = torch_npu.npu_fusion_attention(
            q_in,
            k_in,
            v_in,
            head_num=num_heads,
            input_layout="BSND",
            scale=scale,
            keep_prob=1.0,
            inner_precise=1 if use_fp16 else 0,
        )[0]
        if out.dtype != orig_dtype:
            out = out.to(orig_dtype)
    else:
        q_v = q_bsnd[:, :valid_seq_len] if has_pad else q_bsnd
        k_v = k_bsnd[:, :valid_seq_len] if has_pad else k_bsnd
        v_v = v_bsnd[:, :valid_seq_len] if has_pad else v_bsnd
        out = F.scaled_dot_product_attention(
            q_v.transpose(1, 2), k_v.transpose(1, 2), v_v.transpose(1, 2), scale=scale
        ).transpose(1, 2)

    if has_pad:
        out = F.pad(out, (0, 0, 0, 0, 0, seq_len - valid_seq_len))
    return out


def fused_infer_attention_bnsd(
    q_bnsd: torch.Tensor,
    k_bnsd: torch.Tensor,
    v_bnsd: torch.Tensor,
    scale: float,
    valid_seq_len: Optional[int] = None,
) -> torch.Tensor:
    """Full-sequence exact attention via CANN 9.3 npu_fused_infer_attention_score (BNSD)."""
    _, num_heads, seq_len, _ = q_bnsd.shape
    has_pad = valid_seq_len is not None and valid_seq_len < seq_len
    if has_pad:
        q_v = q_bnsd[:, :, :valid_seq_len].contiguous()
        k_v = k_bnsd[:, :, :valid_seq_len].contiguous()
        v_v = v_bnsd[:, :, :valid_seq_len].contiguous()
    else:
        q_v, k_v, v_v = q_bnsd, k_bnsd, v_bnsd

    if torch_npu is not None and q_v.device.type == "npu" and hasattr(torch_npu, "npu_fused_infer_attention_score"):
        out = torch_npu.npu_fused_infer_attention_score(
            q_v,
            k_v,
            v_v,
            num_heads=num_heads,
            input_layout="BNSD",
            scale=scale,
            inner_precise=0,
        )[0]
    else:
        return fused_attention_bnsd(q_bnsd, k_bnsd, v_bnsd, scale, valid_seq_len=valid_seq_len)

    if has_pad:
        out = F.pad(out, (0, 0, 0, seq_len - valid_seq_len))
    return out


def fused_infer_attention_bsnd(
    q_bsnd: torch.Tensor,
    k_bsnd: torch.Tensor,
    v_bsnd: torch.Tensor,
    scale: float,
    valid_seq_len: Optional[int] = None,
) -> torch.Tensor:
    """Full-sequence exact attention via CANN 9.3 npu_fused_infer_attention_score (BSND)."""
    _, seq_len, num_heads, _ = q_bsnd.shape
    has_pad = valid_seq_len is not None and valid_seq_len < seq_len
    if has_pad:
        q_v = q_bsnd[:, :valid_seq_len].contiguous()
        k_v = k_bsnd[:, :valid_seq_len].contiguous()
        v_v = v_bsnd[:, :valid_seq_len].contiguous()
    else:
        q_v, k_v, v_v = q_bsnd, k_bsnd, v_bsnd

    if torch_npu is not None and q_v.device.type == "npu" and hasattr(torch_npu, "npu_fused_infer_attention_score"):
        out = torch_npu.npu_fused_infer_attention_score(
            q_v,
            k_v,
            v_v,
            num_heads=num_heads,
            input_layout="BSND",
            scale=scale,
            inner_precise=0,
        )[0]
    else:
        return fused_attention_bsnd(q_bsnd, k_bsnd, v_bsnd, scale, valid_seq_len=valid_seq_len)

    if has_pad:
        out = F.pad(out, (0, 0, 0, 0, 0, seq_len - valid_seq_len))
    return out


def _get_rf_sparse_fn() -> Any:
    global _RF_SPARSE_FN
    if _RF_SPARSE_FN is None:
        from mindiesd import sparse_attention as rf_sparse_fn
        if torch_npu is not None:
            torch.npu.config.allow_internal_format = False
        _RF_SPARSE_FN = rf_sparse_fn
    return _RF_SPARSE_FN


def sparse_attention_rf_v2(
    q_bsnd: torch.Tensor,
    k_bsnd: torch.Tensor,
    v_bsnd: torch.Tensor,
    scale: float,
    sparsity: float,
    video_latent_shape: Sequence[int],
    valid_seq_len: Optional[int] = None,
    use_fp16: bool = True,
) -> torch.Tensor:
    """MindIE-SD RainFusion rf_v2 sparse attention over (B, S_pad, H_local, D) BSND tensors."""
    _, seq_len, num_heads, _ = q_bsnd.shape
    orig_dtype = q_bsnd.dtype
    has_pad = valid_seq_len is not None and valid_seq_len < seq_len
    if q_bsnd.device.type == "npu":
        rf_fn = _get_rf_sparse_fn()
        if use_fp16:
            q_in = (q_bsnd[:, :valid_seq_len] if has_pad else q_bsnd).half()
            k_in = (k_bsnd[:, :valid_seq_len] if has_pad else k_bsnd).half()
            v_in = (v_bsnd[:, :valid_seq_len] if has_pad else v_bsnd).half()
        else:
            q_in = q_bsnd[:, :valid_seq_len].contiguous() if has_pad else q_bsnd
            k_in = k_bsnd[:, :valid_seq_len].contiguous() if has_pad else k_bsnd
            v_in = v_bsnd[:, :valid_seq_len].contiguous() if has_pad else v_bsnd
        out = rf_fn(
            q_in,
            k_in,
            v_in,
            head_num=num_heads,
            input_layout="BSND",
            scale=scale,
            sparse_type="rf_v2",
            block_size=128,
            sparsity=float(sparsity),
            inner_precise=1 if use_fp16 else 0,
            video_spans=[{"start": 0, "latent_shape": list(video_latent_shape)}],
        )
        if out.dtype != orig_dtype:
            out = out.to(orig_dtype)
    else:
        q_v = q_bsnd[:, :valid_seq_len] if has_pad else q_bsnd
        k_v = k_bsnd[:, :valid_seq_len] if has_pad else k_bsnd
        v_v = v_bsnd[:, :valid_seq_len] if has_pad else v_bsnd
        out = F.scaled_dot_product_attention(
            q_v.transpose(1, 2), k_v.transpose(1, 2), v_v.transpose(1, 2), scale=scale
        ).transpose(1, 2)

    if has_pad:
        out = F.pad(out, (0, 0, 0, 0, 0, seq_len - valid_seq_len))
    return out


def fused_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    valid_seq_len: Optional[int] = None,
) -> torch.Tensor:
    """Full-sequence attention over (B, S, H_local, D) BSND tensors."""
    return fused_attention_bsnd(q, k, v, scale, valid_seq_len=valid_seq_len)


def moe_gating_top_k(
    logits_fp32: torch.Tensor,
    bias_fp32: torch.Tensor,
    top_k: int = 8,
    k_group: int = 2,
    group_count: int = 4,
    routed_scaling_factor: float = 2.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 sigmoid group-limited top-k router matching LingBotVideoRouter exactly."""
    if torch_npu is not None and logits_fp32.device.type == "npu" and hasattr(torch_npu, "npu_moe_gating_top_k"):
        top_w, top_idx, _ = torch_npu.npu_moe_gating_top_k(
            logits_fp32,
            top_k,
            bias=bias_fp32,
            k_group=k_group,
            group_count=group_count,
            group_select_mode=1,
            renorm=0,
            norm_type=1,
            out_flag=False,
            routed_scaling_factor=routed_scaling_factor,
            eps=1e-20,
        )
        return top_w, top_idx

    num_tokens, num_experts = logits_fp32.shape
    scores = logits_fp32.sigmoid()
    scores_for_choice = scores + bias_fp32.unsqueeze(0)
    experts_per_group = num_experts // group_count
    grouped = scores_for_choice.view(num_tokens, group_count, experts_per_group)
    group_scores = grouped.topk(2, dim=-1)[0].sum(dim=-1)
    group_idx = torch.topk(group_scores, k=k_group, dim=-1, sorted=False)[1]
    group_mask = torch.zeros_like(group_scores).scatter_(1, group_idx, 1.0)
    score_mask = group_mask.unsqueeze(-1).expand(num_tokens, group_count, experts_per_group).reshape(num_tokens, -1)
    masked = scores_for_choice.masked_fill(~score_mask.bool(), float("-inf"))
    top_idx = torch.topk(masked, k=top_k, dim=-1, sorted=False)[1].to(torch.int32)
    top_w = scores.gather(1, top_idx.long())
    if top_k > 1:
        top_w = top_w / (top_w.sum(dim=-1, keepdim=True) + 1e-20)
    top_w = top_w * routed_scaling_factor
    return top_w, top_idx


def moe_local_experts_forward(
    x_all: torch.Tensor,
    top_idx_all: torch.Tensor,
    top_w_all: torch.Tensor,
    w13_nz: torch.Tensor,
    w2_nz: torch.Tensor,
    expert_start: int,
    expert_end: int,
    num_experts: int = 128,
) -> torch.Tensor:
    """Execute local-rank MoE experts [expert_start, expert_end) and return BF16 combine."""
    num_tokens, hidden_size = x_all.shape
    if (
        torch_npu is not None
        and x_all.device.type == "npu"
        and hasattr(torch_npu, "npu_moe_init_routing_v2")
        and hasattr(torch_npu, "npu_grouped_matmul")
        and hasattr(torch_npu, "npu_swiglu")
        and hasattr(torch_npu, "npu_moe_token_unpermute")
    ):
        exp_x, exp_row_idx, exp_counts, _ = torch_npu.npu_moe_init_routing_v2(
            x_all,
            top_idx_all,
            active_num=-1,
            expert_capacity=-1,
            expert_num=num_experts,
            drop_pad_mode=0,
            expert_tokens_num_type=1,
            expert_tokens_num_flag=True,
            quant_mode=-1,
            active_expert_range=[expert_start, expert_end],
            row_idx_type=0,
        )
        h13 = torch_npu.npu_grouped_matmul(
            [exp_x],
            [w13_nz],
            group_list=exp_counts,
            split_item=2,
            group_type=0,
            group_list_type=1,
        )[0]
        h_act = torch_npu.npu_swiglu(h13, dim=-1)
        h_out = torch_npu.npu_grouped_matmul(
            [h_act],
            [w2_nz],
            group_list=exp_counts,
            split_item=2,
            group_type=0,
            group_list_type=1,
        )[0]
        in_range = (top_idx_all >= expert_start) & (top_idx_all < expert_end)
        w_bf16 = top_w_all if top_w_all.dtype == h_out.dtype else top_w_all.to(h_out.dtype)
        w_masked = torch.where(in_range, w_bf16, torch.zeros_like(w_bf16))
        return torch_npu.npu_moe_token_unpermute(h_out, exp_row_idx.clamp(min=0), probs=w_masked)

    # PyTorch fallback for CPU or non-A3 environments (w13_nz is [local_E, H, 2I], w2_nz is [local_E, I, H]).
    out = torch.zeros((num_tokens, hidden_size), dtype=x_all.dtype, device=x_all.device)
    for local_i, global_i in enumerate(range(expert_start, expert_end)):
        tok_mask = top_idx_all == global_i
        if not tok_mask.any():
            continue
        tok_idx, k_idx = torch.where(tok_mask)
        inp = x_all[tok_idx]
        h13 = inp @ w13_nz[local_i]
        gate, up = h13.chunk(2, dim=-1)
        h = F.silu(gate.float()) * up.float()
        y_e = h.to(x_all.dtype) @ w2_nz[local_i]
        w_e = top_w_all[tok_idx, k_idx].to(x_all.dtype).unsqueeze(-1)
        out.index_add_(0, tok_idx, y_e * w_e)
    return out


def quantize_moe_weight_w8a8_nz(
    w_bf16_3d: torch.Tensor, chunk_experts: int = 32
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric per-output-channel int8 quantization on [E, K, N] weights -> (NZ int8, f32 scale, bf16 scale)."""
    num_e = int(w_bf16_3d.shape[0])
    amax = w_bf16_3d.abs().amax(dim=1, keepdim=True).float().clamp(min=1e-8)
    scale_f32 = (amax / 127.0).squeeze(1).contiguous()
    w_i8 = torch.empty(w_bf16_3d.shape, dtype=torch.int8, device=w_bf16_3d.device)
    for start in range(0, num_e, chunk_experts):
        end = min(start + chunk_experts, num_e)
        s = scale_f32[start:end].unsqueeze(1)
        w_i8[start:end] = torch.round(w_bf16_3d[start:end].float() / s).clamp(-128, 127).to(torch.int8)
    w_i8_nz = cast_weight_nz(w_i8)
    return w_i8_nz, scale_f32, scale_f32.to(torch.bfloat16).contiguous()


def moe_w8a8_superfused_forward(
    x_local: torch.Tensor,
    top_idx_local: torch.Tensor,
    top_w_local_bf16: torch.Tensor,
    w13_q_nz: torch.Tensor,
    w13_s_f32: torch.Tensor,
    w2_q_nz: torch.Tensor,
    w2_s_bf16: torch.Tensor,
    num_experts: int,
) -> torch.Tensor:
    """Zero-communication full-expert W8A8 MoE via CANN 9.3 Superfused kernels."""
    if x_local.device.type == "npu":
        num_tok, top_k = top_idx_local.shape
        sorted_x, exp_row_idx, exp_tokens, dyn_scale = torch_npu.npu_moe_init_routing_v2(
            x_local,
            top_idx_local.to(torch.int32),
            active_num=num_tok * top_k,
            expert_capacity=0,
            expert_num=num_experts,
            drop_pad_mode=0,
            expert_tokens_num_type=0,
            expert_tokens_num_flag=True,
            quant_mode=1,
            active_expert_range=[0, num_experts],
            row_idx_type=0,
        )
        act_i8, act_scale, _ = torch_npu.npu_grouped_matmul_swiglu_quant(
            x=sorted_x,
            weight=w13_q_nz,
            group_list=exp_tokens,
            weight_scale=w13_s_f32,
            x_scale=dyn_scale,
        )
        mm2 = torch_npu.npu_grouped_matmul(
            [act_i8],
            [w2_q_nz],
            scale=[w2_s_bf16],
            per_token_scale=[act_scale],
            group_list=exp_tokens,
            split_item=3,
            group_type=0,
            group_list_type=0,
            output_dtype=torch.bfloat16,
        )[0]
        return torch_npu.npu_moe_token_unpermute(mm2, exp_row_idx.clamp(min=0), probs=top_w_local_bf16)

    out = torch.zeros_like(x_local)
    for global_i in range(num_experts):
        tok_mask = top_idx_local == global_i
        if not tok_mask.any():
            continue
        tok_idx, k_idx = torch.where(tok_mask)
        inp = x_local[tok_idx].float()
        w13_e = w13_q_nz[global_i].float() * w13_s_f32[global_i].unsqueeze(0)
        h13 = inp @ w13_e
        gate, up = h13.chunk(2, dim=-1)
        h = F.silu(gate) * up
        w2_e = w2_q_nz[global_i].float() * w2_s_bf16[global_i].float().unsqueeze(0)
        y_e = (h @ w2_e).to(x_local.dtype)
        w_e = top_w_local_bf16[tok_idx, k_idx].to(x_local.dtype).unsqueeze(-1)
        out.index_add_(0, tok_idx, y_e * w_e)
    return out
