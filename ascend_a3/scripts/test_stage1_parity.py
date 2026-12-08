#!/usr/bin/env python3
"""Stage 1 incremental unit & numerical parity verification across dual-Die SIO (HCCL)."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "LingBot-Video"))

from src.npu_ops import (  # noqa: E402
    apply_rope_interleave,
    build_real_3d_rope,
    cast_weight_nz,
    fused_attention,
    init_npu_runtime,
    moe_gating_top_k,
    moe_local_experts_forward,
)
from src.text_encoder import PROMPT_TEMPLATE, PrunedQwen3VLTextEncoder, TOKEN_LENGTH, extract_lingbot_caption  # noqa: E402
from src.vae_sharded import ShardedWanVAE  # noqa: E402


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item())


def test_rope_and_attention(rank: int, device: torch.device) -> None:
    if rank == 0:
        print("\n=== [1/4] Testing Real 3D RoPE & Attention Padding Mask ===")
    text_len, gt, gh, gw = 177, 4, 6, 8  # odd text_len -> S_orig is odd!
    cos, sin, s_orig = build_real_3d_rope(text_len, gt, gh, gw, device=device, pad_to_multiple=2)
    s_pad = cos.shape[1]
    assert s_orig == text_len + gt * gh * gw
    assert s_pad == s_orig + 1

    # Compare vs complex64 RoPE math on CPU
    if rank == 0:
        torch.manual_seed(0)
        x = torch.randn((1, s_orig, 16, 128), device=device, dtype=torch.bfloat16)
        out_real = apply_rope_interleave(x, cos[:, :s_orig], sin[:, :s_orig])

        # Reference complex64 formula
        x_f = x.float().cpu()
        axes_dims = (32, 48, 48)
        tt = torch.arange(gt, dtype=torch.int64) + (text_len + 1)
        hh = torch.arange(gh, dtype=torch.int64)
        ww = torch.arange(gw, dtype=torch.int64)
        vid_pos = torch.stack(torch.meshgrid(tt, hh, ww, indexing="ij"), dim=-1).flatten(0, 2)
        text_t = torch.arange(text_len, dtype=torch.int64) + 1
        pos_ids = torch.cat((vid_pos, torch.stack((text_t, torch.zeros_like(text_t), torch.zeros_like(text_t)), dim=-1)), dim=0)
        freqs_parts = []
        for i, d in enumerate(axes_dims):
            inv = 1.0 / (256.0 ** (torch.arange(0, d, 2, dtype=torch.float64) / d))
            ang = torch.outer(pos_ids[:, i].double(), inv).float()
            freqs_parts.append(torch.polar(torch.ones_like(ang), ang))
        freqs_cis = torch.cat(freqs_parts, dim=-1)
        x_c = torch.view_as_complex(x_f.reshape(*x_f.shape[:-1], -1, 2))
        ref_out = torch.view_as_real(x_c * freqs_cis.unsqueeze(0).unsqueeze(2)).flatten(3).to(torch.bfloat16)

        diff_rope = (out_real.cpu().float() - ref_out.float()).abs().max().item()
        cos_rope = _cos_sim(out_real.cpu(), ref_out)
        print(f"RoPE parity: max_abs_diff={diff_rope:.6e}, cos_sim={cos_rope:.6f}")
        assert cos_rope > 0.9999 and diff_rope < 5e-2, f"RoPE mismatch: {diff_rope}"

        # Attention mask parity with odd S_orig (1 padded trailing token)
        q = torch.randn((1, s_pad, 8, 128), device=device, dtype=torch.bfloat16)
        k = torch.randn((1, s_pad, 8, 128), device=device, dtype=torch.bfloat16)
        v = torch.randn((1, s_pad, 8, 128), device=device, dtype=torch.bfloat16)
        # Put huge poison value in padded token key/value to prove mask blocks it 100%!
        k[:, s_orig:, :, :] = 50.0
        v[:, s_orig:, :, :] = 1000.0
        scale = 128 ** -0.5
        out_npu = fused_attention(q, k, v, scale, valid_seq_len=s_orig)[:, :s_orig]
        ref_sdpa = F.scaled_dot_product_attention(
            q[:, :s_orig].float().transpose(1, 2),
            k[:, :s_orig].float().transpose(1, 2),
            v[:, :s_orig].float().transpose(1, 2),
            scale=scale,
        ).transpose(1, 2)
        diff_attn = (out_npu.float() - ref_sdpa).abs().max().item()
        cos_attn = _cos_sim(out_npu, ref_sdpa)
        print(f"Attention padded-mask parity: max_abs_diff={diff_attn:.6e}, cos_sim={cos_attn:.6f}")
        assert cos_attn > 0.9999 and diff_attn < 5e-2, f"Attention mask failed: {diff_attn}"
    dist.barrier()


def test_moe_ep2(rank: int, world_size: int, device: torch.device) -> None:
    if rank == 0:
        print("\n=== [2/4] Testing Dual-Die BF16 EP=2 MoE Parity (FRACTAL_NZ + Router) ===")
    torch.manual_seed(123)
    s_pad, s_loc = 512, 256
    h, i_dim, num_exp, top_k = 2048, 768, 128, 8
    exp_per_rank = num_exp // world_size
    e0, e1 = rank * exp_per_rank, (rank + 1) * exp_per_rank

    x_full = torch.randn((s_pad, h), dtype=torch.bfloat16, device=device) * 0.5
    router_w = torch.randn((num_exp, h), dtype=torch.float32, device=device) * 0.05
    router_b = torch.randn((num_exp,), dtype=torch.float32, device=device) * 0.02
    w1_full = torch.randn((num_exp, i_dim, h), dtype=torch.bfloat16, device=device) * 0.02
    w3_full = torch.randn((num_exp, i_dim, h), dtype=torch.bfloat16, device=device) * 0.02
    w2_full = torch.randn((num_exp, h, i_dim), dtype=torch.bfloat16, device=device) * 0.02

    w13_loc = torch.cat((w1_full[e0:e1], w3_full[e0:e1]), dim=1).transpose(-2, -1).contiguous()
    w13_nz = cast_weight_nz(w13_loc)
    w2_nz = cast_weight_nz(w2_full[e0:e1].transpose(-2, -1).contiguous())

    x_loc = x_full[rank * s_loc : (rank + 1) * s_loc].contiguous()
    logits_loc = F.linear(x_loc.float(), router_w)
    top_w_loc, top_idx_loc = moe_gating_top_k(logits_loc, router_b, top_k=top_k, k_group=2, group_count=4, routed_scaling_factor=2.5)

    ffn_all = torch.empty_like(x_full)
    idx_all = torch.empty((s_pad, top_k), dtype=torch.int32, device=device)
    w_all = torch.empty((s_pad, top_k), dtype=torch.bfloat16, device=device)
    dist.all_gather_into_tensor(ffn_all, x_loc)
    dist.all_gather_into_tensor(idx_all, top_idx_loc)
    dist.all_gather_into_tensor(w_all, top_w_loc.to(torch.bfloat16))

    y_partial = moe_local_experts_forward(ffn_all, idx_all, w_all, w13_nz, w2_nz, e0, e1, num_experts=num_exp)
    y_loc = torch.empty((s_loc, h), dtype=torch.bfloat16, device=device)
    dist.reduce_scatter_tensor(y_loc, y_partial, op=dist.ReduceOp.SUM)

    y_gathered = torch.empty((s_pad, h), dtype=torch.bfloat16, device=device)
    dist.all_gather_into_tensor(y_gathered, y_loc)

    if rank == 0:
        # Reference exact PyTorch MoE (matching LingBotVideoSparseMoeBlock)
        ref_out = torch.zeros((s_pad, h), dtype=torch.float32, device=device)
        for e in range(num_exp):
            mask = idx_all == e
            if not mask.any():
                continue
            t_idx, k_idx = torch.where(mask)
            inp = x_full[t_idx]
            h_e = F.silu(inp @ w1_full[e].T) * (inp @ w3_full[e].T)
            y_e = h_e @ w2_full[e].T
            ref_out.index_add_(0, t_idx, y_e.float() * w_all[t_idx, k_idx].float().unsqueeze(-1))

        diff = (y_gathered.float() - ref_out).abs().max().item()
        cos_sim = _cos_sim(y_gathered, ref_out)
        print(f"MoE EP=2 parity (vs exact ref): max_abs_diff={diff:.6e}, cos_sim={cos_sim:.6f}")
        assert cos_sim > 0.9995 and diff < 5e-2, f"MoE EP=2 parity failed: diff={diff}, cos={cos_sim}"
    dist.barrier()


def test_text_encoder(rank: int, device: torch.device, model_dir: Path) -> None:
    if rank == 0:
        print("\n=== [3/4] Testing Rank-0 Pruned Qwen3-VL Text Encoder Parity ===")
    te = PrunedQwen3VLTextEncoder(model_dir, rank, device)
    prompt_path = Path("/data/mllm_test/joe/smoke_test/prompts/example_1/prompt.json")
    raw_prompt = prompt_path.read_text(encoding="utf-8")
    embeds = te.encode_and_broadcast(raw_prompt, world_size=dist.get_world_size())

    if rank == 0:
        from transformers import Qwen3VLForConditionalGeneration

        full = Qwen3VLForConditionalGeneration.from_pretrained(
            str(model_dir / "text_encoder"), torch_dtype=torch.bfloat16, local_files_only=True
        ).eval().to(device)
        caption = extract_lingbot_caption(raw_prompt)
        inp = te.processor(
            text=[PROMPT_TEMPLATE.format(caption)],
            images=None,
            videos=None,
            do_resize=False,
            truncation=True,
            max_length=TOKEN_LENGTH,
            padding="longest",
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            out = full(**inp, output_hidden_states=True)
            ref_h = out.hidden_states[-1][:, te._crop_start :]
            mask = inp["attention_mask"][:, te._crop_start :]
            ref_h = ref_h[:, : int(mask[0].sum().item())]
        assert embeds.shape == ref_h.shape, f"Shape mismatch: {embeds.shape} vs {ref_h.shape}"
        diff = (embeds.float() - ref_h.float()).abs().max().item()
        print(f"TextEncoder parity: shape={tuple(embeds.shape)}, max_abs_diff={diff:.6e}")
        assert diff == 0.0, f"TextEncoder pruned output differed: {diff}"
        del full
    del te
    if device.type == "npu":
        torch.npu.empty_cache()
    dist.barrier()


def test_vae_sharded(rank: int, world_size: int, device: torch.device, model_dir: Path) -> None:
    if rank == 0:
        print("\n=== [4/4] Testing Dual-Die Width-Sharded Wan 3D VAE Parity ===")
    vae_dtype = os.environ.get("LINGBOT_VAE_DTYPE", "bf16")
    sharded = ShardedWanVAE(model_dir, rank, world_size, device)

    torch.manual_seed(77)
    # 5 latent frames -> 17 video frames, full spatial 60x104 -> 480x832
    lat = torch.randn((1, 16, 5, 60, 104), device=device, dtype=torch.float32) * 0.5
    dist.broadcast(lat, src=0)
    yuv = sharded.decode_to_yuv420p_cpu(lat)

    # Also decode raw RGB on both ranks to verify pixel-level seam-free parity vs FP32 unsharded reference
    z = (lat * sharded.latents_std + sharded.latents_mean)[..., rank * 52 : (rank + 1) * 52].to(sharded.vae_dtype)
    with torch.inference_mode():
        sharded.vae.clear_cache()
        x = sharded.vae.post_quant_conv(z)
        chunks = []
        for i in range(5):
            sharded.vae._conv_idx = [0]
            chunks.append(sharded.vae.decoder(x[:, :, i : i + 1], feat_cache=sharded.vae._feat_map, feat_idx=sharded.vae._conv_idx, first_chunk=(i == 0)))
        rgb_loc = torch.cat(chunks, dim=2).clamp(-1.0, 1.0)
        gather_rgb = [torch.empty_like(rgb_loc) for _ in range(world_size)]
        dist.all_gather(gather_rgb, rgb_loc.contiguous())
        rgb_sharded = torch.cat(gather_rgb, dim=-1).float().cpu()

    del sharded
    if device.type == "npu":
        torch.npu.empty_cache()

    if rank == 0:
        assert yuv is not None
        print(f"YUV420p shapes: Y={yuv[0].shape}, U={yuv[1].shape}, V={yuv[2].shape}")
        from diffusers import AutoencoderKLWan

        ref_vae = AutoencoderKLWan.from_pretrained(str(model_dir), subfolder="vae", torch_dtype=torch.float32, local_files_only=True).eval().to(device)
        with torch.inference_mode():
            mean = torch.tensor(ref_vae.config.latents_mean, device=device, dtype=torch.float32).view(1, -1, 1, 1, 1)
            std = torch.tensor(ref_vae.config.latents_std, device=device, dtype=torch.float32).view(1, -1, 1, 1, 1)
            rgb_ref = ref_vae.decode(lat * std + mean).sample.float().cpu()
        del ref_vae
        mse = ((rgb_sharded - rgb_ref) ** 2).mean().item()
        psnr = 10.0 * math.log10(4.0 / max(mse, 1e-12))
        max_diff = (rgb_sharded - rgb_ref).abs().max().item()
        seam_diff = (rgb_sharded[..., 415] - rgb_sharded[..., 416]).abs().mean().item()
        seam_ref = (rgb_ref[..., 415] - rgb_ref[..., 416]).abs().mean().item()
        print(
            f"VAE ({vae_dtype}) sharded vs FP32 unsharded: PSNR={psnr:.2f} dB, max_abs_diff={max_diff:.5f}, "
            f"seam_grad={seam_diff:.5f} (ref={seam_ref:.5f})"
        )
        assert psnr > 40.0, f"Sharded VAE PSNR too low: {psnr:.2f} dB"
    dist.barrier()


def main() -> int:
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    device = init_npu_runtime(local_rank)
    dist.init_process_group(backend="hccl", rank=rank, world_size=world_size)
    model_dir = Path("/data/mllm_test/lingbot-video-moe-dmd-30b-a3b")

    test_rope_and_attention(rank, device)
    test_moe_ep2(rank, world_size, device)
    test_text_encoder(rank, device, model_dir)
    test_vae_sharded(rank, world_size, device, model_dir)

    dist.barrier()
    if rank == 0:
        print("\nALL_STAGE1_UNIT_PARITY_TESTS_PASSED")
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
