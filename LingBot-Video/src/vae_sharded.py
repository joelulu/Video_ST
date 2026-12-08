"""Dual-Die width-sharded Wan 3D VAE with exact halo exchange and local BT.601 YUV420p conversion."""
from __future__ import annotations

import gc
import os
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKLWan


def _exchange_width_halo(x: torch.Tensor, rank: int, group: Any) -> torch.Tensor:
    """Exchange 1-pixel width boundary halo between Rank 0 (left half) and Rank 1 (right half)."""
    if rank == 0:
        send_slice = x[..., -1:].contiguous()
        recv_halo = torch.empty_like(send_slice)
        reqs = dist.batch_isend_irecv(
            [
                dist.P2POp(dist.isend, send_slice, 1, group=group),
                dist.P2POp(dist.irecv, recv_halo, 1, group=group),
            ]
        )
        for req in reqs:
            req.wait()
        zero_left = torch.zeros_like(send_slice)
        return torch.cat((zero_left, x, recv_halo), dim=-1)

    send_slice = x[..., :1].contiguous()
    recv_halo = torch.empty_like(send_slice)
    reqs = dist.batch_isend_irecv(
        [
            dist.P2POp(dist.isend, send_slice, 0, group=group),
            dist.P2POp(dist.irecv, recv_halo, 0, group=group),
        ]
    )
    for req in reqs:
        req.wait()
    zero_right = torch.zeros_like(send_slice)
    return torch.cat((recv_halo, x, zero_right), dim=-1)


def _patch_vae_for_width_sharding(decoder: nn.Module, rank: int, world_size: int, group: Any) -> None:
    """Monkey-patch decoder modules in-memory for exact width-sharded execution."""
    if world_size != 2:
        return

    for mod in decoder.modules():
        cls_name = mod.__class__.__name__
        if cls_name == "WanCausalConv3d" and mod._padding[0] == 1 and mod._padding[1] == 1:
            base_pad = tuple(mod._padding)

            def sharded_causal_conv3d_forward(
                self_mod,
                x: torch.Tensor,
                cache_x: torch.Tensor | None = None,
                _base_pad=base_pad,
            ) -> torch.Tensor:
                pad_t = _base_pad[4]
                if cache_x is not None and pad_t > 0:
                    cache_x = cache_x.to(x.device)
                    x = torch.cat((cache_x, x), dim=2)
                    pad_t -= cache_x.shape[2]
                ht_pad = (0, 0, _base_pad[2], _base_pad[3], pad_t, _base_pad[5])
                if any(ht_pad):
                    x = F.pad(x, ht_pad)
                x = _exchange_width_halo(x, rank, group)
                return nn.Conv3d.forward(self_mod, x)

            mod.forward = types.MethodType(sharded_causal_conv3d_forward, mod)

        elif cls_name == "Conv2d" and mod.kernel_size == (3, 3) and mod.padding == (1, 1):

            def sharded_conv2d_forward(self_mod, x: torch.Tensor) -> torch.Tensor:
                x = _exchange_width_halo(x, rank, group)
                return F.conv2d(
                    x,
                    self_mod.weight,
                    self_mod.bias,
                    stride=self_mod.stride,
                    padding=(self_mod.padding[0], 0),
                    dilation=self_mod.dilation,
                    groups=self_mod.groups,
                )

            mod.forward = types.MethodType(sharded_conv2d_forward, mod)

        elif cls_name == "WanAttentionBlock":
            orig_forward = mod.forward

            def sharded_attn_forward(self_mod, x: torch.Tensor, _orig=orig_forward) -> torch.Tensor:
                w_local = x.shape[-1]
                gather_list = [torch.empty_like(x) for _ in range(2)]
                dist.all_gather(gather_list, x.contiguous(), group=group)
                x_full = torch.cat(gather_list, dim=-1)
                out_full = _orig(x_full)
                return out_full[..., rank * w_local : (rank + 1) * w_local].contiguous()

            mod.forward = types.MethodType(sharded_attn_forward, mod)


class ShardedWanVAE:
    """Decoder-only Wan 3D VAE with dual-Die width sharding and on-NPU BT.601 YUV420p output."""

    def __init__(self, model_dir: str | Path, rank: int, world_size: int, device: torch.device, group: Any = None) -> None:
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self.group = group

        dtype_name = os.environ.get("LINGBOT_VAE_DTYPE", "bf16").lower()
        self.vae_dtype = torch.float32 if dtype_name in ("fp32", "float32") else torch.bfloat16

        vae = AutoencoderKLWan.from_pretrained(
            str(Path(model_dir)),
            subfolder="vae",
            torch_dtype=self.vae_dtype,
            local_files_only=True,
        )
        # Drop unused encoder weights to keep HBM well under budget.
        if hasattr(vae, "encoder"):
            del vae.encoder
        if hasattr(vae, "quant_conv"):
            del vae.quant_conv
        gc.collect()

        self.vae = vae.eval().to(device)
        mean = torch.tensor(self.vae.config.latents_mean, device=device, dtype=torch.float32).view(1, -1, 1, 1, 1)
        std = torch.tensor(self.vae.config.latents_std, device=device, dtype=torch.float32).view(1, -1, 1, 1, 1)
        self.latents_mean = mean
        self.latents_std = std

        if world_size == 2:
            _patch_vae_for_width_sharding(self.vae.decoder, rank, world_size, group)
        if device.type == "npu":
            torch.npu.empty_cache()

    @torch.inference_mode()
    def decode_to_yuv420p_cpu(
        self,
        latents_fp32: torch.Tensor,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Decode latents to BT.601 limited-range uint8 (Y, U, V) NumPy arrays on Rank 0."""
        z = latents_fp32.float() * self.latents_std + self.latents_mean
        w_full = z.shape[-1]
        if self.world_size == 2:
            w_local = w_full // 2
            z = z[..., self.rank * w_local : (self.rank + 1) * w_local].contiguous()

        z = z.to(dtype=self.vae_dtype)
        try:
            self.vae.clear_cache()
            num_frames = z.shape[2]
            x = self.vae.post_quant_conv(z)
            out_chunks = []
            for i in range(num_frames):
                self.vae._conv_idx = [0]
                out_i = self.vae.decoder(
                    x[:, :, i : i + 1, :, :],
                    feat_cache=self.vae._feat_map,
                    feat_idx=self.vae._conv_idx,
                    first_chunk=(i == 0),
                )
                out_chunks.append(out_i)
            rgb = torch.cat(out_chunks, dim=2)  # [1, 3, 121, H, W_local]
        finally:
            self.vae.clear_cache()

        # On-NPU BT.601 limited-range YUV420p conversion (shrinks Rank1->Rank0 payload 4x vs float32 RGB).
        rgb_255 = ((rgb.squeeze(0).float().clamp(-1.0, 1.0) + 1.0) * 127.5)  # [3, T, H, W_local]
        r, g, b = rgb_255[0], rgb_255[1], rgb_255[2]
        y_loc = (0.256788 * r + 0.504129 * g + 0.097906 * b + 16.0).round().clamp(16.0, 235.0).to(torch.uint8).contiguous()

        # Chroma 4:2:0 box-average downsampling: [3, T, H//2, W_local//2]
        rgb_sub = F.avg_pool2d(rgb_255.permute(1, 0, 2, 3), kernel_size=2, stride=2)  # [T, 3, H/2, W_loc/2]
        r2, g2, b2 = rgb_sub[:, 0], rgb_sub[:, 1], rgb_sub[:, 2]
        u_loc = (-0.148223 * r2 - 0.290993 * g2 + 0.439216 * b2 + 128.0).round().clamp(16.0, 240.0).to(torch.uint8).contiguous()
        v_loc = (0.439216 * r2 - 0.367788 * g2 - 0.071427 * b2 + 128.0).round().clamp(16.0, 240.0).to(torch.uint8).contiguous()

        if self.world_size == 1:
            return y_loc.cpu().numpy(), u_loc.cpu().numpy(), v_loc.cpu().numpy()

        if self.rank == 0:
            y_r = torch.empty_like(y_loc)
            u_r = torch.empty_like(u_loc)
            v_r = torch.empty_like(v_loc)
            reqs = dist.batch_isend_irecv(
                [
                    dist.P2POp(dist.irecv, y_r, 1, group=self.group),
                    dist.P2POp(dist.irecv, u_r, 1, group=self.group),
                    dist.P2POp(dist.irecv, v_r, 1, group=self.group),
                ]
            )
            for req in reqs:
                req.wait()
            y_full = torch.cat((y_loc, y_r), dim=-1).contiguous()
            u_full = torch.cat((u_loc, u_r), dim=-1).contiguous()
            v_full = torch.cat((v_loc, v_r), dim=-1).contiguous()
            return y_full.cpu().numpy(), u_full.cpu().numpy(), v_full.cpu().numpy()

        reqs = dist.batch_isend_irecv(
            [
                dist.P2POp(dist.isend, y_loc, 0, group=self.group),
                dist.P2POp(dist.isend, u_loc, 0, group=self.group),
                dist.P2POp(dist.isend, v_loc, 0, group=self.group),
            ]
        )
        for req in reqs:
            req.wait()
        return None
