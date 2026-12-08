"""Dual-Die Ulysses SP=2 + BF16 EP=2 LingBot-Video DiT implementation for Ascend A3."""
from __future__ import annotations

import gc
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from safetensors import safe_open

from .npu_ops import (
    apply_rope_interleave,
    cast_weight_nz,
    fused_attention_bnsd,
    moe_gating_top_k,
    moe_local_experts_forward,
    rms_norm,
)

try:
    import torch_npu  # type: ignore
except ImportError:
    torch_npu = None  # type: ignore


@dataclass
class BlockWeights:
    """Device tensors for one transformer block."""

    to_qkv_w: torch.Tensor  # [3H, H] bf16 (NZ)
    to_out_w: torch.Tensor  # [H, H] bf16 (NZ)
    to_out_b: Optional[torch.Tensor]  # [H] bf16
    norm_q_w: torch.Tensor  # [D] fp32
    norm_k_w: torch.Tensor  # [D] fp32
    norm1_w: torch.Tensor  # [H] fp32
    norm_post_attn_w: torch.Tensor  # [H] fp32
    norm2_w: torch.Tensor  # [H] fp32
    norm_post_ffn_w: torch.Tensor  # [H] fp32
    router_w: torch.Tensor  # [E, H] fp32
    router_b: torch.Tensor  # [E] fp32
    shared_gate_up_w: torch.Tensor  # [2I, H] bf16 (NZ)
    shared_down_w: torch.Tensor  # [H, I] bf16 (NZ)
    experts_w13: torch.Tensor  # [E_local, H, 2I] bf16 (NZ)
    experts_w2: torch.Tensor  # [E_local, I, H] bf16 (NZ)


class _ShardReader:
    """Reads tensors on demand from safetensors shards, one file handle cached at a time."""

    def __init__(self, transformer_dir: Path) -> None:
        self.transformer_dir = transformer_dir
        index_path = transformer_dir / "diffusion_pytorch_model.safetensors.index.json"
        if index_path.is_file():
            self.weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        else:
            single = "diffusion_pytorch_model.safetensors"
            with safe_open(str(transformer_dir / single), framework="pt", device="cpu") as f:
                self.weight_map = {k: single for k in f.keys()}
        self._handles: dict[str, Any] = {}

    def _handle(self, filename: str) -> Any:
        if filename not in self._handles:
            # Keep at most 2 open shard handles to avoid host memory bloat.
            if len(self._handles) >= 2:
                self._handles.clear()
                gc.collect()
            self._handles[filename] = safe_open(str(self.transformer_dir / filename), framework="pt", device="cpu")
        return self._handles[filename]

    def get(self, key: str) -> torch.Tensor:
        return self._handle(self.weight_map[key]).get_tensor(key)

    def get_slice(self, key: str, start: int, end: int) -> torch.Tensor:
        return self._handle(self.weight_map[key]).get_slice(key)[start:end]

    def close(self) -> None:
        self._handles.clear()
        gc.collect()


class LingBotA3DiT(nn.Module):
    """Dual-Die SP=2 / EP=2 (and 1-Die fallback) LingBot-Video Transformer."""

    def __init__(
        self,
        model_dir: str | Path,
        rank: int,
        world_size: int,
        device: torch.device,
        group: Any = None,
    ) -> None:
        super().__init__()
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self.group = group

        transformer_dir = Path(model_dir) / "transformer"
        cfg = json.loads((transformer_dir / "config.json").read_text(encoding="utf-8"))
        self.patch_size: tuple[int, int, int] = tuple(cfg["patch_size"])
        self.in_channels: int = int(cfg["in_channels"])
        self.out_channels: int = int(cfg["out_channels"])
        self.hidden_size: int = int(cfg["hidden_size"])
        self.num_heads: int = int(cfg["num_attention_heads"])
        self.head_dim: int = self.hidden_size // self.num_heads
        self.depth: int = int(cfg["depth"])
        self.text_dim: int = int(cfg["text_dim"])
        self.freq_dim: int = int(cfg["freq_dim"])
        self.norm_eps: float = float(cfg["norm_eps"])
        self.rope_theta: float = float(cfg["rope_theta"])
        self.axes_dims: tuple[int, int, int] = tuple(cfg["axes_dims"])
        self.num_experts: int = int(cfg["num_experts"])
        self.top_k: int = int(cfg["num_experts_per_tok"])
        self.moe_intermediate_size: int = int(cfg["moe_intermediate_size"])
        self.n_group: int = int(cfg.get("n_group", 4))
        self.topk_group: int = int(cfg.get("topk_group", 2))
        self.routed_scaling_factor: float = float(cfg.get("routed_scaling_factor", 2.5))
        self.qkv_bias: bool = bool(cfg.get("qkv_bias", False))
        self.out_bias: bool = bool(cfg.get("out_bias", True))

        if self.num_experts % world_size != 0 or self.num_heads % world_size != 0:
            raise ValueError(f"world_size={world_size} must divide experts={self.num_experts} and heads={self.num_heads}")
        self.experts_per_rank = self.num_experts // world_size
        self.expert_start = rank * self.experts_per_rank
        self.expert_end = (rank + 1) * self.experts_per_rank
        self.local_heads = self.num_heads // world_size
        self.attn_scale = self.head_dim ** -0.5

        reader = _ShardReader(transformer_dir)
        try:
            self._load_top_level(reader)
            self.blocks, self.stacked_scale_shift_table = self._load_blocks(reader)
        finally:
            reader.close()

        # Pre-allocated request-scoped scratch capacity (contents overwritten/unused across requests).
        self._ws_seq_pad = 0
        self._ws_buffers: dict[str, torch.Tensor] = {}

        if device.type == "npu":
            torch.npu.empty_cache()

    def _load_top_level(self, reader: _ShardReader) -> None:
        h = self.hidden_size
        patch_in = self.in_channels * math.prod(self.patch_size)
        patch_out = self.out_channels * math.prod(self.patch_size)

        self.patch_embedder = nn.Linear(patch_in, h, bias=True)
        self.patch_embedder.weight = nn.Parameter(reader.get("patch_embedder.weight").to(self.device, torch.bfloat16))
        self.patch_embedder.bias = nn.Parameter(reader.get("patch_embedder.bias").to(self.device, torch.bfloat16))

        self.time_proj = Timesteps(self.freq_dim, flip_sin_to_cos=True, downscale_freq_shift=0).to(self.device)
        self.time_embedder = TimestepEmbedding(self.freq_dim, h, act_fn="silu", sample_proj_bias=True)
        self.time_embedder.linear_1.weight = nn.Parameter(reader.get("time_embedder.linear_1.weight").to(self.device, torch.float32))
        self.time_embedder.linear_1.bias = nn.Parameter(reader.get("time_embedder.linear_1.bias").to(self.device, torch.float32))
        self.time_embedder.linear_2.weight = nn.Parameter(reader.get("time_embedder.linear_2.weight").to(self.device, torch.float32))
        self.time_embedder.linear_2.bias = nn.Parameter(reader.get("time_embedder.linear_2.bias").to(self.device, torch.float32))

        self.time_modulation = nn.Sequential(nn.SiLU(), nn.Linear(h, 6 * h))
        self.time_modulation[1].weight = nn.Parameter(reader.get("time_modulation.1.weight").to(self.device, torch.float32))
        self.time_modulation[1].bias = nn.Parameter(reader.get("time_modulation.1.bias").to(self.device, torch.float32))

        self.text_norm_w = reader.get("text_embedder.norm.weight").to(self.device, torch.float32)
        self.text_lin1 = nn.Linear(self.text_dim, h, bias=True)
        self.text_lin1.weight = nn.Parameter(reader.get("text_embedder.linear_1.weight").to(self.device, torch.bfloat16))
        self.text_lin1.bias = nn.Parameter(reader.get("text_embedder.linear_1.bias").to(self.device, torch.bfloat16))
        self.text_lin2 = nn.Linear(h, h, bias=True)
        self.text_lin2.weight = nn.Parameter(reader.get("text_embedder.linear_2.weight").to(self.device, torch.bfloat16))
        self.text_lin2.bias = nn.Parameter(reader.get("text_embedder.linear_2.bias").to(self.device, torch.bfloat16))

        self.norm_out = nn.LayerNorm(h, elementwise_affine=False, eps=self.norm_eps).to(self.device)
        self.norm_out_modulation = nn.Sequential(nn.SiLU(), nn.Linear(h, 2 * h))
        self.norm_out_modulation[1].weight = nn.Parameter(reader.get("norm_out_modulation.1.weight").to(self.device, torch.float32))
        self.norm_out_modulation[1].bias = nn.Parameter(reader.get("norm_out_modulation.1.bias").to(self.device, torch.float32))

        self.proj_out = nn.Linear(h, patch_out, bias=True)
        self.proj_out.weight = nn.Parameter(reader.get("proj_out.weight").to(self.device, torch.bfloat16))
        self.proj_out.bias = nn.Parameter(reader.get("proj_out.bias").to(self.device, torch.bfloat16))

    def _load_blocks(self, reader: _ShardReader) -> tuple[list[BlockWeights], torch.Tensor]:
        blocks: list[BlockWeights] = []
        sst_list: list[torch.Tensor] = []
        e0, e1 = self.expert_start, self.expert_end
        dev = self.device

        for i in range(self.depth):
            p = f"blocks.{i}"
            qw = reader.get(f"{p}.attn.to_q.weight")
            kw = reader.get(f"{p}.attn.to_k.weight")
            vw = reader.get(f"{p}.attn.to_v.weight")
            to_qkv_w = cast_weight_nz(torch.cat((qw, kw, vw), dim=0).to(device=dev, dtype=torch.bfloat16))

            to_out_w = cast_weight_nz(reader.get(f"{p}.attn.to_out.weight").to(device=dev, dtype=torch.bfloat16))
            to_out_b = (
                reader.get(f"{p}.attn.to_out.bias").to(device=dev, dtype=torch.bfloat16)
                if self.out_bias
                else None
            )

            gate_w = reader.get(f"{p}.ffn.shared_experts.gate_proj.weight")
            up_w = reader.get(f"{p}.ffn.shared_experts.up_proj.weight")
            shared_gate_up_w = cast_weight_nz(torch.cat((gate_w, up_w), dim=0).to(device=dev, dtype=torch.bfloat16))
            shared_down_w = cast_weight_nz(reader.get(f"{p}.ffn.shared_experts.down_proj.weight").to(device=dev, dtype=torch.bfloat16))

            w1_loc = reader.get_slice(f"{p}.ffn.experts.w1", e0, e1)  # [E_loc, I, H]
            w3_loc = reader.get_slice(f"{p}.ffn.experts.w3", e0, e1)  # [E_loc, I, H]
            w13_t = torch.cat((w1_loc, w3_loc), dim=1).transpose(-2, -1).contiguous()  # [E_loc, H, 2I]
            experts_w13 = cast_weight_nz(w13_t.to(device=dev, dtype=torch.bfloat16))

            w2_loc = reader.get_slice(f"{p}.ffn.experts.w2", e0, e1)  # [E_loc, H, I]
            experts_w2 = cast_weight_nz(w2_loc.transpose(-2, -1).contiguous().to(device=dev, dtype=torch.bfloat16))

            sst_list.append(reader.get(f"{p}.scale_shift_table").reshape(1, -1).to(device=dev, dtype=torch.float32))

            blocks.append(
                BlockWeights(
                    to_qkv_w=to_qkv_w,
                    to_out_w=to_out_w,
                    to_out_b=to_out_b,
                    norm_q_w=reader.get(f"{p}.attn.norm_q.weight").to(device=dev, dtype=torch.float32),
                    norm_k_w=reader.get(f"{p}.attn.norm_k.weight").to(device=dev, dtype=torch.float32),
                    norm1_w=reader.get(f"{p}.norm1.weight").to(device=dev, dtype=torch.float32),
                    norm_post_attn_w=reader.get(f"{p}.norm_post_attn.weight").to(device=dev, dtype=torch.float32),
                    norm2_w=reader.get(f"{p}.norm2.weight").to(device=dev, dtype=torch.float32),
                    norm_post_ffn_w=reader.get(f"{p}.norm_post_ffn.weight").to(device=dev, dtype=torch.float32),
                    router_w=reader.get(f"{p}.ffn.router.weight").to(device=dev, dtype=torch.float32),
                    router_b=reader.get(f"{p}.ffn.router.e_score_correction_bias").to(device=dev, dtype=torch.float32),
                    shared_gate_up_w=shared_gate_up_w,
                    shared_down_w=shared_down_w,
                    experts_w13=experts_w13,
                    experts_w2=experts_w2,
                )
            )
            if i % 12 == 11:
                gc.collect()

        stacked_sst = torch.cat(sst_list, dim=0).contiguous()  # [48, 6*H] fp32
        return blocks, stacked_sst

    def _ensure_workspaces(self, s_pad: int) -> dict[str, torch.Tensor]:
        if self._ws_seq_pad == s_pad and self._ws_buffers:
            return self._ws_buffers
        s_loc = s_pad // self.world_size
        h = self.hidden_size
        dev = self.device
        ws = self.world_size
        bufs: dict[str, torch.Tensor] = {}
        if ws > 1:
            bufs["recv_qkv"] = torch.empty((ws, 3, s_loc, self.local_heads, self.head_dim), dtype=torch.bfloat16, device=dev)
            bufs["recv_out"] = torch.empty((ws, s_loc, self.local_heads, self.head_dim), dtype=torch.bfloat16, device=dev)
            bufs["ffn_in_all"] = torch.empty((s_pad, h), dtype=torch.bfloat16, device=dev)
            bufs["top_idx_all"] = torch.empty((s_pad, self.top_k), dtype=torch.int32, device=dev)
            bufs["top_w_all"] = torch.empty((s_pad, self.top_k), dtype=torch.bfloat16, device=dev)
            bufs["y_routed_local"] = torch.empty((s_loc, h), dtype=torch.bfloat16, device=dev)
            bufs["proj_all"] = torch.empty((s_pad, self.out_channels * math.prod(self.patch_size)), dtype=torch.bfloat16, device=dev)
        self._ws_seq_pad = s_pad
        self._ws_buffers = bufs
        return bufs

    def clear_workspaces(self) -> None:
        """Zero temporary communication buffers between requests."""
        for buf in self._ws_buffers.values():
            buf.zero_()

    @torch.inference_mode()
    def forward(
        self,
        latents: torch.Tensor,  # [1, 16, T, H, W] fp32
        timestep: torch.Tensor,  # [1]
        prompt_embeds: torch.Tensor,  # [1, L, 2560] bf16
        rope_cos_local: torch.Tensor,  # [1, S_local, 1, 128] fp32
        rope_sin_local: torch.Tensor,  # [1, S_local, 1, 128] fp32
        s_orig: int,
        capture: Optional[dict[str, Any]] = None,
    ) -> torch.Tensor:
        bsz, c_in, T, H, W = latents.shape
        pF, pH, pW = self.patch_size
        gt, gh, gw = T // pF, H // pH, W // pW
        n_video = gt * gh * gw

        # Patchify: (B, C, T, H, W) -> (B, n_video, pF*pH*pW*C)
        patch_tokens = latents.reshape(bsz, c_in, gt, pF, gh, pH, gw, pW)
        patch_tokens = patch_tokens.permute(0, 2, 4, 6, 3, 5, 7, 1).reshape(bsz, n_video, pF * pH * pW * c_in)
        vid_x = self.patch_embedder(patch_tokens.to(torch.bfloat16))

        txt_norm = rms_norm(prompt_embeds, self.text_norm_w, eps=1e-6)
        txt_x = self.text_lin2(F.silu(self.text_lin1(txt_norm)))
        joint = torch.cat((vid_x, txt_x), dim=1)  # [1, s_orig, H] bf16

        pad = (self.world_size - (s_orig % self.world_size)) % self.world_size
        if pad > 0:
            joint = torch.cat((joint, torch.zeros((bsz, pad, self.hidden_size), dtype=joint.dtype, device=self.device)), dim=1)
        s_pad = s_orig + pad
        s_local = s_pad // self.world_size

        x_local = joint[:, self.rank * s_local : (self.rank + 1) * s_local, :].contiguous()
        if capture is not None:
            capture["joint"] = joint.detach().to(torch.bfloat16).cpu()
        has_tail_pad = pad > 0 and self.rank == self.world_size - 1
        ws = self._ensure_workspaces(s_pad)

        # Vectorized step modulation for all 48 layers: temb6 -> [48, 6, H] FP32
        t_proj = self.time_proj(timestep.float())
        t_emb = self.time_embedder(t_proj)  # [1, H] fp32
        temb6 = self.time_modulation(t_emb)  # [1, 6*H] fp32
        all_mods = (temb6 + self.stacked_scale_shift_table).view(self.depth, 6, 1, 1, self.hidden_size)
        shift_msa_all = all_mods[:, 0]
        scale_msa_all = 1.0 + all_mods[:, 1]
        gate_msa_all = all_mods[:, 2].tanh()
        shift_mlp_all = all_mods[:, 3]
        scale_mlp_all = 1.0 + all_mods[:, 4]
        gate_mlp_all = all_mods[:, 5].tanh()

        for i, blk in enumerate(self.blocks):
            # --- Attention block (Ulysses SP=world_size) ---
            attn_in = (rms_norm(x_local, blk.norm1_w, self.norm_eps).float() * scale_msa_all[i] + shift_msa_all[i]).to(torch.bfloat16)
            qkv = F.linear(attn_in, blk.to_qkv_w).view(bsz, s_local, 3, self.num_heads, self.head_dim)
            q, k, v = qkv.unbind(dim=2)
            q = apply_rope_interleave(rms_norm(q, blk.norm_q_w, self.norm_eps), rope_cos_local, rope_sin_local)
            k = apply_rope_interleave(rms_norm(k, blk.norm_k_w, self.norm_eps), rope_cos_local, rope_sin_local)

            if self.world_size > 1:
                send_qkv = (
                    torch.stack((q, k, v), dim=0)
                    .view(3, s_local, self.world_size, self.local_heads, self.head_dim)
                    .permute(2, 0, 1, 3, 4)
                    .contiguous()
                )
                recv_qkv = ws["recv_qkv"]
                dist.all_to_all_single(recv_qkv, send_qkv, group=self.group)
                q_g, k_g, v_g = (
                    recv_qkv.permute(1, 3, 0, 2, 4)
                    .contiguous()
                    .reshape(3, bsz, self.local_heads, s_pad, self.head_dim)
                    .unbind(0)
                )
                attn_g = fused_attention_bnsd(q_g, k_g, v_g, self.attn_scale, valid_seq_len=s_orig)
                send_out = (
                    attn_g.view(self.local_heads, self.world_size, s_local, self.head_dim)
                    .permute(1, 2, 0, 3)
                    .contiguous()
                )
                recv_out = ws["recv_out"]
                dist.all_to_all_single(recv_out, send_out, group=self.group)
                attn_ctx = recv_out.permute(1, 0, 2, 3).reshape(bsz, s_local, self.hidden_size)
            else:
                attn_g = fused_attention_bnsd(
                    q.transpose(1, 2).contiguous(),
                    k.transpose(1, 2).contiguous(),
                    v.transpose(1, 2).contiguous(),
                    self.attn_scale,
                    valid_seq_len=s_orig,
                )
                attn_ctx = attn_g.transpose(1, 2).reshape(bsz, s_local, self.hidden_size)

            attn_out = F.linear(attn_ctx, blk.to_out_w, blk.to_out_b)
            x_local = x_local + (gate_msa_all[i] * rms_norm(attn_out, blk.norm_post_attn_w, self.norm_eps).float()).to(x_local.dtype)

            # --- MoE + Shared Expert block (EP=world_size) ---
            ffn_in = (rms_norm(x_local, blk.norm2_w, self.norm_eps).float() * scale_mlp_all[i] + shift_mlp_all[i]).to(torch.bfloat16)
            ffn_in_2d = ffn_in.squeeze(0)  # [s_local, H]

            shared_h = F.linear(ffn_in_2d, blk.shared_gate_up_w)
            if torch_npu is not None and self.device.type == "npu" and hasattr(torch_npu, "npu_swiglu"):
                shared_act = torch_npu.npu_swiglu(shared_h, dim=-1)
            else:
                g_part, u_part = shared_h.chunk(2, dim=-1)
                shared_act = (F.silu(g_part.float()) * u_part.float()).to(torch.bfloat16)
            shared_out = F.linear(shared_act, blk.shared_down_w)

            router_logits = F.linear(ffn_in_2d.float(), blk.router_w)
            top_w_loc, top_idx_loc = moe_gating_top_k(
                router_logits,
                blk.router_b,
                top_k=self.top_k,
                k_group=self.topk_group,
                group_count=self.n_group,
                routed_scaling_factor=self.routed_scaling_factor,
            )
            top_w_loc_bf16 = top_w_loc.to(torch.bfloat16)

            if self.world_size > 1:
                ffn_in_all = ws["ffn_in_all"]
                top_idx_all = ws["top_idx_all"]
                top_w_all = ws["top_w_all"]
                dist.all_gather_into_tensor(ffn_in_all, ffn_in_2d, group=self.group)
                dist.all_gather_into_tensor(top_idx_all, top_idx_loc, group=self.group)
                dist.all_gather_into_tensor(top_w_all, top_w_loc_bf16, group=self.group)
                y_partial = moe_local_experts_forward(
                    ffn_in_all,
                    top_idx_all,
                    top_w_all,
                    blk.experts_w13,
                    blk.experts_w2,
                    self.expert_start,
                    self.expert_end,
                    self.num_experts,
                )
                y_routed_local = ws["y_routed_local"]
                dist.reduce_scatter_tensor(y_routed_local, y_partial, op=dist.ReduceOp.SUM, group=self.group)
            else:
                y_routed_local = moe_local_experts_forward(
                    ffn_in_2d,
                    top_idx_loc,
                    top_w_loc_bf16,
                    blk.experts_w13,
                    blk.experts_w2,
                    self.expert_start,
                    self.expert_end,
                    self.num_experts,
                )

            ffn_out = (y_routed_local + shared_out).unsqueeze(0)
            if has_tail_pad:
                ffn_out[:, -pad:, :].zero_()
            x_local = x_local + (gate_mlp_all[i] * rms_norm(ffn_out, blk.norm_post_ffn_w, self.norm_eps).float()).to(x_local.dtype)
            if capture is not None:
                capture[i] = x_local.detach().to(torch.bfloat16).cpu()
                capture[f"router{i}"] = (top_idx_loc.detach().cpu(), top_w_loc.detach().cpu())

        # Local output projection -> gather 64-ch patch tokens
        final_mod = self.norm_out_modulation(t_emb).reshape(bsz, 1, -1)
        shift_out, scale_out = final_mod.chunk(2, dim=-1)
        final_h = self.norm_out(x_local.float()) * (1.0 + scale_out) + shift_out
        proj_local = self.proj_out(final_h.to(torch.bfloat16))  # [1, s_local, 64]

        if self.world_size > 1:
            proj_all = ws["proj_all"]
            dist.all_gather_into_tensor(proj_all, proj_local.squeeze(0), group=self.group)
            x_vid = proj_all[:n_video].unsqueeze(0)
        else:
            x_vid = proj_local[:, :n_video]

        # Unpatchify to [1, 16, T, H, W] FP32
        c_out = self.out_channels
        out = x_vid.reshape(bsz, gt, gh, gw, pF, pH, pW, c_out)
        out = out.permute(0, 7, 1, 4, 2, 5, 3, 6).reshape(bsz, c_out, T, H, W).float()
        return out
