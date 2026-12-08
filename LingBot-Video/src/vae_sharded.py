"""Dual-Die width-sharded Wan 3D VAE with exact halo exchange and local BT.601 YUV420p conversion."""
from __future__ import annotations

import gc
import io
import os
import queue
import threading
import types
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKLWan

try:
    import torch_npu  # type: ignore
except ImportError:
    torch_npu = None  # type: ignore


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


def _patch_vae_fast_ops(decoder: nn.Module, vae_dtype: torch.dtype, device: torch.device) -> None:
    """Replace WanUpsample FP32 wrapper and unfused WanRMS_norm with native CANN npu_rms_norm."""
    if device.type != "npu" or torch_npu is None or vae_dtype == torch.float32:
        return
    from diffusers.models.autoencoders.autoencoder_kl_wan import WanRMS_norm, WanUpsample

    for mod in decoder.modules():
        if isinstance(mod, WanUpsample):
            mod.forward = types.MethodType(lambda self_u, x: nn.Upsample.forward(self_u, x), mod)
        elif isinstance(mod, WanRMS_norm):
            has_b = isinstance(mod.bias, torch.Tensor)
            mod._g_1d = mod.gamma.data.reshape(-1).to(device=device, dtype=vae_dtype).contiguous()
            mod._b_t = mod.bias.data.to(device=device, dtype=vae_dtype) if has_b else None

            def _fast_wan_rmsnorm(self_r, x: torch.Tensor) -> torch.Tensor:
                if self_r._g_1d.device != x.device or self_r._g_1d.dtype != x.dtype:
                    self_r._g_1d = self_r.gamma.data.reshape(-1).to(device=x.device, dtype=x.dtype).contiguous()
                    if self_r._b_t is not None:
                        self_r._b_t = self_r.bias.data.to(device=x.device, dtype=x.dtype)
                if self_r.channel_first:
                    if x.ndim == 5:
                        x_cl = x.permute(0, 2, 3, 4, 1).contiguous()
                        y_cl, _ = torch_npu.npu_rms_norm(x_cl, self_r._g_1d, epsilon=1e-12)
                        y = y_cl.permute(0, 4, 1, 2, 3).contiguous()
                        return y + self_r._b_t if self_r._b_t is not None else y
                    if x.ndim == 4:
                        x_cl = x.permute(0, 2, 3, 1).contiguous()
                        y_cl, _ = torch_npu.npu_rms_norm(x_cl, self_r._g_1d, epsilon=1e-12)
                        y = y_cl.permute(0, 3, 1, 2).contiguous()
                        return y + self_r._b_t if self_r._b_t is not None else y
                y, _ = torch_npu.npu_rms_norm(x.contiguous(), self_r._g_1d, epsilon=1e-12)
                return y + self_r._b_t if self_r._b_t is not None else y

            mod.forward = types.MethodType(_fast_wan_rmsnorm, mod)


def _rgb_chunk_to_yuv420p(rgb_chunk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert [1, 3, t_i, H, W_local] VAE RGB output [-1, 1] into BT.601 uint8 Y/U/V planes."""
    rgb_255 = (rgb_chunk.squeeze(0).float().clamp(-1.0, 1.0) + 1.0) * 127.5  # [3, t_i, H, W_loc]
    r, g, b = rgb_255[0], rgb_255[1], rgb_255[2]
    y_loc = (0.256788 * r + 0.504129 * g + 0.097906 * b + 16.0).round().clamp(16.0, 235.0).to(torch.uint8).contiguous()

    rgb_sub = F.avg_pool2d(rgb_255.permute(1, 0, 2, 3), kernel_size=2, stride=2)  # [t_i, 3, H/2, W_loc/2]
    r2, g2, b2 = rgb_sub[:, 0], rgb_sub[:, 1], rgb_sub[:, 2]
    u_loc = (
        (-0.148223 * r2 - 0.290993 * g2 + 0.439216 * b2 + 128.0)
        .round()
        .clamp(16.0, 240.0)
        .to(torch.uint8)
        .contiguous()
    )
    v_loc = (
        (0.439216 * r2 - 0.367788 * g2 - 0.071427 * b2 + 128.0)
        .round()
        .clamp(16.0, 240.0)
        .to(torch.uint8)
        .contiguous()
    )
    return y_loc, u_loc, v_loc


class ShardedWanVAE:
    """Decoder-only Wan 3D VAE with dual-Die width sharding and on-NPU BT.601 YUV420p output."""

    def __init__(self, model_dir: str | Path, rank: int, world_size: int, device: torch.device, group: Any = None) -> None:
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self.group = group

        dtype_name = os.environ.get("LINGBOT_VAE_DTYPE", "bf16").lower()
        if dtype_name in ("fp32", "float32"):
            self.vae_dtype = torch.float32
        elif dtype_name in ("fp16", "float16"):
            self.vae_dtype = torch.float16
        else:
            self.vae_dtype = torch.bfloat16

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

        if os.environ.get("LINGBOT_VAE_FAST_OPS", "1").lower() in {"1", "true", "yes"}:
            _patch_vae_fast_ops(self.vae.decoder, self.vae_dtype, device)
        if world_size == 2:
            _patch_vae_for_width_sharding(self.vae.decoder, rank, world_size, group)

        self._pinned_ring_shape: tuple[int, int] | None = None
        self._pinned_ring: tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]] | None = None
        self._copy_stream = torch.npu.Stream() if (device.type == "npu" and hasattr(torch, "npu")) else None

        if device.type == "npu":
            torch.npu.empty_cache()

    def _gather_yuv_chunk(
        self, y_loc: torch.Tensor, u_loc: torch.Tensor, v_loc: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if self.world_size == 1:
            return y_loc, u_loc, v_loc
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
            return (
                torch.cat((y_loc, y_r), dim=-1).contiguous(),
                torch.cat((u_loc, u_r), dim=-1).contiguous(),
                torch.cat((v_loc, v_r), dim=-1).contiguous(),
            )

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

    def _ensure_pinned_ring(
        self, h: int, w: int, num_slots: int = 4, max_chunk_frames: int = 4
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        shape = (h, w)
        if self._pinned_ring_shape == shape and self._pinned_ring is not None:
            return self._pinned_ring
        pin = self.device.type == "npu"
        y_ring = [torch.zeros((max_chunk_frames, h, w), dtype=torch.uint8, pin_memory=pin) for _ in range(num_slots)]
        u_ring = [
            torch.zeros((max_chunk_frames, h // 2, w // 2), dtype=torch.uint8, pin_memory=pin)
            for _ in range(num_slots)
        ]
        v_ring = [
            torch.zeros((max_chunk_frames, h // 2, w // 2), dtype=torch.uint8, pin_memory=pin)
            for _ in range(num_slots)
        ]
        self._pinned_ring_shape = shape
        self._pinned_ring = (y_ring, u_ring, v_ring)
        return self._pinned_ring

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

        y_loc, u_loc, v_loc = _rgb_chunk_to_yuv420p(rgb)
        full = self._gather_yuv_chunk(y_loc, u_loc, v_loc)
        if full is None:
            return None
        return full[0].cpu().numpy(), full[1].cpu().numpy(), full[2].cpu().numpy()

    @torch.inference_mode()
    def decode_and_encode_mp4(
        self,
        latents_fp32: torch.Tensor,
        fps: int = 24,
    ) -> tuple[bytes | None, float]:
        """Overlap per-chunk VAE decode with async D2H pinned ring and PyAV libx264 encode on Rank 0."""
        import time

        preset = os.environ.get("LINGBOT_MP4_PRESET", "ultrafast")
        crf = os.environ.get("LINGBOT_MP4_CRF", "18")
        threads = int(os.environ.get("LINGBOT_MP4_THREADS", "16"))

        z = latents_fp32.float() * self.latents_std + self.latents_mean
        w_full = z.shape[-1]
        if self.world_size == 2:
            w_local = w_full // 2
            z = z[..., self.rank * w_local : (self.rank + 1) * w_local].contiguous()
        z = z.to(dtype=self.vae_dtype)

        num_chunks = z.shape[2]
        full_h = int(latents_fp32.shape[3]) * 8
        full_w = int(latents_fp32.shape[4]) * 8
        num_slots = 4

        is_rank0 = self.rank == 0
        y_ring: list[torch.Tensor] = []
        u_ring: list[torch.Tensor] = []
        v_ring: list[torch.Tensor] = []
        work_q: queue.Queue[tuple[int, int] | None] = queue.Queue(maxsize=num_slots + 1)
        free_q: queue.Queue[int] = queue.Queue(maxsize=num_slots)
        enc_err: list[BaseException | None] = [None]
        mp4_holder: list[bytes | None] = [None]
        enc_thread: threading.Thread | None = None

        if is_rank0:
            y_ring, u_ring, v_ring = self._ensure_pinned_ring(full_h, full_w, num_slots=num_slots, max_chunk_frames=4)
            for s in range(num_slots):
                free_q.put(s)

            def _encode_worker() -> None:
                buf = io.BytesIO()
                pts = 0
                try:
                    with av.open(buf, mode="w", format="mp4") as container:
                        stream = container.add_stream("libx264", rate=Fraction(int(fps), 1))
                        stream.width = full_w
                        stream.height = full_h
                        stream.pix_fmt = "yuv420p"
                        stream.options = {"preset": preset, "crf": crf, "threads": str(threads)}
                        frame = av.VideoFrame(full_w, full_h, "yuv420p")
                        while True:
                            item = work_q.get()
                            if item is None:
                                break
                            slot_idx, t_frames = item
                            try:
                                y_np = y_ring[slot_idx][:t_frames].numpy()
                                u_np = u_ring[slot_idx][:t_frames].numpy()
                                v_np = v_ring[slot_idx][:t_frames].numpy()
                                for k in range(t_frames):
                                    frame.planes[0].update(y_np[k])
                                    frame.planes[1].update(u_np[k])
                                    frame.planes[2].update(v_np[k])
                                    frame.pts = pts
                                    pts += 1
                                    for packet in stream.encode(frame):
                                        container.mux(packet)
                            finally:
                                free_q.put(slot_idx)
                        for packet in stream.encode(None):
                            container.mux(packet)
                    data = buf.getvalue()
                    if len(data) < 12 or data[4:8] != b"ftyp":
                        raise RuntimeError(f"Encoded MP4 header missing ftyp box (len={len(data)}).")
                    mp4_holder[0] = data
                except BaseException as exc:
                    enc_err[0] = exc

            enc_thread = threading.Thread(target=_encode_worker, name="lingbot_pyav_enc", daemon=True)
            enc_thread.start()

        pending: tuple[int, int, Any] | None = None
        copy_stream = self._copy_stream
        t_flush = 0.0
        try:
            self.vae.clear_cache()
            x = self.vae.post_quant_conv(z)
            for i in range(num_chunks):
                self.vae._conv_idx = [0]
                out_i = self.vae.decoder(
                    x[:, :, i : i + 1, :, :],
                    feat_cache=self.vae._feat_map,
                    feat_idx=self.vae._conv_idx,
                    first_chunk=(i == 0),
                )
                y_loc, u_loc, v_loc = _rgb_chunk_to_yuv420p(out_i)
                full = self._gather_yuv_chunk(y_loc, u_loc, v_loc)

                if is_rank0 and full is not None:
                    y_full, u_full, v_full = full
                    if pending is not None:
                        p_slot, p_t, p_ev = pending
                        if p_ev is not None:
                            p_ev.synchronize()
                        if enc_err[0] is not None:
                            raise enc_err[0]
                        work_q.put((p_slot, p_t))
                        pending = None

                    slot = free_q.get()
                    t_i = int(y_full.shape[0])
                    if t_i > 4:
                        raise RuntimeError(f"Unexpected VAE chunk frame count {t_i} > 4")
                    if self.device.type == "npu" and copy_stream is not None:
                        compute_stream = torch.npu.current_stream(self.device)
                        copy_stream.wait_stream(compute_stream)
                        with torch.npu.stream(copy_stream):
                            y_ring[slot][:t_i].copy_(y_full, non_blocking=True)
                            u_ring[slot][:t_i].copy_(u_full, non_blocking=True)
                            v_ring[slot][:t_i].copy_(v_full, non_blocking=True)
                        y_full.record_stream(copy_stream)
                        u_full.record_stream(copy_stream)
                        v_full.record_stream(copy_stream)
                        ev = torch.npu.Event()
                        ev.record(copy_stream)
                    else:
                        y_ring[slot][:t_i].copy_(y_full.cpu())
                        u_ring[slot][:t_i].copy_(u_full.cpu())
                        v_ring[slot][:t_i].copy_(v_full.cpu())
                        ev = None
                    pending = (slot, t_i, ev)

            if is_rank0:
                if pending is not None:
                    p_slot, p_t, p_ev = pending
                    if p_ev is not None:
                        p_ev.synchronize()
                    if enc_err[0] is not None:
                        raise enc_err[0]
                    work_q.put((p_slot, p_t))
                    pending = None
                t_flush0 = time.perf_counter()
                work_q.put(None)
                if enc_thread is not None:
                    enc_thread.join()
                t_flush = time.perf_counter() - t_flush0
                if enc_err[0] is not None:
                    raise enc_err[0]
                return mp4_holder[0], t_flush
            return None, 0.0
        finally:
            self.vae.clear_cache()
            if is_rank0:
                if pending is not None and pending[2] is not None:
                    try:
                        pending[2].synchronize()
                    except BaseException:
                        pass
                if enc_thread is not None and enc_thread.is_alive():
                    try:
                        work_q.put_nowait(None)
                    except queue.Full:
                        pass
                    enc_thread.join(timeout=10.0)
                if copy_stream is not None:
                    try:
                        copy_stream.synchronize()
                    except BaseException:
                        pass
                for s in range(len(y_ring)):
                    y_ring[s].zero_()
                    u_ring[s].zero_()
                    v_ring[s].zero_()
