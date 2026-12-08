"""End-to-end dual-Die Ascend A3 pipeline orchestrating Text Encoder, DiT, VAE, and MP4 encode."""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Optional

import torch
import torch.distributed as dist

from .dit_model import LingBotA3DiT
from .npu_ops import build_real_3d_rope, init_npu_runtime
from .scheduler import DMDStudentScheduler
from .text_encoder import PrunedQwen3VLTextEncoder
from .vae_sharded import ShardedWanVAE
from .video_encode import encode_yuv420p_to_mp4

logger = logging.getLogger(__name__)


def _sync_device(device: torch.device) -> None:
    if device.type == "npu":
        torch.npu.synchronize()


class LingBotA3Pipeline:
    """Self-contained dual-Die (or single-Die fallback) LingBot-Video inference pipeline."""

    def __init__(self, model_dir: str | Path) -> None:
        self.model_dir = Path(model_dir)
        self.world_size = int(os.environ.get("WORLD_SIZE", "1"))
        self.rank = int(os.environ.get("RANK", "0"))
        self.local_rank = int(os.environ.get("LOCAL_RANK", str(self.rank)))
        self.device = init_npu_runtime(self.local_rank)

        if self.world_size > 1 and not dist.is_initialized():
            backend = "hccl" if self.device.type == "npu" else "gloo"
            dist.init_process_group(backend=backend, rank=self.rank, world_size=self.world_size)

        self.text_encoder = PrunedQwen3VLTextEncoder(self.model_dir, self.rank, self.device)
        self.dit = LingBotA3DiT(self.model_dir, self.rank, self.world_size, self.device)
        self.vae = ShardedWanVAE(self.model_dir, self.rank, self.world_size, self.device)
        self.scheduler = DMDStudentScheduler()

    def recv_request(self) -> dict[str, Any]:
        """Worker-side collective receiver matching Rank 0's broadcast_request."""
        obj_list: list[Any] = [None]
        if self.world_size > 1:
            dist.broadcast_object_list(obj_list, src=0)
        return obj_list[0]

    def broadcast_request(self, req_dict: dict[str, Any]) -> None:
        if self.world_size > 1:
            dist.broadcast_object_list([req_dict], src=0)

    @torch.inference_mode()
    def generate_video_bytes(self, req_dict: dict[str, Any]) -> tuple[Optional[bytes], dict[str, float]]:
        """Execute stateless video generation with strict cross-request isolation."""
        prompt = req_dict["prompt"]
        width = int(req_dict.get("width", 832))
        height = int(req_dict.get("height", 480))
        num_frames = int(req_dict.get("num_frames", 121))
        fps = int(req_dict.get("fps", 24))
        steps = int(req_dict.get("num_inference_steps", 8))
        flow_shift = float(req_dict.get("flow_shift", 3.0))
        seed = req_dict.get("seed")

        if width % 16 != 0 or height % 16 != 0:
            raise ValueError(f"width/height must be multiples of 16, got {width}x{height}")
        if num_frames != 1 and (num_frames - 1) % 4 != 0:
            raise ValueError(f"num_frames must be 4n+1, got {num_frames}")

        # Entry cleanup: zero reusable workspace before request execution.
        self.dit.clear_workspaces()
        self.vae.vae.clear_cache()

        prompt_embeds = None
        rope_cos_loc = None
        rope_sin_loc = None
        latents = None
        yuv = None

        try:
            t0 = time.perf_counter()
            prompt_embeds = self.text_encoder.encode_and_broadcast(prompt, self.world_size)
            _sync_device(self.device)
            t_text = time.perf_counter() - t0

            latent_t = (num_frames - 1) // 4 + 1
            latent_h = height // 8
            latent_w = width // 8
            gt = latent_t // self.dit.patch_size[0]
            gh = latent_h // self.dit.patch_size[1]
            gw = latent_w // self.dit.patch_size[2]
            text_len = int(prompt_embeds.shape[1])

            rope_cos, rope_sin, s_orig = build_real_3d_rope(
                text_len=text_len,
                gt=gt,
                gh=gh,
                gw=gw,
                axes_dims=self.dit.axes_dims,
                theta=self.dit.rope_theta,
                device=self.device,
                pad_to_multiple=self.world_size,
            )
            s_local = rope_cos.shape[1] // self.world_size
            rope_cos_loc = rope_cos[:, self.rank * s_local : (self.rank + 1) * s_local].contiguous()
            rope_sin_loc = rope_sin[:, self.rank * s_local : (self.rank + 1) * s_local].contiguous()
            if self.dit.fast_norm_rope:
                rope_cos_loc = rope_cos_loc.to(torch.bfloat16)
                rope_sin_loc = rope_sin_loc.to(torch.bfloat16)
            del rope_cos, rope_sin

            shape = (1, self.dit.in_channels, latent_t, latent_h, latent_w)
            generator: Optional[torch.Generator] = None
            if self.rank == 0:
                if seed is not None:
                    generator = torch.Generator(device=self.device).manual_seed(int(seed))
                latents = torch.randn(shape, generator=generator, device=self.device, dtype=torch.float32)
            else:
                latents = torch.empty(shape, device=self.device, dtype=torch.float32)

            if self.world_size > 1:
                dist.broadcast(latents, src=0)

            self.scheduler.set_timesteps(steps, device=self.device, shift=flow_shift)
            txt_x = self.dit.project_text(prompt_embeds)

            _sync_device(self.device)
            t_dit0 = time.perf_counter()
            log_steps = os.environ.get("LINGBOT_LOG_STEPS", "0") == "1"
            step_ms: list[float] = []
            for step_idx, ts in enumerate(self.scheduler.timesteps):
                if log_steps:
                    _sync_device(self.device)
                t_s0 = time.perf_counter()
                sigma_bf16 = (ts.float() / 1000.0).to(torch.bfloat16)
                ts_batch = (sigma_bf16 * 1000.0).float().unsqueeze(0).to(self.device)
                noise_pred = self.dit(
                    latents,
                    ts_batch,
                    prompt_embeds,
                    rope_cos_loc,
                    rope_sin_loc,
                    s_orig,
                    step_idx=step_idx,
                    total_steps=steps,
                    txt_x=txt_x,
                )
                if self.rank == 0:
                    latents = self.scheduler.step(noise_pred, ts, latents, generator=generator)
                if self.world_size > 1:
                    dist.broadcast(latents, src=0)
                if log_steps:
                    _sync_device(self.device)
                    step_ms.append(round((time.perf_counter() - t_s0) * 1000.0, 1))
            _sync_device(self.device)
            t_dit = time.perf_counter() - t_dit0
            if log_steps and self.rank == 0:
                logger.info("[dit_steps_ms] %s", step_ms)

            # Clear DiT temporary buffers before VAE decode.
            self.dit.clear_workspaces()
            del prompt_embeds, rope_cos_loc, rope_sin_loc
            prompt_embeds = rope_cos_loc = rope_sin_loc = None

            streaming_mp4 = os.environ.get("LINGBOT_STREAMING_MP4", "1").lower() in {"1", "true", "yes"}
            t_vae0 = time.perf_counter()
            mp4_bytes: Optional[bytes] = None
            t_enc = 0.0
            if streaming_mp4:
                mp4_bytes, t_enc = self.vae.decode_and_encode_mp4(latents, fps=fps)
                _sync_device(self.device)
                t_vae = max(0.0, (time.perf_counter() - t_vae0) - t_enc)
            else:
                yuv = self.vae.decode_to_yuv420p_cpu(latents)
                _sync_device(self.device)
                t_vae = time.perf_counter() - t_vae0

                if self.rank == 0:
                    if yuv is None:
                        raise RuntimeError("Rank 0 expected decoded YUV420p frames from VAE.")
                    t_enc0 = time.perf_counter()
                    mp4_bytes = encode_yuv420p_to_mp4(yuv[0], yuv[1], yuv[2], fps=fps)
                    t_enc = time.perf_counter() - t_enc0

            timings = {
                "text_encoder_s": round(t_text, 4),
                "dit_s": round(t_dit, 4),
                "vae_s": round(t_vae, 4),
                "mp4_encode_s": round(t_enc, 4),
                "total_s": round(t_text + t_dit + t_vae + t_enc, 4),
            }
            return mp4_bytes, timings
        finally:
            self.dit.clear_workspaces()
            self.vae.vae.clear_cache()
            del prompt_embeds, rope_cos_loc, rope_sin_loc, latents, yuv
