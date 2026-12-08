"""DMD student scheduler matching the distilled training sampling geometry."""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
import torch


def _ddim_ancestral_std(sigma: torch.Tensor, sigma_next: torch.Tensor, eta: float) -> torch.Tensor:
    s_t, n_t = 1.0 - sigma, sigma
    s_s, n_s = 1.0 - sigma_next, sigma_next
    denom_t = 1.0 / torch.sqrt(s_t**2 + n_t**2)
    denom_s = 1.0 / torch.sqrt(s_s**2 + n_s**2)
    ratio_sq = ((s_t * denom_t) / (s_s * denom_s + 1e-8)) ** 2
    inner = (1.0 - ratio_sq).clamp(min=0.0)
    std = eta * ((n_s * denom_s) / (n_t * denom_t + 1e-8)) * inner.sqrt() / (denom_s + 1e-8)
    return torch.minimum(std, n_s)


class DMDStudentScheduler:
    """8-step DDIM(eta)->Euler sampler matching robbyant/lingbot-video-moe-dmd-30b-a3b."""

    def __init__(
        self,
        num_train_timesteps: int = 1000,
        flow_shift: float = 3.0,
        high_noise_threshold: Optional[float] = None,
        ddim_eta: float = 1.0,
    ) -> None:
        self.num_train_timesteps = int(num_train_timesteps)
        self.flow_shift = float(flow_shift)
        if high_noise_threshold is None:
            high_noise_threshold = float(os.environ.get("LINGBOT_DMD_HIGH_NOISE_THRESHOLD", "0.5"))
        self.high_noise_threshold = float(high_noise_threshold)
        self.ddim_eta = float(ddim_eta)
        self.sigmas: Optional[torch.Tensor] = None
        self.timesteps: Optional[torch.Tensor] = None
        self.num_inference_steps: Optional[int] = None
        self._step_index: int = 0

    def set_timesteps(
        self,
        num_inference_steps: int,
        device: torch.device | str | None = None,
        shift: Optional[float] = None,
    ) -> None:
        flow_shift = self.flow_shift if shift is None else float(shift)
        grid = np.linspace(1.0, 1.0 / self.num_train_timesteps, num_inference_steps + 1)[:-1]
        grid = flow_shift * grid / (1.0 + (flow_shift - 1.0) * grid)
        eps = 1e-6
        if np.fabs(grid[0] - 1.0) < eps:
            grid[0] -= eps
        timesteps = (grid * self.num_train_timesteps).copy()
        sigmas = np.concatenate([grid, [0.0]]).astype(np.float32)

        self.num_inference_steps = int(num_inference_steps)
        self.sigmas = torch.from_numpy(sigmas)
        self.timesteps = torch.from_numpy(timesteps).to(device=device, dtype=torch.int64)
        self._step_index = 0

    def step(
        self,
        model_output: torch.Tensor,
        timestep: torch.Tensor | int,
        sample: torch.Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        del timestep
        if self.sigmas is None:
            raise RuntimeError("Call set_timesteps before step().")
        v = model_output.float()
        z = sample.float()
        sigma = self.sigmas[self._step_index].to(device=z.device)
        sigma_next = self.sigmas[self._step_index + 1].to(device=z.device)

        if float(sigma) >= self.high_noise_threshold:
            std = _ddim_ancestral_std(sigma, sigma_next, eta=self.ddim_eta)
            x0 = z - sigma * v
            x1 = z + v * (1.0 - sigma)
            prev_mean = x0 * (1.0 - sigma_next) + x1 * torch.sqrt((sigma_next**2 - std**2).clamp(min=0.0))
            noise = torch.randn(v.shape, generator=generator, device=v.device, dtype=v.dtype)
            prev_sample = prev_mean + std * noise
        else:
            prev_sample = z + v * (sigma_next - sigma)

        self._step_index += 1
        return prev_sample
