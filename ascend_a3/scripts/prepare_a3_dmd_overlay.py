#!/usr/bin/env python3
"""Create a disposable vllm_omni 0.34.0 overlay with DMDStudentScheduler and Ascend NPU real-valued int64 RoPE."""
import argparse
import importlib.metadata
import importlib.util
import shutil
import tempfile
from pathlib import Path


def patch_dmd_pipeline(pipeline_path: Path, scheduler_src: Path) -> None:
    code = pipeline_path.read_text()
    replacements = (
        ("import os\n", "import json\nimport os\n"),
        (
            "from vllm_omni.diffusion.models.schedulers import FlowUniPCMultistepScheduler",
            "from .scheduling_dmd_student import DMDStudentScheduler",
        ),
        (
            "        self.scheduler = FlowUniPCMultistepScheduler.from_pretrained(\n"
            "            model,\n"
            "            subfolder=scheduler_subfolder,\n"
            "            local_files_only=local_files_only,\n"
            "        )",
            "        self.scheduler = DMDStudentScheduler()",
        ),
        (
            "        transformer_dtype = _module_dtype(self.transformer)\n"
            "        vae_restore_device:",
            '        print("DMD_SCHEDULE " + json.dumps({\n'
            '            "timesteps": self.scheduler.timesteps.tolist(),\n'
            '            "sigmas": self.scheduler.sigmas.tolist(),\n'
            "        }), flush=True)\n"
            "        transformer_dtype = _module_dtype(self.transformer)\n"
            "        vae_restore_device:",
        ),
    )
    for before, after in replacements:
        if code.count(before) != 1:
            raise SystemExit(f"Unexpected pipeline_lingbot_video.py content: {before.splitlines()[0]}")
        code = code.replace(before, after, 1)
    compile(code, str(pipeline_path), "exec")
    pipeline_path.write_text(code)
    shutil.copy2(scheduler_src, pipeline_path.parent / "scheduling_dmd_student.py")


def patch_npu_real_rope(transformer_path: Path) -> None:
    code = transformer_path.read_text()
    replacements = (
        (
            'def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:\n'
            '    """Apply complex RoPE to `(B, S, H, D)` attention tensors."""\n'
            '    with torch.amp.autocast(device_type=x.device.type, enabled=False):\n'
            '        x_c = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))\n'
            '        out = torch.view_as_real(x_c * freqs_cis.unsqueeze(2)).flatten(3)\n'
            '        return out.type_as(x)',
            'def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:\n'
            '    """Apply real-valued (cos, sin) RoPE to `(B, S, H, D)` attention tensors."""\n'
            '    with torch.amp.autocast(device_type=x.device.type, enabled=False):\n'
            '        x_f = x.float().reshape(*x.shape[:-1], -1, 2)\n'
            '        cos = freqs_cis[..., 0].unsqueeze(2)\n'
            '        sin = freqs_cis[..., 1].unsqueeze(2)\n'
            '        x0 = x_f[..., 0]\n'
            '        x1 = x_f[..., 1]\n'
            '        out0 = x0 * cos - x1 * sin\n'
            '        out1 = x0 * sin + x1 * cos\n'
            '        out = torch.stack((out0, out1), dim=-1).flatten(3)\n'
            '        return out.type_as(x)',
        ),
        (
            "            freqs_cis.append(torch.polar(torch.ones_like(freqs), freqs).to(torch.complex64))",
            "            freqs_cis.append(torch.stack([freqs.cos(), freqs.sin()], dim=-1).contiguous())",
        ),
        (
            "        device = position_ids.device\n"
            "        max_vals = position_ids.max(dim=0).values.tolist()",
            "        device = position_ids.device\n"
            "        position_ids = position_ids.to(torch.int64)\n"
            "        max_vals = position_ids.max(dim=0).values.tolist()",
        ),
        (
            "        return torch.cat([self.freqs_cis[i][position_ids[:, i]] for i in range(len(self.axes_dims))], dim=-1)",
            "        return torch.cat([self.freqs_cis[i][position_ids[:, i]] for i in range(len(self.axes_dims))], dim=-2)",
        ),
        (
            '    tt = torch.arange(grid_t, device=device, dtype=torch.int32) + (text_len + 1)\n'
            '    hh = torch.arange(grid_h, device=device, dtype=torch.int32)\n'
            '    ww = torch.arange(grid_w, device=device, dtype=torch.int32)\n'
            '    grid = torch.stack(torch.meshgrid(tt, hh, ww, indexing="ij"), dim=-1).flatten(0, 2)\n'
            '    text_t = torch.arange(text_len, device=device, dtype=torch.int32) + 1',
            '    tt = torch.arange(grid_t, device=device, dtype=torch.int64) + (text_len + 1)\n'
            '    hh = torch.arange(grid_h, device=device, dtype=torch.int64)\n'
            '    ww = torch.arange(grid_w, device=device, dtype=torch.int64)\n'
            '    grid = torch.stack(torch.meshgrid(tt, hh, ww, indexing="ij"), dim=-1).flatten(0, 2)\n'
            '    text_t = torch.arange(text_len, device=device, dtype=torch.int64) + 1',
        ),
        (
            "                        rotary,\n"
            "                        torch.zeros(\n"
            "                            rotary.shape[0],\n"
            "                            padding_size,\n"
            "                            rotary.shape[2],\n"
            "                            device=rotary.device,\n"
            "                            dtype=rotary.dtype,\n"
            "                        ),",
            "                        rotary,\n"
            "                        torch.zeros(\n"
            "                            rotary.shape[0],\n"
            "                            padding_size,\n"
            "                            *rotary.shape[2:],\n"
            "                            device=rotary.device,\n"
            "                            dtype=rotary.dtype,\n"
            "                        ),",
        ),
    )
    for before, after in replacements:
        if code.count(before) != 1:
            raise SystemExit(f"Unexpected lingbot_video_transformer.py content: {before.splitlines()[0]}")
        code = code.replace(before, after, 1)
    compile(code, str(transformer_path), "exec")
    transformer_path.write_text(code)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scheduler", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()

    version = importlib.metadata.version("vllm-omni")
    if version.split("+", 1)[0] != "0.34.0":
        parser.error(f"expected vllm-omni 0.34.0, found {version}")
    spec = importlib.util.find_spec("vllm_omni")
    if spec is None or spec.origin is None:
        parser.error("vllm_omni package not found")
    source = Path(spec.origin).parent
    destination = args.destination.resolve()
    if destination.exists():
        parser.error(f"destination already exists: {destination}")
    if not args.scheduler.is_file():
        parser.error(f"missing Robbyant scheduler: {args.scheduler}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        overlay = Path(temp) / "overlay"
        package = overlay / "vllm_omni"
        shutil.copytree(source, package, ignore=shutil.ignore_patterns("__pycache__"))
        folder = package / "diffusion/models/lingbot_video"
        patch_dmd_pipeline(folder / "pipeline_lingbot_video.py", args.scheduler)
        patch_npu_real_rope(folder / "lingbot_video_transformer.py")
        overlay.rename(destination)
    print(destination)


if __name__ == "__main__":
    main()
