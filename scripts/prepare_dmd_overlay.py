#!/usr/bin/env python3
"""Create a private, disposable copy of the installed Omni package for LingBot DMD."""
import argparse
import importlib.metadata
import importlib.util
import os
import shutil
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scheduler", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()

    version = importlib.metadata.version("vllm-omni")
    if version.split("+", 1)[0] != "0.34.0":
        parser.error(f"expected Omni 0.34.0, found {version}")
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
        pipeline = folder / "pipeline_lingbot_video.py"
        code = pipeline.read_text()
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
                raise SystemExit(f"Omni pipeline differs from expected v0.34.0: {before.splitlines()[0]}")
            code = code.replace(before, after, 1)
        if os.environ.get("LINGBOT_DIT_NVTX") == "1":
            loop = "        for timestep in self.progress_bar(self.scheduler.timesteps):"
            baseline = (
                "                    with _transformer_autocast(device, transformer_dtype):\n"
                "                        noise_pred = self.transformer("
            )
            if code.count(loop) != 1 or code.count(baseline) != 1:
                raise SystemExit("Could not locate the LingBot denoise loop and its single-forward branch")
            code = code.replace(
                loop,
                "        for step_index, timestep in enumerate(self.progress_bar(self.scheduler.timesteps), 1):",
                1,
            ).replace(
                baseline,
                '                    with torch.cuda.nvtx.range(f"lingbot_dit_step_{step_index:02d}"), '
                '_transformer_autocast(device, transformer_dtype):\n'
                "                        noise_pred = self.transformer(",
                1,
            )
        compile(code, str(pipeline), "exec")
        pipeline.write_text(code)
        gather = os.environ.get("LINGBOT_MOE_GATHER", "advanced")
        if gather == "index_select":
            transformer = folder / "lingbot_video_transformer.py"
            transformer_code = transformer.read_text()
            before = "        permuted_tokens = tokens[original_token_idx]"
            after = "        permuted_tokens = torch.index_select(tokens, 0, original_token_idx)"
            if transformer_code.count(before) != 1:
                raise SystemExit("Could not locate the LingBot MoE token gather")
            transformer_code = transformer_code.replace(before, after, 1)
            compile(transformer_code, str(transformer), "exec")
            transformer.write_text(transformer_code)
            print("LINGBOT_MOE_GATHER=index_select", flush=True)
        elif gather != "advanced":
            raise SystemExit("LINGBOT_MOE_GATHER must be advanced or index_select")
        shutil.copy2(args.scheduler, folder / "scheduling_dmd_student.py")
        overlay.rename(destination)
    print(destination)


if __name__ == "__main__":
    main()
