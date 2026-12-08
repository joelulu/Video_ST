"""Rank-0 pruned Qwen3-VL text encoder with HCCL broadcast for dual-Die A3."""
from __future__ import annotations

import gc
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Optional

import torch
import torch.distributed as dist
from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor

TOKEN_LENGTH = 37698
PROMPT_TEMPLATE = (
    "<|im_start|>system\nGiven a user input that may include a text prompt alone, "
    "a text prompt with an image reference, or a text prompt with a video reference "
    'or a video reference alone, generate an "Enhanced prompt" that provides detailed '
    "visual descriptions suitable for video generation. Evaluate the level of detail "
    "in the user's input: if it is simple, enrich it by adding specifics about colors, "
    "shapes, sizes, textures, lighting, motion dynamics, camera movement, temporal "
    "progression, and spatial relationships to create vivid, concrete, and temporally "
    "coherent scenes to create vivid and concrete scenes. Please generate only the "
    "enhanced description for the prompt below and avoid including any additional "
    "commentary or evaluations:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n"
    "<|im_start|>assistant\n"
)

RUNTIME_PROMPT_FIELDS = frozenset(
    {"duration", "seconds", "fps", "height", "width", "size", "num_frames", "resolution", "ratio"}
)


def extract_lingbot_caption(raw_prompt: Any) -> str:
    """Normalize structured JSON or mapping prompts identically to LingBotVideoPipeline."""
    if isinstance(raw_prompt, str):
        stripped = raw_prompt.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, Mapping):
                    return extract_lingbot_caption(parsed)
            except json.JSONDecodeError:
                pass
        if not raw_prompt:
            raise ValueError("Prompt must not be empty.")
        return raw_prompt

    if not isinstance(raw_prompt, Mapping):
        raise TypeError(f"Unsupported prompt type: {type(raw_prompt)!r}")

    inner = raw_prompt["prompt"] if "prompt" in raw_prompt else raw_prompt
    if isinstance(inner, str):
        return extract_lingbot_caption(inner)
    if not isinstance(inner, Mapping):
        raise TypeError(f"Unsupported nested prompt type: {type(inner)!r}")

    if "caption" in inner:
        cap = inner["caption"]
        if isinstance(cap, str):
            if not cap:
                raise ValueError("LingBot `caption` must not be empty.")
            return cap
        return json.dumps(cap, ensure_ascii=False, separators=(",", ":"))

    fields = {k: v for k, v in inner.items() if k not in RUNTIME_PROMPT_FIELDS}
    if not fields:
        raise ValueError("Structured prompt is empty after stripping runtime fields.")
    return json.dumps(fields, ensure_ascii=False, separators=(",", ":"))


class PrunedQwen3VLTextEncoder:
    """Loads Qwen3-VL language_model only on Rank 0 (drops visual tower and lm_head)."""

    def __init__(self, model_dir: str | Path, rank: int, device: torch.device) -> None:
        self.rank = rank
        self.device = device
        self.hidden_size = 2560
        self.processor: Optional[Qwen3VLProcessor] = None
        self.qwen_model = None
        self._crop_start = 0

        if rank == 0:
            model_dir = Path(model_dir)
            self.processor = Qwen3VLProcessor.from_pretrained(
                str(model_dir / "processor"), local_files_only=True
            )
            full_model = Qwen3VLForConditionalGeneration.from_pretrained(
                str(model_dir / "text_encoder"),
                torch_dtype=torch.bfloat16,
                local_files_only=True,
            )
            self.hidden_size = int(full_model.config.text_config.hidden_size)
            del full_model.model.visual
            del full_model.lm_head
            self.qwen_model = full_model.model
            del full_model
            gc.collect()
            self.qwen_model.eval().to(device=device)
            if device.type == "npu":
                torch.npu.empty_cache()

            marker = "<|USER_INPUT_MARKER|>"
            marked = PROMPT_TEMPLATE.format(marker)
            pos = marked.find(marker)
            if pos >= 0:
                prefix = self.processor(
                    text=marked[:pos],
                    images=None,
                    videos=None,
                    return_tensors="pt",
                )
                self._crop_start = int(prefix["input_ids"].shape[1])

    @torch.inference_mode()
    def encode_prompt_local(self, raw_prompt: Any) -> torch.Tensor:
        if self.qwen_model is None or self.processor is None:
            raise RuntimeError("Text encoder is only resident on Rank 0.")
        caption = extract_lingbot_caption(raw_prompt)
        formatted = PROMPT_TEMPLATE.format(caption)
        inputs = self.processor(
            text=[formatted],
            images=None,
            videos=None,
            do_resize=False,
            truncation=True,
            max_length=TOKEN_LENGTH,
            padding="longest",
            return_tensors="pt",
        ).to(self.device)
        outputs = self.qwen_model(**inputs, output_hidden_states=True, use_cache=False)
        hidden = outputs.hidden_states[-1]
        attention_mask = inputs["attention_mask"]
        if self._crop_start > 0:
            hidden = hidden[:, self._crop_start :]
            attention_mask = attention_mask[:, self._crop_start :]
        true_len = int(attention_mask[0].sum().item())
        return hidden[:, :true_len, :].contiguous()

    @torch.inference_mode()
    def encode_and_broadcast(
        self,
        raw_prompt: Any,
        world_size: int,
        group: Any = None,
    ) -> torch.Tensor:
        """Encode on Rank 0 and broadcast prompt embeddings [1, text_len, 2560] to all ranks."""
        len_tensor = torch.empty((1,), dtype=torch.int64, device=self.device)
        if self.rank == 0:
            embeds = self.encode_prompt_local(raw_prompt)
            len_tensor[0] = embeds.shape[1]
        if world_size > 1:
            dist.broadcast(len_tensor, src=0, group=group)
            text_len = int(len_tensor.item())
            if self.rank != 0:
                embeds = torch.empty(
                    (1, text_len, self.hidden_size),
                    dtype=torch.bfloat16,
                    device=self.device,
                )
            dist.broadcast(embeds, src=0, group=group)
        return embeds
