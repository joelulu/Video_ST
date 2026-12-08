#!/usr/bin/env python3
"""OpenAI-compatible FastAPI inference server for LingBot-Video on Ascend A3."""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Optional

import torch
import torch.distributed as dist
import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from src.pipeline import LingBotA3Pipeline

MODEL_ID = "lingbot-video-moe-dmd-30b-a3b"
DEFAULT_MODEL_PATH = "/data/mllm_test/lingbot-video-moe-dmd-30b-a3b"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [rank %(process)d] %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("lingbot_a3_server")


def _parse_size(size_str: str) -> tuple[int, int]:
    parts = size_str.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid size {size_str!r}, expected WIDTHxHEIGHT.")
    return int(parts[0]), int(parts[1])


def _extract_int(val: Any, default: int) -> int:
    if val is None or val == "":
        return default
    return int(float(val))


def _extract_float(val: Any, default: float) -> float:
    if val is None or val == "":
        return default
    return float(val)


def create_app(pipeline: LingBotA3Pipeline) -> FastAPI:
    state: dict[str, Any] = {"ready": True, "lock": asyncio.Lock()}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        del app
        yield
        state["ready"] = False
        try:
            pipeline.broadcast_request({"_cmd": "shutdown"})
        except Exception:
            pass
        if dist.is_initialized():
            dist.destroy_process_group()

    app = FastAPI(title="LingBot-Video Ascend A3 Server", lifespan=lifespan)

    @app.get("/health")
    async def health():
        if state["ready"]:
            return JSONResponse({"status": "healthy", "model": MODEL_ID}, status_code=200)
        return JSONResponse({"status": "loading"}, status_code=503)

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": MODEL_ID, "object": "model"}]}

    @app.post("/v1/videos/sync")
    async def videos_sync(request: Request):
        ctype = (request.headers.get("content-type") or "").lower()
        if "application/json" in ctype:
            fields: dict[str, Any] = await request.json()
        else:
            form = await request.form()
            fields = {k: v for k, v in form.items()}

        prompt = fields.get("prompt")
        if not prompt:
            return JSONResponse({"error": "Missing required field 'prompt'."}, status_code=400)

        width = _extract_int(fields.get("width"), 832)
        height = _extract_int(fields.get("height"), 480)
        if fields.get("size") and ("width" not in fields and "height" not in fields):
            width, height = _parse_size(str(fields["size"]))

        req_dict = {
            "_cmd": "generate",
            "prompt": prompt,
            "width": width,
            "height": height,
            "num_frames": _extract_int(fields.get("num_frames"), 121),
            "fps": _extract_int(fields.get("fps"), 24),
            "num_inference_steps": _extract_int(fields.get("num_inference_steps"), 8),
            "guidance_scale": _extract_float(fields.get("guidance_scale"), 1.0),
            "flow_shift": _extract_float(fields.get("flow_shift"), 3.0),
            "seed": _extract_int(fields["seed"], 42) if fields.get("seed") not in (None, "") else None,
        }

        request_id = f"vid-{uuid.uuid4().hex[:12]}"
        t0 = time.perf_counter()

        async with state["lock"]:

            def _run_sync():
                pipeline.broadcast_request(req_dict)
                return pipeline.generate_video_bytes(req_dict)

            mp4_bytes, timings = await asyncio.to_thread(_run_sync)

        total_s = time.perf_counter() - t0
        if mp4_bytes is None:
            return JSONResponse({"error": "Internal error: empty MP4 bytes on rank 0."}, status_code=500)

        logger.info(
            "[%s] %dx%d frames=%d total=%.3fs (text=%.3fs dit=%.3fs vae=%.3fs enc=%.3fs)",
            request_id,
            width,
            height,
            req_dict["num_frames"],
            total_s,
            timings["text_encoder_s"],
            timings["dit_s"],
            timings["vae_s"],
            timings["mp4_encode_s"],
        )
        return Response(
            content=mp4_bytes,
            media_type="video/mp4",
            headers={
                "X-Request-Id": request_id,
                "X-Inference-Time-S": f"{timings['total_s']:.4f}",
                "X-Stage-Durations": json.dumps(timings),
            },
        )

    return app


def run_worker_loop(pipeline: LingBotA3Pipeline) -> None:
    """Rank > 0 collective worker loop."""
    logger.info("Worker rank %d/%d ready and waiting for requests.", pipeline.rank, pipeline.world_size)
    while True:
        req_dict = pipeline.recv_request()
        if not isinstance(req_dict, dict) or req_dict.get("_cmd") == "shutdown":
            logger.info("Worker rank %d received shutdown signal.", pipeline.rank)
            break
        pipeline.generate_video_bytes(req_dict)
    if dist.is_initialized():
        dist.destroy_process_group()


def main() -> int:
    parser = argparse.ArgumentParser(description="LingBot-Video Ascend A3 Inference Server")
    parser.add_argument("--model-path", default=os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8099")))
    parser.add_argument("--output-dir", default=os.environ.get("OUTPUT_DIR", ""))
    args, _ = parser.parse_known_args()

    t_init = time.perf_counter()
    pipeline = LingBotA3Pipeline(args.model_path)
    if pipeline.world_size > 1:
        dist.barrier()
    logger.info(
        "Rank %d/%d initialized on %s in %.2fs",
        pipeline.rank,
        pipeline.world_size,
        pipeline.device,
        time.perf_counter() - t_init,
    )

    if pipeline.rank == 0:
        app = create_app(pipeline)
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    else:
        run_worker_loop(pipeline)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
