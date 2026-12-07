"""Shared HTTP client, PyAV MP4 verifier, and Ascend NPU HBM sampler."""
import json
import re
import subprocess
import time
import urllib.request
import uuid
from pathlib import Path

import av
import numpy as np

CASES = ("example_1", "example_2", "example_3")
PARAMS = {
    "model": "lingbot-video-moe-dmd-30b-a3b",
    "width": 832,
    "height": 480,
    "num_frames": 121,
    "fps": 24,
    "num_inference_steps": 8,
    "guidance_scale": 1.0,
    "flow_shift": 3.0,
}


def load_case_prompts(prompts_dir: Path, cases: list[str] | tuple[str, ...]) -> dict[str, str]:
    """Load structured JSON prompts supporting <case>/prompt.json or <case>.json."""
    out: dict[str, str] = {}
    for case in cases:
        nested = prompts_dir / case / "prompt.json"
        flat = prompts_dir / f"{case}.json"
        path = nested if nested.is_file() else flat
        if not path.is_file():
            raise FileNotFoundError(f"Missing prompt file for {case} under {prompts_dir}")
        text = path.read_text(encoding="utf-8")
        json.loads(text)
        out[case] = text
    return out


def make_http_client() -> urllib.request.OpenerDirector:
    """Build an HTTP opener that bypasses any ambient proxy settings."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def request_video_sync(
    client: urllib.request.OpenerDirector,
    url: str,
    prompt: str,
    seed: int,
    timeout: float,
    model_id: str = PARAMS["model"],
) -> tuple[bytes, float, dict[str, str | None]]:
    """POST /v1/videos/sync and return (mp4_bytes, e2e_seconds, headers)."""
    boundary = uuid.uuid4().hex
    fields = dict(PARAMS, model=model_id, prompt=prompt, seed=seed)
    body = b"".join(
        f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode("utf-8")
        for name, value in fields.items()
    ) + f"--{boundary}--\r\n".encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    t0 = time.perf_counter()
    with client.open(req, timeout=timeout) as resp:
        data = resp.read()
        elapsed = time.perf_counter() - t0
        if (
            resp.status != 200
            or resp.headers.get_content_type() != "video/mp4"
            or len(data) < 12
            or data[4:8] != b"ftyp"
        ):
            raise ValueError(f"Invalid MP4 response: status={resp.status}, ctype={resp.headers.get_content_type()}, len={len(data)}")
        headers = {
            "X-Request-Id": resp.headers.get("X-Request-Id"),
            "X-Inference-Time-S": resp.headers.get("X-Inference-Time-S"),
            "X-Stage-Durations": resp.headers.get("X-Stage-Durations"),
        }
    return data, elapsed, headers


def verify_mp4_pyav(path: Path) -> dict:
    """Validate ftyp box, resolution, fps, frame count, and non-blank pixel stats via PyAV."""
    raw = path.read_bytes()
    if len(raw) < 12 or raw[4:8] != b"ftyp":
        raise ValueError(f"Missing ftyp box in {path}")
    frames = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        width, height = stream.width, stream.height
        fps = float(stream.average_rate) if stream.average_rate is not None else 0.0
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
    num_frames = len(frames)
    if (width, height, num_frames) != (832, 480, 121) or abs(fps - 24.0) > 0.1:
        raise ValueError(f"Unexpected MP4 properties for {path}: {width}x{height} frames={num_frames} fps={fps}")
    sample_stats = {}
    for idx in sorted({0, 60, num_frames - 1}):
        arr = frames[idx].astype(np.float32)
        std = float(arr.std())
        if std < 1.0:
            raise ValueError(f"Frame {idx} in {path} appears blank/constant (std={std:.3f})")
        sample_stats[str(idx)] = {
            "min": float(arr.min()),
            "max": float(arr.max()),
            "mean": round(float(arr.mean()), 3),
            "std": round(std, 3),
        }
    return {
        "file_size_bytes": len(raw),
        "file_size_mb": round(len(raw) / (1024 * 1024), 3),
        "width": width,
        "height": height,
        "fps": fps,
        "num_frames": num_frames,
        "sample_frame_stats": sample_stats,
    }


def query_die_hbm_mb(phy_ids: list[int]) -> dict[int, dict[str, int]]:
    """Parse npu-smi info HBM usage (used_mb, total_mb) for physical die IDs."""
    out = subprocess.check_output(["npu-smi", "info"], text=True, stderr=subprocess.STDOUT)
    result: dict[int, dict[str, int]] = {}
    pat = re.compile(r"^\|\s*\d+\s+(\d+)\s*\|\s*\S+\s*\|\s*\d+\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*(\d+)\s*\|")
    for line in out.splitlines():
        m = pat.match(line.strip())
        if m:
            phy = int(m.group(1))
            if phy in phy_ids:
                result[phy] = {"used_mb": int(m.group(2)), "total_mb": int(m.group(3))}
    return result
