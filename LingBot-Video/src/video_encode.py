"""Fast PyAV libx264 MP4 muxer directly consuming BT.601 YUV420p uint8 planes."""
from __future__ import annotations

import io
from fractions import Fraction

import av
import numpy as np


def encode_yuv420p_to_mp4(
    y_planes: np.ndarray,
    u_planes: np.ndarray,
    v_planes: np.ndarray,
    fps: int = 24,
    preset: str = "veryfast",
    crf: str = "18",
    threads: int = 16,
) -> bytes:
    """Encode (T, H, W) Y and (T, H/2, W/2) U/V uint8 arrays into H.264 MP4 bytes."""
    num_frames, height, width = y_planes.shape
    y_c = np.ascontiguousarray(y_planes, dtype=np.uint8)
    u_c = np.ascontiguousarray(u_planes, dtype=np.uint8)
    v_c = np.ascontiguousarray(v_planes, dtype=np.uint8)

    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=Fraction(int(fps), 1))
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        stream.options = {
            "preset": preset,
            "crf": crf,
            "threads": str(threads),
        }

        frame = av.VideoFrame(width, height, "yuv420p")
        for t in range(num_frames):
            frame.planes[0].update(y_c[t])
            frame.planes[1].update(u_c[t])
            frame.planes[2].update(v_c[t])
            frame.pts = t
            for packet in stream.encode(frame):
                container.mux(packet)

        for packet in stream.encode(None):
            container.mux(packet)

    data = buf.getvalue()
    if len(data) < 12 or data[4:8] != b"ftyp":
        raise RuntimeError(f"Encoded MP4 header missing ftyp box (len={len(data)}).")
    return data
