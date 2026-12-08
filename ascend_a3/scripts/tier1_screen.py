"""Tier-1 fast screening and reference PSNR/SSIM video comparison tool.

Supports:
1) Live screening against a running /v1/videos/sync server (--base-url);
2) Offline comparison between candidate MP4s (--cand-dir) and reference MP4s (--ref-dir).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any

import av
import numpy as np

from a3_video_utils import (
    CASES,
    load_case_prompts,
    make_http_client,
    query_die_hbm_mb,
    request_video_sync,
    verify_mp4_pyav,
)


def decode_rgb_frames(path: Path) -> np.ndarray:
    """Decode all video frames as uint8 [T, H, W, 3] RGB numpy array."""
    with av.open(str(path)) as container:
        frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    if not frames:
        raise ValueError(f"No video frames decoded from {path}")
    return np.stack(frames, axis=0)


def _box_filter_2d(img: np.ndarray, k: int = 11) -> np.ndarray:
    """Fast 2D uniform box filter over [H, W] float32 array using cumulative sums."""
    pad = k // 2
    padded = np.pad(img, ((pad, pad), (pad, pad)), mode="reflect").astype(np.float64)
    c = np.cumsum(padded, axis=0)
    c = np.vstack([np.zeros((1, c.shape[1]), dtype=np.float64), c])
    v = c[k:, :] - c[:-k, :]
    c2 = np.cumsum(v, axis=1)
    c2 = np.hstack([np.zeros((c2.shape[0], 1), dtype=np.float64), c2])
    return (c2[:, k:] - c2[:, :-k]) / float(k * k)


def compute_ssim_frame(ref_rgb: np.ndarray, cand_rgb: np.ndarray) -> float:
    """Compute windowed 11x11 SSIM on BT.601 luma Y in [0, 255]."""
    w = np.array([0.299, 0.587, 0.114], dtype=np.float64)
    x = np.tensordot(ref_rgb.astype(np.float64), w, axes=([-1], [0]))
    y = np.tensordot(cand_rgb.astype(np.float64), w, axes=([-1], [0]))
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    ux = _box_filter_2d(x, 11)
    uy = _box_filter_2d(y, 11)
    uxx = _box_filter_2d(x * x, 11)
    uyy = _box_filter_2d(y * y, 11)
    uxy = _box_filter_2d(x * y, 11)
    vx = np.maximum(uxx - ux * ux, 0.0)
    vy = np.maximum(uyy - uy * uy, 0.0)
    vxy = uxy - ux * uy
    num = (2.0 * ux * uy + c1) * (2.0 * vxy + c2)
    den = (ux * ux + uy * uy + c1) * (vx + vy + c2)
    return float(np.mean(num / den))


LUMA_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _compute_video_physics(rgb: np.ndarray, sample_idx: np.ndarray) -> tuple[float, float, float, float]:
    """Compute luma mean, luma std, sampled 3x3 Laplacian sharpness, and frame-to-frame motion."""
    y = np.tensordot(rgb.astype(np.float32), LUMA_WEIGHTS, axes=([-1], [0]))
    luma_mean = float(np.mean(y))
    luma_std = float(np.std(y))
    ys = y[sample_idx]
    lap = (
        ys[:, :-2, 1:-1]
        + ys[:, 2:, 1:-1]
        + ys[:, 1:-1, :-2]
        + ys[:, 1:-1, 2:]
        - 4.0 * ys[:, 1:-1, 1:-1]
    )
    sharpness = float(np.std(lap))
    motion = float(np.mean(np.abs(y[1:] - y[:-1]))) if y.shape[0] > 1 else 0.0
    return luma_mean, luma_std, sharpness, motion


def compare_videos(ref_path: Path, cand_path: Path, contact_out: Path | None = None) -> dict[str, Any]:
    """Compute all-frame PSNR, sampled SSIM, shift-invariant physics gates, and optional contact sheet."""
    ref = decode_rgb_frames(ref_path)
    cand = decode_rgb_frames(cand_path)
    if ref.shape != cand.shape:
        raise ValueError(f"Shape mismatch: ref={ref.shape} vs cand={cand.shape}")

    diff = ref.astype(np.float32) - cand.astype(np.float32)
    mse_per_frame = np.mean(diff * diff, axis=(1, 2, 3))
    mean_mse = float(np.mean(mse_per_frame))
    psnr = float("inf") if mean_mse == 0.0 else float(10.0 * math.log10((255.0 * 255.0) / mean_mse))

    t_count = ref.shape[0]
    sample_idx = np.linspace(0, t_count - 1, num=min(16, t_count), dtype=int)
    ssim_vals = [compute_ssim_frame(ref[i], cand[i]) for i in sample_idx]
    mean_ssim = float(mean(ssim_vals))

    ref_mean, ref_std, ref_sharp, ref_motion = _compute_video_physics(ref, sample_idx)
    cand_mean, cand_std, cand_sharp, cand_motion = _compute_video_physics(cand, sample_idx)
    luma_mean_diff = abs(cand_mean - ref_mean)
    luma_std_ratio = cand_std / max(ref_std, 1e-6)
    sharpness_ratio = cand_sharp / max(ref_sharp, 1e-6)
    motion_ratio = cand_motion / max(ref_motion, 1e-6)

    if contact_out is not None:
        key_idx = [0, t_count // 2, t_count - 1]
        top_row = np.concatenate([ref[i] for i in key_idx], axis=1)
        bot_row = np.concatenate([cand[i] for i in key_idx], axis=1)
        grid = np.concatenate([top_row, bot_row], axis=0)
        contact_out.parent.mkdir(parents=True, exist_ok=True)
        try:
            from PIL import Image
            Image.fromarray(grid).save(contact_out)
        except Exception:
            import matplotlib.image as mpimg
            mpimg.imsave(str(contact_out), grid)

    return {
        "frames": int(t_count),
        "width": int(ref.shape[2]),
        "height": int(ref.shape[1]),
        "psnr_db": round(psnr, 4) if math.isfinite(psnr) else "inf",
        "ssim": round(mean_ssim, 5),
        "luma_mean_diff": round(luma_mean_diff, 3),
        "luma_std_ratio": round(luma_std_ratio, 4),
        "sharpness_ratio": round(sharpness_ratio, 4),
        "motion_ratio": round(motion_ratio, 4),
    }


def _find_video(directory: Path, case: str, preferred_suffix: str) -> Path:
    candidates = [
        directory / f"{case}{preferred_suffix}",
        directory / f"{case}.mp4",
        directory / f"{case}_5.mp4",
        directory / f"{case}_2.mp4",
        directory / f"{case}_1.mp4",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Could not locate MP4 for {case} in {directory}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Tier-1 fast screen & PSNR/SSIM comparison.")
    parser.add_argument("--base-url", help="Live server URL for HTTP screening mode")
    parser.add_argument("--cand-dir", type=Path, help="Offline candidate video directory")
    parser.add_argument("--cand-suffix", default="_5.mp4", help="Suffix for candidate MP4s in offline mode")
    parser.add_argument("--ref-dir", type=Path, required=True, help="Reference lossless video directory")
    parser.add_argument("--ref-suffix", default=".mp4", help="Suffix for reference MP4s")
    parser.add_argument("--prompts", type=Path, default=Path("/data/mllm_test/joe/smoke_test/prompts"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", default=list(CASES))
    parser.add_argument("--die-phy-id", type=int, nargs="+", default=[8, 9])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--min-psnr", type=float, default=14.0)
    parser.add_argument("--min-ssim", type=float, default=0.45)
    parser.add_argument("--max-luma-mean-diff", type=float, default=10.0)
    parser.add_argument("--min-luma-std-ratio", type=float, default=0.85)
    parser.add_argument("--min-sharpness-ratio", type=float, default=0.78)
    parser.add_argument("--min-motion-ratio", type=float, default=0.75)
    parser.add_argument("--max-hbm-mb", type=int, default=59392)
    args = parser.parse_args()

    if bool(args.base_url) == bool(args.cand_dir):
        parser.error("Provide exactly one of --base-url or --cand-dir")

    args.output.mkdir(parents=True, exist_ok=True)
    peak_hbm_mb: dict[str, int] = {}
    case_results: dict[str, Any] = {}
    latencies: list[float] = []
    all_ok = True

    if args.base_url:
        base = args.base_url.rstrip("/")
        prompts = load_case_prompts(args.prompts, args.cases)
        client = make_http_client()
        model_id = json.loads(client.open(f"{base}/v1/models", timeout=30).read())["data"][0]["id"]
        for case in args.cases:
            last_path = None
            last_elapsed = None
            for run in range(1, args.repeats + 1):
                data, elapsed, headers = request_video_sync(
                    client, f"{base}/v1/videos/sync", prompts[case], args.seed, args.timeout, model_id=model_id
                )
                path = args.output / f"{case}_{run}.mp4"
                path.write_bytes(data)
                verify_mp4_pyav(path)
                hbm = query_die_hbm_mb(args.die_phy_id)
                for die, mem in hbm.items():
                    k = str(die)
                    peak_hbm_mb[k] = max(peak_hbm_mb.get(k, 0), mem["used_mb"])
                last_path = path
                last_elapsed = elapsed
                print(f"[live {case} run={run}] {elapsed:.3f}s", flush=True)
            latencies.append(float(last_elapsed))
            ref_path = _find_video(args.ref_dir, case, args.ref_suffix)
            metrics = compare_videos(ref_path, last_path, args.output / f"contact_{case}.png")
            metrics["steady_e2e_s"] = round(float(last_elapsed), 3)
            case_results[case] = metrics
    else:
        for case in args.cases:
            ref_path = _find_video(args.ref_dir, case, args.ref_suffix)
            cand_path = _find_video(args.cand_dir, case, args.cand_suffix)
            verify_mp4_pyav(cand_path)
            metrics = compare_videos(ref_path, cand_path, args.output / f"contact_{case}.png")
            case_results[case] = metrics

    psnr_vals = [float(v["psnr_db"]) if v["psnr_db"] != "inf" else 99.0 for v in case_results.values()]
    ssim_vals = [float(v["ssim"]) for v in case_results.values()]
    luma_diffs = [float(v["luma_mean_diff"]) for v in case_results.values()]
    std_ratios = [float(v["luma_std_ratio"]) for v in case_results.values()]
    sharp_ratios = [float(v["sharpness_ratio"]) for v in case_results.values()]
    motion_ratios = [float(v["motion_ratio"]) for v in case_results.values()]

    min_psnr_seen = min(psnr_vals)
    min_ssim_seen = min(ssim_vals)
    max_luma_diff_seen = max(luma_diffs)
    min_std_ratio_seen = min(std_ratios)
    min_sharp_ratio_seen = min(sharp_ratios)
    min_motion_ratio_seen = min(motion_ratios)
    max_hbm_seen = max(peak_hbm_mb.values(), default=0)

    if (
        min_psnr_seen < args.min_psnr
        or min_ssim_seen < args.min_ssim
        or max_luma_diff_seen > args.max_luma_mean_diff
        or min_std_ratio_seen < args.min_luma_std_ratio
        or min_sharp_ratio_seen < args.min_sharpness_ratio
        or min_motion_ratio_seen < args.min_motion_ratio
        or max_hbm_seen > args.max_hbm_mb
    ):
        all_ok = False

    summary = {
        "gate": "PASS" if all_ok else "FAIL",
        "mean_steady_e2e_s": round(mean(latencies), 3) if latencies else None,
        "mean_psnr_db": round(mean(psnr_vals), 3),
        "min_psnr_db": round(min_psnr_seen, 3),
        "mean_ssim": round(mean(ssim_vals), 5),
        "min_ssim": round(min_ssim_seen, 5),
        "max_luma_mean_diff": round(max_luma_diff_seen, 3),
        "min_luma_std_ratio": round(min_std_ratio_seen, 4),
        "min_sharpness_ratio": round(min_sharp_ratio_seen, 4),
        "min_motion_ratio": round(min_motion_ratio_seen, 4),
        "peak_hbm_mb": peak_hbm_mb,
        "thresholds": {
            "min_psnr": args.min_psnr,
            "min_ssim": args.min_ssim,
            "max_luma_mean_diff": args.max_luma_mean_diff,
            "min_luma_std_ratio": args.min_luma_std_ratio,
            "min_sharpness_ratio": args.min_sharpness_ratio,
            "min_motion_ratio": args.min_motion_ratio,
            "max_hbm_mb": args.max_hbm_mb,
        },
        "cases": case_results,
    }
    (args.output / "tier1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (args.output / "tier1_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(("case", "psnr_db", "ssim", "luma_mean_diff", "luma_std_ratio", "sharpness_ratio", "motion_ratio", "steady_e2e_s"))
        for case, m in case_results.items():
            w.writerow((case, m["psnr_db"], m["ssim"], m["luma_mean_diff"], m["luma_std_ratio"], m["sharpness_ratio"], m["motion_ratio"], m.get("steady_e2e_s", "")))
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if all_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
