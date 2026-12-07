#!/usr/bin/env python3
"""Generate AISBench VBench-1.0-mini 1% subset (11 videos covering 16 dims) in parallel across A3 servers."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from queue import Queue
from pathlib import Path

from a3_video_utils import PARAMS, make_http_client, request_video_sync, verify_mp4_pyav


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-urls", required=True, help="Comma-separated server URLs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=900)
    args = parser.parse_args()

    rows = json.loads(args.dataset.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or len(rows) != 11:
        parser.error("expected exactly 11 AISBench 1% records")
    prompts = [row["prompt_en"] for row in rows]
    if len(set(prompts)) != 11:
        parser.error("expected 11 distinct prompts")

    requests = []
    for row, prompt in zip(rows, prompts):
        filename = f"{prompt}-0.mp4"
        requests.append({
            "file": filename,
            "original_prompt": prompt,
            "dimensions": row.get("dimension"),
            "structured_prompt": {
                "caption": {
                    "comprehensive_description": {
                        "scene_content_description": prompt,
                        "camera_movement_description": "",
                    }
                },
                "duration": PARAMS["num_frames"] / PARAMS["fps"],
            },
        })

    videos = args.output / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    urls = [u.strip().rstrip("/") for u in args.base_urls.split(",") if u.strip()]
    manifest = {"request_params": PARAMS, "seed": args.seed, "urls": urls, "cases": requests}
    (args.output / "generation_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.output / "VBench_kmeans_info_0.01.json").write_bytes(args.dataset.read_bytes())

    url_queue: Queue[str] = Queue()
    for u in urls:
        url_queue.put(u)

    def worker(idx: int, case: dict) -> tuple[int, str, float]:
        target = videos / case["file"]
        if target.is_file():
            try:
                verify_mp4_pyav(target)
                return idx, "EXISTING_OK", 0.0
            except Exception:
                target.unlink(missing_ok=True)
        base = url_queue.get()
        try:
            client = make_http_client()
            with client.open(base + "/v1/models", timeout=30) as resp:
                model_id = json.loads(resp.read().decode("utf-8"))["data"][0]["id"]
            caption = json.dumps(case["structured_prompt"], ensure_ascii=False)
            data, elapsed, _ = request_video_sync(
                client, base + "/v1/videos/sync", caption, args.seed, args.timeout, model_id=model_id
            )
            part = target.with_suffix(".mp4.part")
            part.write_bytes(data)
            verify_mp4_pyav(part)
            part.replace(target)
            return idx, f"OK ({base})", elapsed
        finally:
            url_queue.put(base)

    failures = []
    with ThreadPoolExecutor(max_workers=len(urls)) as pool:
        futs = [pool.submit(worker, i, c) for i, c in enumerate(requests, 1)]
        for fut in as_completed(futs):
            try:
                idx, msg, elapsed = fut.result()
                print(f"{idx}/11 {elapsed:.3f}s {msg}", flush=True)
            except Exception as exc:
                failures.append(repr(exc))
                print(f"FAILED: {exc}", flush=True)
    if failures:
        raise SystemExit(f"{len(failures)} videos failed: {failures}")
    print("ALL_11_VIDEOS_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
