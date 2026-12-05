#!/usr/bin/env python3
"""Generate AISBench 1% mini videos through the LingBot synchronous endpoint."""
import argparse
import json
import urllib.request
from pathlib import Path

from bench_baseline import PARAMS, request_video, verify_video


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8099")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = json.loads(args.dataset.read_text())
    if not isinstance(rows, list) or len(rows) != 11:
        parser.error("expected exactly 11 AISBench 1% records")
    prompts = [row["prompt_en"] for row in rows]
    if len(set(prompts)) != 11:
        parser.error("expected 11 distinct prompts")

    requests = []
    for row, prompt in zip(rows, prompts):
        filename = f"{prompt}-0.mp4"
        if not prompt.strip() or "/" in filename or "\x00" in filename or len(filename.encode()) > 255:
            parser.error(f"prompt cannot be used as an AISBench video filename: {prompt!r}")
        requests.append({
            "file": filename,
            "original_prompt": prompt,
            "dimensions": row.get("dimension"),
            "structured_prompt": {
                "caption": {"comprehensive_description": {
                    "scene_content_description": prompt,
                    "camera_movement_description": "",
                }},
                "duration": PARAMS["num_frames"] / PARAMS["fps"],
            },
        })

    videos = args.output / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    url = args.base_url.rstrip("/") + "/v1/videos/sync"
    manifest = {"request_params": PARAMS, "seed": args.seed, "url": url, "cases": requests}
    manifest_path = args.output / "generation_manifest.json"
    if manifest_path.is_file():
        if json.loads(manifest_path.read_text()) != manifest:
            parser.error("the output directory has a different generation manifest")
    elif any(videos.iterdir()):
        parser.error("use an empty output directory for a new generation run")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    (args.output / "VBench_kmeans_info_0.01.json").write_bytes(args.dataset.read_bytes())

    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for index, case in enumerate(requests, 1):
        target = videos / case["file"]
        if target.is_file():
            verify_video(target)
            print(f"{index}/11 existing MP4 verified", flush=True)
            continue
        caption = json.dumps(case["structured_prompt"], ensure_ascii=False)
        data, elapsed = request_video(client, url, caption, args.seed, 900)
        part = target.with_suffix(".mp4.part")
        part.write_bytes(data)
        verify_video(part)
        part.replace(target)
        print(f"{index}/11 {elapsed:.3f}s OK", flush=True)


if __name__ == "__main__":
    main()
