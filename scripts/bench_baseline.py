#!/usr/bin/env python3
"""Measure the full response latency of the official LingBot text-to-video cases."""
import argparse
import csv
import json
import subprocess
import time
import urllib.request
import uuid
from pathlib import Path
from statistics import mean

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


def request_video(client, url, prompt, seed, timeout, *, response_headers=None):
    boundary = uuid.uuid4().hex
    fields = dict(PARAMS, prompt=prompt, seed=seed)
    body = b"".join(
        f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
        for name, value in fields.items()
    ) + f"--{boundary}--\r\n".encode()
    request = urllib.request.Request(
        url, data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    start = time.perf_counter()
    with client.open(request, timeout=timeout) as response:
        data = response.read()
        elapsed = time.perf_counter() - start
        if (response.status != 200 or response.headers.get_content_type() != "video/mp4"
                or len(data) < 12 or data[4:8] != b"ftyp"):
            raise ValueError("response is not a complete MP4 with an ftyp box")
        if response_headers is not None:
            for name in ("X-Request-Id", "X-Inference-Time-S", "X-Stage-Durations"):
                response_headers[name] = response.headers.get(name)
    return data, elapsed


def verify_video(path):
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames",
         "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    if (stream["width"], stream["height"], stream["r_frame_rate"],
            int(stream["nb_read_frames"])) != (832, 480, "24/1", 121):
        raise ValueError(f"unexpected MP4 stream properties: {stream}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8099")
    parser.add_argument("--case", choices=CASES, help="Run only one case for a smoke test")
    parser.add_argument("--repeats", type=int, choices=(1, 5), default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=900)
    args = parser.parse_args()

    cases = [args.case] if args.case else CASES
    prompts = {case: (args.prompts / f"{case}.json").read_text() for case in cases}
    for prompt in prompts.values():
        json.loads(prompt)
    args.output.mkdir(parents=True, exist_ok=False)
    url = args.base_url.rstrip("/") + "/v1/videos/sync"
    (args.output / "config.json").write_text(json.dumps(
        dict(PARAMS, cases=list(cases), seed=args.seed, repeats=args.repeats, url=url),
        indent=2,
    ) + "\n")
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    averages = {}
    failures = 0
    with (args.output / "requests.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(("case", "run", "e2e_seconds", "valid", "error"))
        for case, prompt in prompts.items():
            times = []
            for run in range(1, args.repeats + 1):
                elapsed = None
                error = ""
                try:
                    data, elapsed = request_video(client, url, prompt, args.seed, args.timeout)
                    path = args.output / f"{case}_{run}.mp4"
                    path.write_bytes(data)
                    verify_video(path)
                except (OSError, ValueError, KeyError, IndexError, subprocess.CalledProcessError) as exc:
                    failures += 1
                    error = str(exc)
                else:
                    times.append(elapsed)
                writer.writerow((case, run, elapsed, not error, error))
                out.flush()
                print(case, run, f"{elapsed:.3f}s" if elapsed is not None else "-", error or "OK", flush=True)
            full_case = args.repeats == 5 and len(times) == 5
            averages[case] = mean(times[-3:]) if full_case else None
    summary = {
        "case_last_three_mean_seconds": averages,
        "overall_mean_seconds": mean(averages.values())
        if len(averages) == 3 and all(value is not None for value in averages.values()) else None,
        "failed_requests": failures,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(main())
