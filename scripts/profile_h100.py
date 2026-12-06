#!/usr/bin/env python3
"""Profile sequential LingBot requests using vLLM-Omni's sync video response."""
import argparse
import json
import math
import urllib.request
from pathlib import Path
from statistics import mean

from bench_baseline import CASES, PARAMS, request_video, verify_video

STAGES = {
    "text_encoder_forward_s": "LingBotVideoPipeline.text_encoder.forward",
    "dit_forward_total_s": "LingBotVideoPipeline.transformer.forward",
    "vae_decode_s": "LingBotVideoPipeline.vae.decode",
}


def timing_metrics(headers, e2e):
    raw = json.loads(headers.get("X-Stage-Durations") or "{}")
    missing = [stage for stage in STAGES.values() if stage not in raw]
    if missing:
        raise ValueError(
            f"Missing profiler stages: {', '.join(missing)}. "
            f"Start Omni with --enable-diffusion-pipeline-profiler. Raw stages: {raw}"
        )
    server = float(headers.get("X-Inference-Time-S") or "nan")
    stages = {name: float(raw[key]) for name, key in STAGES.items()}
    if not all(math.isfinite(value) and value >= 0 for value in (server, *stages.values())):
        raise ValueError(f"Invalid server timing: {server}, {stages}")
    return {
        **stages,
        "other_server_s": server - sum(stages.values()),
        "server_s": server,
        "http_e2e_s": e2e,
        "http_minus_server_s": e2e - server,
    }, raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8099")
    parser.add_argument("--case", choices=CASES, help="Run one case instead of all three")
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=900)
    args = parser.parse_args()
    if args.warmups < 0 or args.repeats < 1:
        parser.error("--warmups must be non-negative and --repeats must be positive")

    cases = (args.case,) if args.case else CASES
    prompts = {case: (args.prompts / f"{case}.json").read_text() for case in cases}
    for prompt in prompts.values():
        json.loads(prompt)

    url = args.base_url.rstrip("/") + "/v1/videos/sync"
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    args.output.mkdir(parents=True, exist_ok=False)
    config = dict(PARAMS, cases=list(cases), url=url, seed=args.seed,
                  warmups_per_case=args.warmups, measured_per_case=args.repeats)
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    per_case = {}
    with (args.output / "requests.jsonl").open("w") as log:
        for case, prompt in prompts.items():
            measured = []
            for index in range(1, args.warmups + args.repeats + 1):
                warmup = index <= args.warmups
                headers = {}
                data, e2e = request_video(client, url, prompt, args.seed, args.timeout,
                                          response_headers=headers)
                values, raw = timing_metrics(headers, e2e)
                path = args.output / f"{case}_{index}.mp4"
                path.write_bytes(data)
                verify_video(path)
                record = dict(case=case, request=index, warmup=warmup,
                              request_id=headers.get("X-Request-Id"), raw_stage_durations=raw, **values)
                log.write(json.dumps(record) + "\n")
                log.flush()
                if not warmup:
                    measured.append(values)
                print(
                    case, index, "warmup" if warmup else "measure",
                    " ".join(f"{name}={value:.3f}" for name, value in values.items()),
                    flush=True,
                )
            per_case[case] = {name: mean(row[name] for row in measured) for name in measured[0]}

    summary = {
        "case_mean_seconds": per_case,
        "overall_mean_seconds": {name: mean(row[name] for row in per_case.values())
                                 for name in next(iter(per_case.values()))},
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
