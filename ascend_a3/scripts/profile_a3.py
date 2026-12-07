#!/usr/bin/env python3
"""Collect Text/DiT/VAE/MP4 stage breakdown via --enable-diffusion-pipeline-profiler."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

from a3_video_utils import CASES, load_case_prompts, make_http_client, request_video_sync, verify_mp4_pyav

STAGES = {
    "text_encoder_forward_s": "LingBotVideoPipeline.text_encoder.forward",
    "dit_forward_total_s": "LingBotVideoPipeline.transformer.forward",
    "vae_decode_s": "LingBotVideoPipeline.vae.decode",
}


def extract_metrics(headers: dict[str, str | None], e2e: float) -> dict[str, float]:
    raw = json.loads(headers.get("X-Stage-Durations") or "{}")
    missing = [v for v in STAGES.values() if v not in raw]
    if missing:
        raise ValueError(f"Missing profiler stages {missing}; raw={raw}")
    server_s = float(headers.get("X-Inference-Time-S") or "nan")
    vals = {k: float(raw[v]) for k, v in STAGES.items()}
    if not all(math.isfinite(x) and x >= 0 for x in (server_s, *vals.values())):
        raise ValueError(f"Invalid timings: server_s={server_s}, vals={vals}")
    vals["other_server_s"] = round(server_s - sum(vals.values()), 4)
    vals["server_s"] = round(server_s, 4)
    vals["http_e2e_s"] = round(e2e, 4)
    return vals


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8201")
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=900)
    args = parser.parse_args()

    prompts = load_case_prompts(args.prompts, CASES)
    args.output.mkdir(parents=True, exist_ok=True)
    base = args.base_url.rstrip("/")
    url = base + "/v1/videos/sync"
    client = make_http_client()
    with client.open(base + "/v1/models", timeout=30) as resp:
        model_id = json.loads(resp.read().decode("utf-8"))["data"][0]["id"]

    per_case: dict[str, dict[str, float]] = {}
    rows_for_csv = []
    with (args.output / "requests.jsonl").open("w", encoding="utf-8") as log:
        for case in CASES:
            measured = []
            for idx in range(1, args.warmups + args.repeats + 1):
                is_warmup = idx <= args.warmups
                data, e2e, headers = request_video_sync(client, url, prompts[case], args.seed, args.timeout, model_id=model_id)
                path = args.output / f"{case}_{idx}.mp4"
                path.write_bytes(data)
                verify_mp4_pyav(path)
                metrics = extract_metrics(headers, e2e)
                rec = {"case": case, "request": idx, "warmup": is_warmup, "request_id": headers.get("X-Request-Id"), **metrics}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                if not is_warmup:
                    measured.append(metrics)
                print(case, idx, "warmup" if is_warmup else "measure", metrics, flush=True)
            per_case[case] = {k: round(mean(r[k] for r in measured), 4) for k in measured[0]}
            rows_for_csv.append({"case": case, **per_case[case]})

    overall = {k: round(mean(per_case[c][k] for c in CASES), 4) for k in next(iter(per_case.values()))}
    rows_for_csv.append({"case": "mean", **overall})
    summary = {"case_mean_seconds": per_case, "overall_mean_seconds": overall}
    (args.output / "stage_profile.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (args.output / "stage_profile.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["case", *overall.keys()]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows_for_csv)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
