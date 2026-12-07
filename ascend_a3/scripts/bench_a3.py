#!/usr/bin/env python3
"""Official 3x5 HTTP E2E benchmark for LingBot-Video on Ascend A3."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from a3_video_utils import (
    CASES,
    PARAMS,
    load_case_prompts,
    make_http_client,
    query_die_hbm_mb,
    request_video_sync,
    verify_mp4_pyav,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8199")
    parser.add_argument("--die-phy-id", type=int, nargs="+", default=[8])
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--repeats", type=int, choices=(1, 5), default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=900)
    args = parser.parse_args()

    cases = [args.case] if args.case else list(CASES)
    prompts = load_case_prompts(args.prompts, cases)
    args.output.mkdir(parents=True, exist_ok=True)
    url = args.base_url.rstrip("/") + "/v1/videos/sync"
    client = make_http_client()

    with client.open(args.base_url.rstrip("/") + "/v1/models", timeout=30) as resp:
        model_id = json.loads(resp.read().decode("utf-8"))["data"][0]["id"]

    (args.output / "config.json").write_text(
        json.dumps(
            dict(PARAMS, model=model_id, cases=cases, seed=args.seed, repeats=args.repeats, url=url, die_phy_id=args.die_phy_id),
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    averages: dict[str, float | None] = {}
    peak_hbm_mb: dict[str, int] = {}
    failures = 0

    with (args.output / "requests.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(("case", "run", "e2e_seconds", "x_inference_time_s", "valid", "hbm_used_mb", "error"))
        for case in cases:
            times: list[float] = []
            for run in range(1, args.repeats + 1):
                elapsed = None
                inf_time = None
                hbm_snapshot = {}
                error = ""
                try:
                    data, elapsed, headers = request_video_sync(
                        client, url, prompts[case], args.seed, args.timeout, model_id=model_id
                    )
                    inf_time = headers.get("X-Inference-Time-S")
                    path = args.output / f"{case}_{run}.mp4"
                    path.write_bytes(data)
                    verify_mp4_pyav(path)
                    hbm_snapshot = query_die_hbm_mb(args.die_phy_id)
                    for die, mem in hbm_snapshot.items():
                        k = str(die)
                        peak_hbm_mb[k] = max(peak_hbm_mb.get(k, 0), mem["used_mb"])
                except Exception as exc:
                    failures += 1
                    error = repr(exc)
                else:
                    times.append(elapsed)
                hbm_str = ";".join(f"die{d}:{m['used_mb']}" for d, m in sorted(hbm_snapshot.items()))
                writer.writerow((case, run, f"{elapsed:.3f}" if elapsed is not None else "", inf_time or "", not error, hbm_str, error))
                out.flush()
                print(f"[{case} run={run}] e2e={elapsed:.3f}s hbm=[{hbm_str}] {error or 'OK'}" if elapsed else f"[{case} run={run}] FAILED {error}", flush=True)
            averages[case] = round(mean(times[-3:]), 3) if (args.repeats == 5 and len(times) == 5) else None

    overall = round(mean(v for v in averages.values() if v is not None), 3) if len(averages) == 3 and all(v is not None for v in averages.values()) else None
    with (args.output / "results.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(("case", "e2e_latency_seconds"))
        for case in cases:
            writer.writerow((case, averages[case] if averages[case] is not None else ""))
        if overall is not None:
            writer.writerow(("mean", overall))

    summary = {
        "model_id": model_id,
        "case_last_three_mean_seconds": averages,
        "overall_mean_seconds": overall,
        "peak_hbm_mb": peak_hbm_mb,
        "failed_requests": failures,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
