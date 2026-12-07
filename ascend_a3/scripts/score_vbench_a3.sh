#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ${1:-} == --help ]]; then
  echo "Usage: bash ascend_a3/scripts/score_vbench_a3.sh <generation-output-dir>"
  echo "Optional: EVAL_ROOT, ASCEND_RT_VISIBLE_DEVICES, MAX_NUM_WORKERS"
  if [[ ${1:-} == --help ]]; then exit 0; fi
  exit 2
fi

eval_root="$(cd -- "${EVAL_ROOT:-/data/mllm_test/joe/eval_vbench}" && pwd -P)"
run="$(cd -- "$1" && pwd -P)"
cd "$eval_root/AISBench"

unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy || true
export NO_PROXY=localhost,127.0.0.1,::1
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-12}"
export VBENCH_CACHE_DIR="${VBENCH_CACHE_DIR:-$eval_root/cache/vbench}"
export HF_HOME="${HF_HOME:-$eval_root/cache/huggingface}"
export TORCH_HOME="${TORCH_HOME:-$eval_root/cache/torch}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$eval_root/cache}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

score="$(mktemp -d "$run/scoring.XXXXXX")"
git rev-parse HEAD > "$score/aisbench_commit.txt"
printf 'Scoring directory: %s (ASCEND_RT_VISIBLE_DEVICES=%s)\n' "$score" "$ASCEND_RT_VISIBLE_DEVICES"

"$eval_root/.venv/bin/python3" - "$run" "$score" <<'PY'
import json
import os
import sys
from pathlib import Path

run, score = map(Path, sys.argv[1:])
metadata = run / "VBench_kmeans_info_0.01.json"
rows = json.loads(metadata.read_text(encoding="utf-8"))
videos = run / "videos"
expected = {f"{row['prompt_en']}-0.mp4" for row in rows}
actual = {p.name for p in videos.glob("*.mp4") if p.is_file() and p.stat().st_size}
if len(rows) != 11 or len(expected) != 11 or expected != actual:
    raise SystemExit(f"Video mismatch: missing {sorted(expected - actual)}, extra {sorted(actual - expected)}")

dimensions = sorted({dim for row in rows for dim in row["dimension"]})
if len(dimensions) != 16:
    raise SystemExit(f"Expected 16 dimensions, got {dimensions}")
(score / "dimensions.json").write_text(json.dumps(dimensions) + "\n", encoding="utf-8")

template = Path("ais_bench/configs/vbench_examples/eval_vbench_standard.py").read_text(encoding="utf-8")
replacements = {
    'DATA_PATH = ""': f"DATA_PATH = {str(videos)!r}",
    'VBENCH_CACHE_DIR = ""': f"VBENCH_CACHE_DIR = {os.environ['VBENCH_CACHE_DIR']!r}",
    "load_ckpt_from_local=True,": f"load_ckpt_from_local=True,\n    full_json_dir={str(metadata)!r},",
    "for dim in VBENCH_DEFAULT_DIMENSIONS": f"for dim in {dimensions!r}",
}
for original, replacement in replacements.items():
    if template.count(original) != 1:
        raise SystemExit(f"Unexpected AISBench Standard template: {original!r}")
    template = template.replace(original, replacement)

(score / "eval_mini01.py").write_text(template, encoding="utf-8")
print(f"Verified {len(actual)} videos covering {len(dimensions)} dimensions")
PY

"$eval_root/.venv/bin/ais_bench" "$score/eval_mini01.py" \
  -m eval --max-num-workers "${MAX_NUM_WORKERS:-1}" -w "$score/work" \
  2>&1 | tee "$score/evaluate.log"

"$eval_root/.venv/bin/python3" - "$run" "$score" <<'PY'
import csv
import json
import math
import shutil
import sys
from pathlib import Path

run, score = map(Path, sys.argv[1:])
summaries = sorted((score / "work").glob("*/summary/summary_*.csv"))
if len(summaries) != 1:
    raise SystemExit(f"Expected one AISBench summary CSV under {score / 'work'}, got {len(summaries)}")

dimensions = json.loads((score / "dimensions.json").read_text(encoding="utf-8"))
required = [f"vbench_{dim}" for dim in dimensions]
totals = ["vbench_quality", "vbench_semantic", "vbench_total"]
with summaries[0].open(encoding="utf-8-sig", newline="") as stream:
    reader = csv.DictReader(stream, skipinitialspace=True)
    results = {row["dataset"]: row["vbench_eval"] for row in reader}

parsed = {}
for name in required + totals:
    try:
        val = float(results[name])
        if math.isfinite(val):
            parsed[name] = val
            continue
    except (KeyError, TypeError, ValueError):
        pass
    raise SystemExit(f"Missing or invalid score for {name} in {summaries[0]}")

shutil.copy2(summaries[0], run / "vbench_16dim.csv")
(run / "vbench_16dim.json").write_text(json.dumps({
    "aisbench_commit": (score / "aisbench_commit.txt").read_text().strip(),
    "vbench_quality": parsed["vbench_quality"],
    "vbench_semantic": parsed["vbench_semantic"],
    "vbench_total": parsed["vbench_total"],
    "dimensions": {dim: parsed[f"vbench_{dim}"] for dim in dimensions},
}, indent=2) + "\n", encoding="utf-8")

for name in totals:
    print(f"{name} {parsed[name]}")
print(f"Saved: {run / 'vbench_16dim.csv'} and {run / 'vbench_16dim.json'}")
PY
