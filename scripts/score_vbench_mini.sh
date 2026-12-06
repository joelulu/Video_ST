#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ${1:-} == --help ]]; then
  echo "Usage: bash scripts/score_vbench_mini.sh <generation-output-dir>"
  echo "Optional: VIDEO_ST_PROJECT, VBENCH_ROOT, CUDA_VISIBLE_DEVICES"
  if [[ ${1:-} == --help ]]; then exit 0; fi
  exit 2
fi

project="${VIDEO_ST_PROJECT:-$HOME/LMM/gaohl/project/Video_ST/LingBot_910C_Competition}"
eval_root="$(cd -- "${VBENCH_ROOT:-$project/eval_vbench}" && pwd -P)"
run="$(cd -- "$1" && pwd -P)"
cd "$eval_root/AISBench"

unset LD_LIBRARY_PATH CUDA_HOME CUDA_PATH
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}"
export VBENCH_CACHE_DIR="${VBENCH_CACHE_DIR:-$eval_root/cache/vbench}"
export HF_HOME="${HF_HOME:-$eval_root/cache/huggingface}"
export TORCH_HOME="${TORCH_HOME:-$eval_root/cache/torch}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$eval_root/cache}"

score="$(mktemp -d "$run/scoring.XXXXXX")"
git rev-parse HEAD > "$score/aisbench_commit.txt"
printf 'Scoring directory: %s\n' "$score"

"$eval_root/.venv/bin/python" - "$run" "$score" <<'PY'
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
    raise SystemExit(f"Expected the 16 dimensions of the 1% set, got {dimensions}")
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
  -m eval --max-num-workers 1 -w "$score/work" \
  2>&1 | tee "$score/evaluate.log"

"$eval_root/.venv/bin/python" - "$score" <<'PY'
import csv
import json
import math
import sys
from pathlib import Path

score = Path(sys.argv[1])
summaries = sorted((score / "work").glob("*/summary/summary_*.csv"))
if len(summaries) != 1:
    raise SystemExit(f"Expected one AISBench summary CSV under {score / 'work'}, got {len(summaries)}")
dimensions = json.loads((score / "dimensions.json").read_text(encoding="utf-8"))
required = [f"vbench_{dim}" for dim in dimensions]
totals = ["vbench_quality", "vbench_semantic", "vbench_total"]
with summaries[0].open(encoding="utf-8-sig", newline="") as stream:
    reader = csv.DictReader(stream, skipinitialspace=True)
    results = {row["dataset"]: row["vbench_eval"] for row in reader}
for name in required + totals:
    try:
        if math.isfinite(float(results[name])):
            continue
    except (KeyError, TypeError, ValueError):
        pass
    raise SystemExit(f"Missing or invalid score for {name} in {summaries[0]}")
for name in totals:
    print(f"{name} {results[name]}")
print(f"Summary CSV: {summaries[0]}")
PY
