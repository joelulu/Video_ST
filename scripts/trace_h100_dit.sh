#!/usr/bin/env bash
set -euo pipefail

repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"

if [[ $# -eq 2 && $1 == --finish ]]; then
  trace="$(cd -- "$2" && pwd -P)"
  report="$trace/lingbot_dit.nsys-rep"
  database="$trace/lingbot_dit.sqlite"
  read -r nsys_bin < "$trace/nsys.path"
  read -r session < "$trace/nsys.session"
  if [[ ! -s "$report" ]]; then
    "$nsys_bin" stop --session="$session"
  fi
  if [[ ! -s "$report" ]]; then
    echo "Nsight did not write $report. Check the stop output and capture log." >&2
    exit 1
  fi
  if [[ ! -s "$database" ]]; then
    temp="$(mktemp -d "$trace/export.XXXXXX")"
    trap 'rm -r -- "$temp"' EXIT
    "$nsys_bin" export --type sqlite --output "$temp/lingbot_dit.sqlite" "$report"
    mv -- "$temp/lingbot_dit.sqlite" "$database"
  fi
  python3 "$repo/scripts/summarize_dit_trace.py" "$database" --output "$trace/analysis"
  exit 0
fi

if [[ $# -ne 1 ]]; then
  echo "Usage: bash scripts/trace_h100_dit.sh [--finish] <trace-directory>" >&2
  exit 2
fi
nsys_bin="$(type -P nsys)" || { echo "NVIDIA Nsight Systems CLI (nsys) is required" >&2; exit 1; }
nsys_bin="$(realpath -- "$nsys_bin")"
mkdir -- "$1"
trace="$(cd -- "$1" && pwd -P)"
session="lingbot-dit-$(date +%Y%m%d_%H%M%S)-$$"
printf '%s\n' "$session" > "$trace/nsys.session"
printf '%s\n' "$nsys_bin" > "$trace/nsys.path"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}"
export LINGBOT_DIT_NVTX=1
export PORT="${PORT:-8099}"

"$nsys_bin" start --session-new="$session" --stop-on-exit=false --sample=none -o "$trace/lingbot_dit"
printf 'After the measured request, run in a second terminal: bash %q --finish %q\n' "$repo/scripts/trace_h100_dit.sh" "$trace"
exec "$nsys_bin" launch --session="$session" -w true --trace=cuda,nvtx,osrt \
  --cuda-graph-trace=node \
  bash "$repo/scripts/start_h100_baseline.sh" --enable-diffusion-pipeline-profiler
