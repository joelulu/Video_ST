#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: bash scripts/trace_h100_dit.sh <new-trace-directory>" >&2
  exit 2
fi
command -v nsys >/dev/null || { echo "NVIDIA Nsight Systems CLI (nsys) is required" >&2; exit 1; }
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
mkdir -- "$1"
trace="$(cd -- "$1" && pwd -P)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}"
export LINGBOT_DIT_NVTX=1
export PORT="${PORT:-8099}"

exec nsys profile --trace=cuda,nvtx,osrt --sample=none \
  --cuda-graph-trace=node -o "$trace/lingbot_dit" \
  bash "$repo/scripts/start_h100_baseline.sh" --enable-diffusion-pipeline-profiler
