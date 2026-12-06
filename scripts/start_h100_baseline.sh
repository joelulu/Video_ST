#!/usr/bin/env bash
set -euo pipefail

repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
project="${VIDEO_ST_PROJECT:-$HOME/LMM/gaohl/project/Video_ST/LingBot_910C_Competition}"
omni_env="${OMNI_ENV:-$project/.venv-omni}"
model="${MODEL_DIR:-$project/models/lingbot-video-moe-dmd-30b-a3b}"
upstream="${LINGBOT_REPO:-$project/lingbot-video}"
cuda_root="${CUDA13_ROOT:-$HOME/LLM/cuda-13.0}"
work_dir="${VIDEO_ST_SERVICE_DIR:-$project/h100-http-baseline}"

test -x "$omni_env/bin/vllm"
test -f "$model/model_index.json"
test -e "$cuda_root/compat/libcuda.so.1"

export CUDA_HOME="$cuda_root"
export PATH="$cuda_root/bin:$PATH"
export LD_LIBRARY_PATH="$cuda_root/compat:$cuda_root/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}"

mkdir -p "$work_dir"
overlay="$(mktemp -d "$work_dir/run.XXXXXX")/overlay"
"$omni_env/bin/python" "$repo/scripts/prepare_dmd_overlay.py" \
  "$upstream/lingbot_video/scheduling_dmd_student.py" "$overlay"
export PYTHONPATH="$overlay${PYTHONPATH:+:$PYTHONPATH}"

case "${LINGBOT_OFFLOAD_MODE:-layer}" in
  layer) offload_flag=--enable-layerwise-offload ;;
  module) offload_flag=--enable-cpu-offload ;;
  *) echo "LINGBOT_OFFLOAD_MODE must be layer or module" >&2; exit 2 ;;
esac

cd "$work_dir"
exec "$omni_env/bin/vllm" serve "$model" --omni \
  --host 127.0.0.1 --port "${PORT:-8099}" \
  --served-model-name lingbot-video-moe-dmd-30b-a3b \
  --model-class-name LingBotVideoPipeline \
  "$offload_flag" --vae-use-tiling "$@"
