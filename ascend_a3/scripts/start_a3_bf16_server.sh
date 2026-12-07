#!/usr/bin/env bash
set -euo pipefail

ASCEND_DIE="${ASCEND_DIE:-8}"
PORT="${PORT:-8199}"
MASTER_PORT="${MASTER_PORT:-29501}"
MODEL_DIR="${MODEL_DIR:-/data/mllm_test/lingbot-video-moe-dmd-30b-a3b}"
OVERLAY_DIR="${OVERLAY_DIR:-/data/mllm_test/joe/smoke_test/overlay}"
LOG_FILE="${LOG_FILE:-/data/mllm_test/joe/stage0_runs/server_${PORT}.log}"
PID_FILE="${PID_FILE:-/data/mllm_test/joe/stage0_runs/server_${PORT}.pid}"

test -d "$OVERLAY_DIR/vllm_omni"
test -f "$MODEL_DIR/model_index.json"
mkdir -p "$(dirname "$LOG_FILE")" "$(dirname "$PID_FILE")"

export ASCEND_RT_VISIBLE_DEVICES="$ASCEND_DIE"
export MASTER_ADDR=127.0.0.1
export MASTER_PORT="$MASTER_PORT"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export NO_PROXY=localhost,127.0.0.1,::1
export PYTHONPATH="${OVERLAY_DIR}${PYTHONPATH:+:$PYTHONPATH}"
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy || true

nohup vllm serve "$MODEL_DIR" \
  --omni \
  --model-class-name LingBotVideoPipeline \
  --served-model-name lingbot-video-moe-dmd-30b-a3b \
  --diffusion-offload-config '{"mode":"layer","components":["dit","text_encoder"],"pin_memory":false}' \
  --init-timeout 1800 \
  --stage-init-timeout 1800 \
  --vae-use-tiling \
  --vae-use-slicing \
  --default-sampling-params '{"0":{"num_frames":121,"num_inference_steps":8,"guidance_scale":1.0,"fps":24}}' \
  --host 127.0.0.1 \
  --port "$PORT" \
  "$@" \
  > "$LOG_FILE" 2>&1 < /dev/null &
echo $! > "$PID_FILE"
echo "Started server PID=$(cat "$PID_FILE") die=$ASCEND_DIE port=$PORT master_port=$MASTER_PORT log=$LOG_FILE"
