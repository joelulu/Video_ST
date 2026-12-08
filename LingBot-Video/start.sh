#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"

MODEL_PATH="${MODEL_PATH:-/data/mllm_test/lingbot-video-moe-dmd-30b-a3b}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8099}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"
OUTPUT_DIR="${OUTPUT_DIR:-$SCRIPT_DIR/logs}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-path)
      MODEL_PATH="$2"; shift 2 ;;
    --host)
      HOST="$2"; shift 2 ;;
    --port)
      PORT="$2"; shift 2 ;;
    --output-dir)
      OUTPUT_DIR="$2"; shift 2 ;;
    *)
      if [[ -d "$1" && "$1" == /* ]]; then
        MODEL_PATH="$1"
      fi
      shift ;;
  esac
done

export MODEL_PATH HOST PORT OUTPUT_DIR
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-1800}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false

# Determine visible NPU/Die count cleanly
if [[ -n "${ASCEND_RT_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -ra _DEVS <<< "$ASCEND_RT_VISIBLE_DEVICES"
  NPROC="${#_DEVS[@]}"
else
  NPROC="$(python3 -c 'import torch_npu; print(torch.npu.device_count())' 2>/dev/null || echo 1)"
fi
if [[ "${NPROC:-1}" -gt 2 ]]; then
  # Default to 2 Dies on a single A3 card (SIO pair)
  NPROC=2
fi

cd "$SCRIPT_DIR"
export PYTHONPATH="$SCRIPT_DIR:${PYTHONPATH:-}"

if [[ "$NPROC" -eq 2 ]]; then
  exec torchrun \
    --nproc_per_node=2 \
    --master_addr="$MASTER_ADDR" \
    --master_port="$MASTER_PORT" \
    "$SCRIPT_DIR/inference.py" \
    --model-path "$MODEL_PATH" \
    --host "$HOST" \
    --port "$PORT" \
    --output-dir "$OUTPUT_DIR"
else
  exec python3 "$SCRIPT_DIR/inference.py" \
    --model-path "$MODEL_PATH" \
    --host "$HOST" \
    --port "$PORT" \
    --output-dir "$OUTPUT_DIR"
fi
