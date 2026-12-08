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
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-2}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-600}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-180}"
export HCCL_WHITELIST_DISABLE="${HCCL_WHITELIST_DISABLE:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export NO_PROXY="${NO_PROXY:-localhost,127.0.0.1,::1}"
# V2.0 (V2_6C) default sub-15s high-fidelity runtime profile (override any var to ablate)
export LINGBOT_FAST_NORM_ROPE="${LINGBOT_FAST_NORM_ROPE:-1}"
export LINGBOT_DENSE_FP16="${LINGBOT_DENSE_FP16:-0}"
export LINGBOT_VAE_DTYPE="${LINGBOT_VAE_DTYPE:-fp16}"
export LINGBOT_VAE_FAST_OPS="${LINGBOT_VAE_FAST_OPS:-1}"
export LINGBOT_STREAMING_MP4="${LINGBOT_STREAMING_MP4:-1}"
export LINGBOT_MP4_PRESET="${LINGBOT_MP4_PRESET:-ultrafast}"
export LINGBOT_RF_FP16="${LINGBOT_RF_FP16:-1}"
export LINGBOT_RF_SKIP_LAYERS="${LINGBOT_RF_SKIP_LAYERS-}"
export LINGBOT_RF_BF16_LAYERS="${LINGBOT_RF_BF16_LAYERS:-0,1}"
export LINGBOT_RF_SPARSITY="${LINGBOT_RF_SPARSITY:-0.45,0.88,0.90,0.92,0.94,0.95,0.95,0.94}"
export LINGBOT_MOE_MODE="${LINGBOT_MOE_MODE:-hybrid_w8a8}"
export LINGBOT_HYBRID_BF16_LAYERS="${LINGBOT_HYBRID_BF16_LAYERS:-0-3,44-47}"
export LINGBOT_DMD_HIGH_NOISE_THRESHOLD="${LINGBOT_DMD_HIGH_NOISE_THRESHOLD:-0.91}"
export LINGBOT_ATTN_CACHE="${LINGBOT_ATTN_CACHE:-dmd_late3b}"
export LINGBOT_ATTN_CACHE_TAYLOR_ALPHA="${LINGBOT_ATTN_CACHE_TAYLOR_ALPHA:-0.15}"
export LINGBOT_ATTN_CACHE_INT8="${LINGBOT_ATTN_CACHE_INT8:-1}"
export LINGBOT_STEP_TOPK="${LINGBOT_STEP_TOPK:-8,8,8,6,6,6,6,8}"
export LINGBOT_LOG_STEPS="${LINGBOT_LOG_STEPS:-0}"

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
