#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REF_ROOT="/data/mllm_test/joe/Video_ST/V1_A3_ref/LingBot-Video"
MODEL_DIR="${MODEL_DIR:-/data/mllm_test/lingbot-video-moe-dmd-30b-a3b}"
OUTPUT_DIR="${OUTPUT_DIR:-/data/mllm_test/joe/Video_ST/experiments/exp02_v1_a3_ref/outputs}"
PORT="${PORT:-8200}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-10,11}"
export LINGBOT_MASTER_PORT="${LINGBOT_MASTER_PORT:-29502}"
export LINGBOT_ALLOW_NON_8099=1

if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
  set +u
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  set -u
elif [[ -f /usr/local/Ascend/cann/set_env.sh ]]; then
  set +u
  source /usr/local/Ascend/cann/set_env.sh
  set -u
fi
if [[ -f /usr/local/Ascend/nnal/atb/set_env.sh ]]; then
  set +u
  source /usr/local/Ascend/nnal/atb/set_env.sh
  set -u
fi
if [[ -x /usr/local/python3.12.13/bin/python3 ]]; then
  export PATH="/usr/local/python3.12.13/bin:$PATH"
  export LD_LIBRARY_PATH="/usr/local/python3.12.13/lib:${LD_LIBRARY_PATH:-}"
fi

export MODEL_DIR OUTPUT_DIR
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-600}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-180}"
export HCCL_WHITELIST_DISABLE="${HCCL_WHITELIST_DISABLE:-1}"
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-2}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$REF_ROOT:/vllm-workspace/vllm-omni:${PYTHONPATH:-}"

# Grand Champion w7_hybrid12_hyper_rf95 defaults from start_dual.sh
export LINGBOT_DUAL_MOE_MODE="${LINGBOT_DUAL_MOE_MODE:-sp2_hybrid}"
export LINGBOT_HYBRID_BF16_LAYERS="${LINGBOT_HYBRID_BF16_LAYERS:-0-5,42-47}"
export LINGBOT_FUSED_ROUTER="${LINGBOT_FUSED_ROUTER:-1}"
export LINGBOT_ATTN_CACHE="${LINGBOT_ATTN_CACHE:-hyper}"
export LINGBOT_ATTN_CACHE_INT8="${LINGBOT_ATTN_CACHE_INT8:-0}"
case "${LINGBOT_ATTN_CACHE,,}" in
  safe|fast|ultra|hyper)
    export LINGBOT_ATTN_CACHE_TAYLOR_ALPHA="${LINGBOT_ATTN_CACHE_TAYLOR_ALPHA:-0.25}" ;;
  *)
    export LINGBOT_ATTN_CACHE_TAYLOR_ALPHA="${LINGBOT_ATTN_CACHE_TAYLOR_ALPHA:-0.0}" ;;
esac
if [[ -v LINGBOT_RF_STEP_SPARSITY || ! -v LINGBOT_RAINFUSION_STEP_SPARSITY ]]; then
  export LINGBOT_RF_STEP_SPARSITY="${LINGBOT_RF_STEP_SPARSITY-0.0,0.88,0.90,0.92,0.94,0.95,0.95,0.95}"
fi
export LINGBOT_VAE_SP2="${LINGBOT_VAE_SP2:-1}"
export LINGBOT_VAE_TURBO="${LINGBOT_VAE_TURBO:-0}"
export LINGBOT_VAE_SPLIT="${LINGBOT_VAE_SPLIT:-width}"
export LINGBOT_VAE_PIXEL_TRANSPORT="${LINGBOT_VAE_PIXEL_TRANSPORT:-yuv}"
export LINGBOT_DUAL_WARMUP_REQUESTS="${LINGBOT_DUAL_WARMUP_REQUESTS:-1}"

mkdir -p "$OUTPUT_DIR" "$REF_ROOT/logs"
cd "$REF_ROOT"
exec python3 "$REF_ROOT/inference_dual.py" --model-dir "$MODEL_DIR" --port "$PORT"
