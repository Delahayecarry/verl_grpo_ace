#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

export MODEL="${MODEL:-${MODEL_ROOT:-/path/to/models}/Qwen/Qwen3.5-9B}"
export N_GPUS="${N_GPUS:-1}"
export TRAIN_BATCH="${TRAIN_BATCH:-4}"
export FREEZE_VISION_TOWER="${FREEZE_VISION_TOWER:-true}"
export LORA_TARGET_MODULES="${LORA_TARGET_MODULES:-[\"q_proj\",\"k_proj\",\"v_proj\",\"o_proj\"]}"
export LORA_EXCLUDE_MODULES="${LORA_EXCLUDE_MODULES:-.*visual.*}"
export GROUP_SIZE="${GROUP_SIZE:-4}"
export TOTAL_EPOCHS="${TOTAL_EPOCHS:-3}"
export MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-1536}"
export MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-1024}"
export ROLLOUT_GPU_MEM_UTIL="${ROLLOUT_GPU_MEM_UTIL:-0.3}"
export ROLLOUT_MAX_NUM_SEQS="${ROLLOUT_MAX_NUM_SEQS:-32}"

"$SCRIPT_DIR/run_grpo_ace.sh" "$@"
