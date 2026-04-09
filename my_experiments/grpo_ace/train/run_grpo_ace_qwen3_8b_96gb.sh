#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

export MODEL="${MODEL:-${MODEL_ROOT:-/path/to/models}/Qwen/Qwen3-8B}"
export N_GPUS="${N_GPUS:-1}"
export TRAIN_BATCH="${TRAIN_BATCH:-1}"
export GROUP_SIZE="${GROUP_SIZE:-1}"
export TOTAL_EPOCHS="${TOTAL_EPOCHS:-3}"
export MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-1536}"
export MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-1024}"
export ROLLOUT_GPU_MEM_UTIL="${ROLLOUT_GPU_MEM_UTIL:-0.3}"
export ROLLOUT_MAX_NUM_SEQS="${ROLLOUT_MAX_NUM_SEQS:-2}"
export ROLLOUT_ENFORCE_EAGER="${ROLLOUT_ENFORCE_EAGER:-true}"
export TEST_FREQ="${TEST_FREQ:-5}"
export VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-false}"

"$SCRIPT_DIR/run_grpo_ace.sh" \
  trainer.test_freq="$TEST_FREQ" \
  "$@"
