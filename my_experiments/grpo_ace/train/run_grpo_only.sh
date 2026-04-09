#!/bin/bash
# ============================================================================
# GRPO-only 基线训练（消融：无ACE）
# 与主实验相同，但不注入playbook经验
# ============================================================================
set -euo pipefail
set -x

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
VERL_ROOT="$(cd "$PROJECT_DIR/../.." && pwd)"
LOCAL_QWEN_MODEL="${MODEL_ROOT:-/path/to/models}/Qwen/Qwen3-8B"

export PYTHONPATH="$VERL_ROOT:${PYTHONPATH:-}"
export VLLM_USE_V1="${VLLM_USE_V1:-1}"

# SwanLab 配置
export SWANLAB_API_KEY="${SWANLAB_API_KEY:-}"
export SWANLAB_MODE="${SWANLAB_MODE:-cloud}"
export SWANLAB_LOG_DIR="${SWANLAB_LOG_DIR:-$PROJECT_DIR/outputs/swanlog}"

if [[ -d "$LOCAL_QWEN_MODEL" ]]; then
    DEFAULT_MODEL="$LOCAL_QWEN_MODEL"
else
    DEFAULT_MODEL="Qwen/Qwen3-8B"
fi

MODEL=${MODEL:-"$DEFAULT_MODEL"}
N_GPUS=${N_GPUS:-1}
TRAIN_BATCH=${TRAIN_BATCH:-4}
GROUP_SIZE=${GROUP_SIZE:-4}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-3}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-1536}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-1024}
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.3}
ROLLOUT_MAX_NUM_SEQS=${ROLLOUT_MAX_NUM_SEQS:-32}
OUTPUT_DIR=${OUTPUT_DIR:-"$PROJECT_DIR/outputs/grpo_only"}

if [[ -n "${SWANLAB_API_KEY:-}" ]]; then
    LOGGER_BACKENDS=${LOGGER_BACKENDS:-'["console","swanlab"]'}
else
    LOGGER_BACKENDS=${LOGGER_BACKENDS:-'["console"]'}
fi

MAX_MODEL_LEN=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))

if [[ "$MODEL" == *"Qwen3.5"* || "$MODEL" == *"qwen3_5"* ]]; then
    echo "ERROR: current vLLM rollout does not support Qwen3.5 in this setup."
    echo "Please switch to a supported text model such as Qwen3-8B or Qwen2.5-7B-Instruct."
    exit 1
fi

# 预处理（不注入playbook）
cd "$PROJECT_DIR"
python data/preprocess_to_parquet.py \
    --scenarios data/scenarios/ \
    --output data/parquet_no_ace/

cd "$VERL_ROOT"

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files="$PROJECT_DIR/data/parquet_no_ace/train.parquet" \
    data.val_files="$PROJECT_DIR/data/parquet_no_ace/eval.parquet" \
    data.train_batch_size=$TRAIN_BATCH \
    data.val_batch_size=$TRAIN_BATCH \
    data.max_prompt_length=$MAX_PROMPT_LENGTH \
    data.max_response_length=$MAX_RESPONSE_LENGTH \
    data.return_raw_chat=True \
    data.trust_remote_code=True \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    reward.custom_reward_function.path="$PROJECT_DIR/reward/ifc_reward.py" \
    reward.custom_reward_function.name=compute_score \
    actor_rollout_ref.model.path=$MODEL \
    actor_rollout_ref.model.trust_remote_code=True \
    actor_rollout_ref.model.lora_rank=32 \
    actor_rollout_ref.model.lora_alpha=64 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.optim.lr=5e-5 \
    actor_rollout_ref.actor.ppo_mini_batch_size=$TRAIN_BATCH \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$MAX_MODEL_LEN \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=$ROLLOUT_GPU_MEM_UTIL \
    actor_rollout_ref.rollout.n=$GROUP_SIZE \
    actor_rollout_ref.rollout.max_model_len=$MAX_MODEL_LEN \
    actor_rollout_ref.rollout.max_num_batched_tokens=$MAX_MODEL_LEN \
    actor_rollout_ref.rollout.max_num_seqs=$ROLLOUT_MAX_NUM_SEQS \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$MAX_MODEL_LEN \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=8 \
    actor_rollout_ref.rollout.multi_turn.tool_config_path="$PROJECT_DIR/configs/ifc_tool_config.yaml" \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$MAX_MODEL_LEN \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger="$LOGGER_BACKENDS" \
    trainer.project_name=grpo_ace_ifc \
    trainer.experiment_name=grpo_only_baseline \
    trainer.n_gpus_per_node=$N_GPUS \
    trainer.nnodes=1 \
    trainer.save_freq=20 \
    trainer.test_freq=5 \
    trainer.total_epochs=$TOTAL_EPOCHS \
    trainer.default_local_dir="$OUTPUT_DIR" \
    "$@"
