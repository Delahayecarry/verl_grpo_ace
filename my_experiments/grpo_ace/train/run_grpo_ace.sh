#!/bin/bash
# ============================================================================
# GRPO+ACE 主实验训练脚本
# 使用verl的多轮tool calling + 自定义IFC Tool
# ============================================================================
set -euo pipefail
set -x

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
VERL_ROOT="$(cd "$PROJECT_DIR/../.." && pwd)"
LOCAL_QWEN_MODEL="${MODEL_ROOT:-/path/to/models}/Qwen/Qwen3-8B"
DEFAULT_GRPO100=""
for CANDIDATE in \
    "${MODEL_ROOT:-/path/to/models}/grpo100_actor" \
    "${MODEL_ROOT:-/path/to/models}/grpo_100/actor" \
    "$PROJECT_DIR/outputs/grpo100/global_step_100/actor"
do
    if [[ -d "$CANDIDATE" ]]; then
        DEFAULT_GRPO100="$CANDIDATE"
        break
    fi
done

export PYTHONPATH="$VERL_ROOT:${PYTHONPATH:-}"
export VLLM_USE_V1="${VLLM_USE_V1:-1}"

# SwanLab 配置
export SWANLAB_API_KEY="${SWANLAB_API_KEY:-}"
export SWANLAB_MODE="${SWANLAB_MODE:-cloud}"
export SWANLAB_LOG_DIR="${SWANLAB_LOG_DIR:-$PROJECT_DIR/outputs/swanlog}"

# 默认参数
if [[ -n "${ACTOR_INIT_CHECKPOINT:-}" ]]; then
    DEFAULT_MODEL="$ACTOR_INIT_CHECKPOINT"
elif [[ -n "$DEFAULT_GRPO100" ]]; then
    DEFAULT_MODEL="$DEFAULT_GRPO100"
elif [[ -d "$LOCAL_QWEN_MODEL" ]]; then
    DEFAULT_MODEL="$LOCAL_QWEN_MODEL"
else
    DEFAULT_MODEL="Qwen/Qwen3-8B"
fi

MODEL=${MODEL:-"$DEFAULT_MODEL"}
ACTOR_INIT_CHECKPOINT=${ACTOR_INIT_CHECKPOINT:-"$MODEL"}
N_GPUS=${N_GPUS:-1}
TRAIN_BATCH=${TRAIN_BATCH:-4}
LORA_RANK=${LORA_RANK:-32}
LORA_ALPHA=${LORA_ALPHA:-64}
LORA_TARGET_MODULES=${LORA_TARGET_MODULES:-all-linear}
LORA_EXCLUDE_MODULES=${LORA_EXCLUDE_MODULES:-}
FREEZE_VISION_TOWER=${FREEZE_VISION_TOWER:-false}
GROUP_SIZE=${GROUP_SIZE:-4}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-3}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-1536}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-1024}
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.3}
ROLLOUT_MAX_NUM_SEQS=${ROLLOUT_MAX_NUM_SEQS:-32}
ROLLOUT_ENFORCE_EAGER=${ROLLOUT_ENFORCE_EAGER:-false}
VAL_BEFORE_TRAIN=${VAL_BEFORE_TRAIN:-true}
OUTPUT_DIR=${OUTPUT_DIR:-"$PROJECT_DIR/outputs/grpo_ace"}
ACTIVE_PLAYBOOK_PATH=${ACTIVE_PLAYBOOK_PATH:-""}
ACE_RETRIEVE_TOP_K=${ACE_RETRIEVE_TOP_K:-3}
ACE_MAX_BULLETS_PER_SCENARIO=${ACE_MAX_BULLETS_PER_SCENARIO:-6}
ACE_RETRIEVAL_MIN_SCORE=${ACE_RETRIEVAL_MIN_SCORE:-0.35}
ACE_DUPLICATE_SUPPRESSION_THRESHOLD=${ACE_DUPLICATE_SUPPRESSION_THRESHOLD:-0.85}

if [[ -n "${SWANLAB_API_KEY:-}" ]]; then
    LOGGER_BACKENDS=${LOGGER_BACKENDS:-'["console","swanlab"]'}
else
    LOGGER_BACKENDS=${LOGGER_BACKENDS:-'["console"]'}
fi

MAX_MODEL_LEN=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))
EXTRA_MODEL_ARGS=()

if [[ -n "$LORA_EXCLUDE_MODULES" ]]; then
    EXTRA_MODEL_ARGS+=("actor_rollout_ref.model.exclude_modules=$LORA_EXCLUDE_MODULES")
fi



# 1. 预处理数据为parquet
echo "=== Step 1: Preprocessing data ==="
cd "$PROJECT_DIR"
PREPROCESS_ARGS=(
    data/preprocess_to_parquet.py
    --scenarios data/scenarios/
    --output data/parquet/
    --retrieve_top_k "$ACE_RETRIEVE_TOP_K"
    --max_bullets_per_scenario "$ACE_MAX_BULLETS_PER_SCENARIO"
    --retrieval_min_score "$ACE_RETRIEVAL_MIN_SCORE"
    --duplicate_suppression_threshold "$ACE_DUPLICATE_SUPPRESSION_THRESHOLD"
    --scenario_type_aware_retrieval
)
if [[ -n "$ACTIVE_PLAYBOOK_PATH" && -f "$ACTIVE_PLAYBOOK_PATH" ]]; then
    PREPROCESS_ARGS+=(--playbook "$ACTIVE_PLAYBOOK_PATH")
fi
python "${PREPROCESS_ARGS[@]}"

# 2. 启动GRPO训练
echo "=== Step 2: Starting GRPO+ACE training ==="
cd "$VERL_ROOT"

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files="$PROJECT_DIR/data/parquet/train.parquet" \
    data.val_files="$PROJECT_DIR/data/parquet/eval.parquet" \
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
    actor_rollout_ref.model.path=$ACTOR_INIT_CHECKPOINT \
    actor_rollout_ref.model.trust_remote_code=True \
    actor_rollout_ref.model.lora_rank=$LORA_RANK \
    actor_rollout_ref.model.lora_alpha=$LORA_ALPHA \
    actor_rollout_ref.model.target_modules=$LORA_TARGET_MODULES \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.optim.lr=5e-5 \
    actor_rollout_ref.actor.ppo_mini_batch_size=$TRAIN_BATCH \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$MAX_MODEL_LEN \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.freeze_vision_tower=$FREEZE_VISION_TOWER \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$MAX_MODEL_LEN \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=$ROLLOUT_GPU_MEM_UTIL \
    actor_rollout_ref.rollout.n=$GROUP_SIZE \
    actor_rollout_ref.rollout.max_model_len=$MAX_MODEL_LEN \
    actor_rollout_ref.rollout.max_num_batched_tokens=$MAX_MODEL_LEN \
    actor_rollout_ref.rollout.max_num_seqs=$ROLLOUT_MAX_NUM_SEQS \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=$ROLLOUT_ENFORCE_EAGER \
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
    trainer.experiment_name=grpo_ace \
    trainer.n_gpus_per_node=$N_GPUS \
    trainer.nnodes=1 \
    trainer.save_freq=20 \
    trainer.test_freq=5 \
    trainer.val_before_train=$VAL_BEFORE_TRAIN \
    trainer.total_epochs=$TOTAL_EPOCHS \
    trainer.default_local_dir="$OUTPUT_DIR" \
    "${EXTRA_MODEL_ARGS[@]}" \
    "$@"

echo "=== Training complete ==="
echo "Checkpoints saved to: $OUTPUT_DIR"
