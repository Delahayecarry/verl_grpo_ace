#!/bin/bash
# ============================================================================
# PPO 基线训练
# 注意：PPO需要Critic网络，显存约为GRPO的2倍，推荐80G A100
# ============================================================================
set -x

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
VERL_ROOT="$(cd "$PROJECT_DIR/../.." && pwd)"

# SwanLab 配置
export SWANLAB_API_KEY="${SWANLAB_API_KEY:-}"
export SWANLAB_MODE="${SWANLAB_MODE:-cloud}"
export SWANLAB_LOG_DIR="${SWANLAB_LOG_DIR:-$PROJECT_DIR/outputs/swanlog}"

MODEL=${MODEL:-"Qwen/Qwen3-14B-Instruct"}
N_GPUS=${N_GPUS:-1}
TRAIN_BATCH=${TRAIN_BATCH:-8}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-3}
OUTPUT_DIR=${OUTPUT_DIR:-"$PROJECT_DIR/outputs/ppo"}

cd "$PROJECT_DIR"
python data/preprocess_to_parquet.py \
    --scenarios data/scenarios/ \
    --output data/parquet_no_ace/

cd "$VERL_ROOT"

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=gae \
    data.train_files="$PROJECT_DIR/data/parquet_no_ace/train.parquet" \
    data.val_files="$PROJECT_DIR/data/parquet_no_ace/eval.parquet" \
    data.train_batch_size=$TRAIN_BATCH \
    data.max_prompt_length=2048 \
    data.max_response_length=2048 \
    data.return_raw_chat=True \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    actor_rollout_ref.model.path=$MODEL \
    actor_rollout_ref.model.lora_rank=32 \
    actor_rollout_ref.model.lora_alpha=64 \
    actor_rollout_ref.actor.optim.lr=5e-5 \
    actor_rollout_ref.actor.ppo_mini_batch_size=$TRAIN_BATCH \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.02 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=8 \
    actor_rollout_ref.rollout.multi_turn.tool_config_path="$PROJECT_DIR/configs/ifc_tool_config.yaml" \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    critic.model.path=$MODEL \
    critic.model.lora_rank=16 \
    critic.model.enable_gradient_checkpointing=True \
    critic.optim.lr=1e-5 \
    critic.ppo_micro_batch_size_per_gpu=1 \
    algorithm.use_kl_in_reward=False \
    algorithm.gamma=0.99 \
    algorithm.lam=0.95 \
    trainer.critic_warmup=0 \
    trainer.logger='["console","swanlab"]' \
    trainer.project_name=grpo_ace_ifc \
    trainer.experiment_name=ppo_baseline \
    trainer.n_gpus_per_node=$N_GPUS \
    trainer.nnodes=1 \
    trainer.save_freq=20 \
    trainer.test_freq=5 \
    trainer.total_epochs=$TOTAL_EPOCHS \
    trainer.default_local_dir="$OUTPUT_DIR" \
    "$@"
