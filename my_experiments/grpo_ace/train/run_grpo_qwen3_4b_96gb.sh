#!/bin/bash
# ============================================================================
# 纯 GRPO 训练脚本 — Qwen3-4B + 96GB 显存
# 消融实验 1/2：不使用 ACE playbook
# ============================================================================
set -euo pipefail
set -x

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
VERL_ROOT="$(cd "$PROJECT_DIR/../.." && pwd)"

export PYTHONPATH="$VERL_ROOT:${PYTHONPATH:-}"
export VLLM_USE_V1="${VLLM_USE_V1:-1}"

# SwanLab 配置（可选）
export SWANLAB_API_KEY="${SWANLAB_API_KEY:-}"
export SWANLAB_MODE="${SWANLAB_MODE:-cloud}"
export SWANLAB_LOG_DIR="${SWANLAB_LOG_DIR:-$PROJECT_DIR/outputs/swanlog}"

# ── 模型路径 ──────────────────────────────────────────────────────────────────
# 优先使用 SFT merged 模型；如不存在则回退到本地 base 或 HF
DEFAULT_MODEL="${MODEL_ROOT:-/path/to/models}/sft_merged/sft_v2_merged"
LOCAL_BASE="${MODEL_ROOT:-/path/to/models}/Qwen/Qwen3-4B"
if [[ -d "$DEFAULT_MODEL" ]]; then
    MODEL=${MODEL:-"$DEFAULT_MODEL"}
elif [[ -d "$LOCAL_BASE" ]]; then
    MODEL=${MODEL:-"$LOCAL_BASE"}
else
    MODEL=${MODEL:-"Qwen/Qwen3-4B"}
fi

# ── 超参数（96GB 单卡配置）────────────────────────────────────────────────────
N_GPUS=${N_GPUS:-1}
TRAIN_BATCH=${TRAIN_BATCH:-4}          # 每步实际更新的 prompt 数
GROUP_SIZE=${GROUP_SIZE:-4}            # 每个 prompt 的采样数 (GRPO n)
LORA_RANK=${LORA_RANK:-32}
LORA_ALPHA=${LORA_ALPHA:-64}
LORA_TARGET_MODULES=${LORA_TARGET_MODULES:-all-linear}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-3}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-1536}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-1024}
# vLLM rollout：4B 模型 + 96GB，留约 40% 给 rollout
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.40}
ROLLOUT_MAX_NUM_SEQS=${ROLLOUT_MAX_NUM_SEQS:-8}
MAX_ASSISTANT_TURNS=${MAX_ASSISTANT_TURNS:-8}
OUTPUT_DIR=${OUTPUT_DIR:-"$PROJECT_DIR/outputs/grpo_pure"}

MAX_MODEL_LEN=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))

if [[ -n "${SWANLAB_API_KEY:-}" ]]; then
    LOGGER_BACKENDS=${LOGGER_BACKENDS:-'["console","swanlab"]'}
else
    LOGGER_BACKENDS=${LOGGER_BACKENDS:-'["console"]'}
fi

# ── Step 1: 预处理数据 ────────────────────────────────────────────────────────
echo "=== Step 1: Preprocessing data ==="
cd "$PROJECT_DIR"
python data/preprocess_to_parquet.py \
    --scenarios data/scenarios/ \
    --train_file train_clean.jsonl \
    --output data/parquet/

# ── Step 2: 启动 GRPO 训练 ────────────────────────────────────────────────────
echo "=== Step 2: Starting pure GRPO training ==="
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
    actor_rollout_ref.model.path=$MODEL \
    actor_rollout_ref.model.trust_remote_code=True \
    actor_rollout_ref.model.lora_rank=$LORA_RANK \
    actor_rollout_ref.model.lora_alpha=$LORA_ALPHA \
    actor_rollout_ref.model.target_modules=$LORA_TARGET_MODULES \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=5e-5 \
    actor_rollout_ref.actor.ppo_mini_batch_size=$TRAIN_BATCH \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$MAX_MODEL_LEN \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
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
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=$MAX_ASSISTANT_TURNS \
    actor_rollout_ref.rollout.multi_turn.tool_config_path="$PROJECT_DIR/configs/ifc_tool_config.yaml" \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$MAX_MODEL_LEN \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger="$LOGGER_BACKENDS" \
    trainer.project_name=grpo_ifc_ablation \
    trainer.experiment_name=grpo_pure_4b \
    trainer.n_gpus_per_node=$N_GPUS \
    trainer.nnodes=1 \
    trainer.save_freq=20 \
    trainer.test_freq=5 \
    trainer.val_before_train=True \
    trainer.total_epochs=$TOTAL_EPOCHS \
    trainer.default_local_dir="$OUTPUT_DIR" \
    "$@"

echo "=== Training complete ==="
echo "Checkpoints saved to: $OUTPUT_DIR"
