#!/bin/bash
# ============================================================================
# GRPO+ACE 训练脚本 — Qwen3-4B + 96GB 显存
# 对齐 ace_outer_service_design.md：
# - actor 从同域 GRPO100 checkpoint 初始化
# - ACE 作为外层服务，不进入普通工具集
# - active/candidate/snapshot 三层 playbook
# - 每个 epoch 结束后做 ACE rollout collection -> reflect -> curate -> writeback
#
# 训练逻辑：
#   for epoch in 1..TOTAL_EPOCHS:
#     1. 预处理数据（注入当前 playbook）
#     2. 训练 1 epoch（resume from prev checkpoint）
#     3. 在 train_clean.jsonl 上做轻量评估 → save_log
#     4. 调用 ace/ace_update.py 更新 playbook
# ============================================================================
set -euo pipefail

# 默认关闭 xtrace，避免日志里的 "+ ..." 被误当成可执行命令复制回 shell。
# 需要详细 bash 执行轨迹时可手动：TRACE=1 bash ...
if [[ "${TRACE:-0}" == "1" ]]; then
    set -x
fi

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
VERL_ROOT="$(cd "$PROJECT_DIR/../.." && pwd)"

export PYTHONPATH="$VERL_ROOT:${PYTHONPATH:-}"
export VLLM_USE_V1="${VLLM_USE_V1:-1}"

# SwanLab 配置（可选）
export SWANLAB_API_KEY="${SWANLAB_API_KEY:-}"
export SWANLAB_MODE="${SWANLAB_MODE:-cloud}"
export SWANLAB_LOG_DIR="${SWANLAB_LOG_DIR:-$PROJECT_DIR/outputs/swanlog}"

# ── 模型路径 ──────────────────────────────────────────────────────────────────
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

DEFAULT_SFT="${MODEL_ROOT:-/path/to/models}/sft_merged/sft_v2_merged"
LOCAL_BASE="${MODEL_ROOT:-/path/to/models}/Qwen/Qwen3-4B"

if [[ -n "${ACTOR_INIT_CHECKPOINT:-}" ]]; then
    MODEL="${ACTOR_INIT_CHECKPOINT}"
elif [[ -n "$DEFAULT_GRPO100" ]]; then
    MODEL="$DEFAULT_GRPO100"
elif [[ -d "$DEFAULT_SFT" ]]; then
    MODEL="$DEFAULT_SFT"
elif [[ -d "$LOCAL_BASE" ]]; then
    MODEL="$LOCAL_BASE"
else
    MODEL="Qwen/Qwen3-4B"
fi

ACTOR_INIT_CHECKPOINT=${ACTOR_INIT_CHECKPOINT:-"$MODEL"}
ACE_SERVICE_MODEL=${ACE_SERVICE_MODEL:-"$ACTOR_INIT_CHECKPOINT"}

# ── 超参数（96GB 单卡配置）────────────────────────────────────────────────────
N_GPUS=${N_GPUS:-1}
TRAIN_BATCH=${TRAIN_BATCH:-4}
GROUP_SIZE=${GROUP_SIZE:-4}
LORA_RANK=${LORA_RANK:-32}
LORA_ALPHA=${LORA_ALPHA:-64}
LORA_TARGET_MODULES=${LORA_TARGET_MODULES:-all-linear}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-3}
TRAIN_SCENARIO_FILE=${TRAIN_SCENARIO_FILE:-train_clean.jsonl}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-1536}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-1024}
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.40}
ROLLOUT_MAX_NUM_SEQS=${ROLLOUT_MAX_NUM_SEQS:-8}
MAX_ASSISTANT_TURNS=${MAX_ASSISTANT_TURNS:-8}
# ACE 评估用多少条训练样本（太多会很慢，30 条够用）
ACE_EVAL_SIZE=${ACE_EVAL_SIZE:-30}
OUTPUT_DIR=${OUTPUT_DIR:-"$PROJECT_DIR/outputs/grpo_ace"}
ACTIVE_PLAYBOOK_PATH=${ACTIVE_PLAYBOOK_PATH:-"$OUTPUT_DIR/playbook_active.txt"}
CANDIDATE_PLAYBOOK_PATH=${CANDIDATE_PLAYBOOK_PATH:-"$OUTPUT_DIR/playbook_candidate.txt"}
PLAYBOOK_SNAPSHOT_DIR=${PLAYBOOK_SNAPSHOT_DIR:-"$OUTPUT_DIR/playbook_snapshots"}
ACE_GROUP_SIZE=${ACE_GROUP_SIZE:-4}
ACE_ROLLOUT_TEMPERATURE=${ACE_ROLLOUT_TEMPERATURE:-0.6}
ACE_EVAL_MAX_TURNS=${ACE_EVAL_MAX_TURNS:-$MAX_ASSISTANT_TURNS}
ACE_RETRIEVE_TOP_K=${ACE_RETRIEVE_TOP_K:-3}
ACE_MAX_BULLETS_PER_SCENARIO=${ACE_MAX_BULLETS_PER_SCENARIO:-6}
ACE_RETRIEVAL_MIN_SCORE=${ACE_RETRIEVAL_MIN_SCORE:-0.35}
ACE_DUPLICATE_SUPPRESSION_THRESHOLD=${ACE_DUPLICATE_SUPPRESSION_THRESHOLD:-0.85}
ACE_MIN_ADVANTAGE_GAP=${ACE_MIN_ADVANTAGE_GAP:-0.12}
ACE_MAX_REFLECTED_PAIRS=${ACE_MAX_REFLECTED_PAIRS:-16}
ACE_MAX_CANDIDATE_ADDITIONS=${ACE_MAX_CANDIDATE_ADDITIONS:-8}
ACE_MAX_PROMOTIONS=${ACE_MAX_PROMOTIONS:-4}
ACE_ACTIVE_MAX_BULLETS=${ACE_ACTIVE_MAX_BULLETS:-80}
ACE_EVAL_BASE_SEED=${ACE_EVAL_BASE_SEED:-20260401}

MAX_MODEL_LEN=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))

if [[ -n "${SWANLAB_API_KEY:-}" ]]; then
    LOGGER_BACKENDS=${LOGGER_BACKENDS:-'["console","swanlab"]'}
else
    LOGGER_BACKENDS=${LOGGER_BACKENDS:-'["console"]'}
fi

mkdir -p "$OUTPUT_DIR"
mkdir -p "$PLAYBOOK_SNAPSHOT_DIR"

# ── Epoch 循环 ────────────────────────────────────────────────────────────────
for EPOCH in $(seq 1 "$TOTAL_EPOCHS"); do
    echo ""
    echo "========================================================"
    echo "  GRPO+ACE  Epoch $EPOCH / $TOTAL_EPOCHS"
    echo "========================================================"

    # ── Step A: 预处理数据（基于 active playbook 做 selective retrieval）────
    echo "=== [Epoch $EPOCH] Step A: Preprocessing data ==="
    cd "$PROJECT_DIR"
    PREPROCESS_ARGS=(
        data/preprocess_to_parquet.py
        --scenarios data/scenarios/
        --train_file "$TRAIN_SCENARIO_FILE"
        --output data/parquet/
        --retrieve_top_k "$ACE_RETRIEVE_TOP_K"
        --max_bullets_per_scenario "$ACE_MAX_BULLETS_PER_SCENARIO"
        --retrieval_min_score "$ACE_RETRIEVAL_MIN_SCORE"
        --duplicate_suppression_threshold "$ACE_DUPLICATE_SUPPRESSION_THRESHOLD"
        --scenario_type_aware_retrieval
    )
    if [[ -f "$ACTIVE_PLAYBOOK_PATH" ]]; then
        PREPROCESS_ARGS+=(--playbook "$ACTIVE_PLAYBOOK_PATH")
    fi
    python "${PREPROCESS_ARGS[@]}"

    # ── Step B: 训练 1 epoch ─────────────────────────────────────────────────
    echo "=== [Epoch $EPOCH] Step B: GRPO training ==="
    cd "$VERL_ROOT"

    RESUME_ARGS=("trainer.resume_mode=auto")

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
        trainer.experiment_name="grpo_ace_4b_outer_service" \
        trainer.n_gpus_per_node=$N_GPUS \
        trainer.nnodes=1 \
        trainer.save_freq=999 \
        trainer.test_freq=5 \
        trainer.val_before_train=True \
        trainer.total_epochs=$EPOCH \
        trainer.default_local_dir="$OUTPUT_DIR" \
        "${RESUME_ARGS[@]}" \
        "$@"

    # ── Step C: 轻量评估 → 收集 rollout 日志 ────────────────────────────────
    echo "=== [Epoch $EPOCH] Step C: ACE eval rollout ==="
    cd "$PROJECT_DIR"

    # 从当前训练集采样一个分层子集用于 playbook 更新，避免固定命中同一批场景
    ACE_EVAL_LOG="$OUTPUT_DIR/ace_eval_ep${EPOCH}.jsonl"
    ACE_EVAL_DATA="$OUTPUT_DIR/ace_eval_subset.jsonl"
    python data/sample_jsonl.py \
        --input "data/scenarios/$TRAIN_SCENARIO_FILE" \
        --output "$ACE_EVAL_DATA" \
        --size "$ACE_EVAL_SIZE" \
        --seed "$((ACE_EVAL_BASE_SEED + EPOCH))"
    rm -f "$ACE_EVAL_LOG"

    # 找最新的 checkpoint 目录
    LATEST_CKPT=$(find "$OUTPUT_DIR" -maxdepth 1 -type d -name "global_step_*" 2>/dev/null \
        | sort -V | tail -1 || echo "")

    if [[ -n "$LATEST_CKPT" && -d "$LATEST_CKPT/actor" ]]; then
        MERGED_EVAL_MODEL="$LATEST_CKPT/actor_merged"
        if [[ ! -f "$MERGED_EVAL_MODEL/config.json" ]]; then
            echo "[ACE] Merging checkpoint for eval: $LATEST_CKPT/actor -> $MERGED_EVAL_MODEL"
            rm -rf "$MERGED_EVAL_MODEL"
            python -m verl.model_merger merge \
                --backend fsdp \
                --local_dir "$LATEST_CKPT/actor" \
                --target_dir "$MERGED_EVAL_MODEL" \
                --trust-remote-code
        fi

        if [[ -f "$MERGED_EVAL_MODEL/config.json" ]]; then
            EVAL_MODEL="$MERGED_EVAL_MODEL"
        else
            echo "[ACE] 合并 checkpoint 失败，回退到初始模型做评估"
            EVAL_MODEL="$ACTOR_INIT_CHECKPOINT"
        fi
    else
        echo "[ACE] 未找到 checkpoint，使用原始模型做评估"
        EVAL_MODEL="$ACTOR_INIT_CHECKPOINT"
    fi

    python eval/evaluate.py \
        --model "$EVAL_MODEL" \
        --test_data "$ACE_EVAL_DATA" \
        --playbook "$ACTIVE_PLAYBOOK_PATH" \
        --candidate_playbook "$CANDIDATE_PLAYBOOK_PATH" \
        --save_log "$ACE_EVAL_LOG" \
        --max_turns "$ACE_EVAL_MAX_TURNS" \
        --temperature "$ACE_ROLLOUT_TEMPERATURE" \
        --group_size "$ACE_GROUP_SIZE" \
        --retrieve_top_k "$ACE_RETRIEVE_TOP_K" \
        --max_bullets_per_scenario "$ACE_MAX_BULLETS_PER_SCENARIO" \
        --retrieval_min_score "$ACE_RETRIEVAL_MIN_SCORE" \
        --duplicate_suppression_threshold "$ACE_DUPLICATE_SUPPRESSION_THRESHOLD" \
        --scenario_type_aware_retrieval \
        --output "$OUTPUT_DIR/ace_eval_ep${EPOCH}_metrics.json" \
        || echo "[ACE] 评估失败，跳过 playbook 更新"

    # ── Step D: 更新 Playbook ────────────────────────────────────────────────
    echo "=== [Epoch $EPOCH] Step D: Update playbook ==="
    if [[ -f "$ACE_EVAL_LOG" ]]; then
        python ace/ace_update.py \
            --log "$ACE_EVAL_LOG" \
            --active_playbook "$ACTIVE_PLAYBOOK_PATH" \
            --candidate_playbook "$CANDIDATE_PLAYBOOK_PATH" \
            --snapshot_dir "$PLAYBOOK_SNAPSHOT_DIR" \
            --epoch "$EPOCH" \
            --service_model "$ACE_SERVICE_MODEL" \
            --min_advantage_gap "$ACE_MIN_ADVANTAGE_GAP" \
            --max_reflected_pairs "$ACE_MAX_REFLECTED_PAIRS" \
            --max_candidate_additions "$ACE_MAX_CANDIDATE_ADDITIONS" \
            --max_promotions "$ACE_MAX_PROMOTIONS" \
            --active_max_bullets "$ACE_ACTIVE_MAX_BULLETS"
        echo "[ACE] Active playbook updated at: $ACTIVE_PLAYBOOK_PATH"
    else
        echo "[ACE] 无评估日志，跳过本次 playbook 更新"
    fi

done

echo ""
echo "=== GRPO+ACE Training complete ==="
echo "Checkpoints: $OUTPUT_DIR"
echo "Train file: $TRAIN_SCENARIO_FILE"
echo "Active playbook: $ACTIVE_PLAYBOOK_PATH"
echo "Candidate playbook: $CANDIDATE_PLAYBOOK_PATH"
