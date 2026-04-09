#!/bin/bash
# ============================================================================
# 统一批量评估所有方法
#
# 用法:
#   bash eval/run_all_eval.sh                    # 默认配置
#   GROUP_SIZE=5 TEMPERATURE=0.6 bash eval/run_all_eval.sh  # 多seed采样
#   TEST_DATA=data/scenarios/unified_test.jsonl bash eval/run_all_eval.sh
# ============================================================================
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"

# ---- Configurable parameters (override via environment) ----
TEST_DATA="${TEST_DATA:-data/scenarios/unified_test.jsonl}"
GROUP_SIZE="${GROUP_SIZE:-1}"
TEMPERATURE="${TEMPERATURE:-0.0}"
MAX_TURNS="${MAX_TURNS:-16}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/results}"
LOG_DIR="${LOG_DIR:-outputs/logs}"

# ---- Model checkpoint root (AutoDL server) ----
MODEL_ROOT="${MODEL_ROOT:-${MODEL_ROOT:-/path/to/models}}"
PLAYBOOK_DIR="${PLAYBOOK_DIR:-outputs/playbooks}"

mkdir -p "$OUTPUT_DIR" "$LOG_DIR"

# ---- Method definitions ----
# Format: METHOD_NAME|CHECKPOINT_PATH|PLAYBOOK_PATH (empty if none)
#
# Checkpoint paths reference merged LoRA models on AutoDL:
#   sft_merged      = SFT baseline
#   dpo_merged      = DPO baseline
#   grpo_merged     = GRPO (w/o ACE)
#   grpo_ace_merged = GRPO+ACE
#
# DPO+ACE and GRPO+ACE use the same checkpoint as DPO/GRPO respectively,
# but inject an ACE Playbook at inference time. When no pre-trained playbook
# exists, the ACE online mode generates one from scratch (per the ACE paper).
declare -a METHODS=(
    "sft|${MODEL_ROOT}/sft_merged|"
    "dpo|${MODEL_ROOT}/dpo_merged|"
    "dpo_ace|${MODEL_ROOT}/dpo_merged|${PLAYBOOK_DPO_ACE:-${PLAYBOOK_DIR}/dpo_ace_playbook.txt}"
    "grpo|${MODEL_ROOT}/grpo_merged|"
    "grpo_ace|${MODEL_ROOT}/grpo_ace_merged|${PLAYBOOK_GRPO_ACE:-${PLAYBOOK_DIR}/grpo_ace_playbook.txt}"
)

# Optional methods (uncomment to include)
# METHODS+=("ppo|outputs/ppo/checkpoint-final|")
# METHODS+=("ace_only||outputs/ace_only/playbook.txt")  # needs API_URL

echo "============================================"
echo "Unified Evaluation Pipeline"
echo "============================================"
echo "  Test data:    $TEST_DATA"
echo "  Group size:   $GROUP_SIZE"
echo "  Temperature:  $TEMPERATURE"
echo "  Max turns:    $MAX_TURNS"
echo "  Output dir:   $OUTPUT_DIR"
echo "============================================"
echo ""

EVALUATED=0
SKIPPED=0

for entry in "${METHODS[@]}"; do
    IFS='|' read -r METHOD CHECKPOINT PLAYBOOK <<< "$entry"
    OUTPUT="${OUTPUT_DIR}/${METHOD}_results.json"
    SAVE_LOG="${LOG_DIR}/${METHOD}_rollouts.jsonl"

    # Build command
    CMD="python eval/evaluate.py"
    CMD="$CMD --test_data $TEST_DATA"
    CMD="$CMD --output $OUTPUT"
    CMD="$CMD --group_size $GROUP_SIZE"
    CMD="$CMD --temperature $TEMPERATURE"
    CMD="$CMD --max_turns $MAX_TURNS"
    CMD="$CMD --save_log $SAVE_LOG"

    # Add model or skip
    if [ -n "$CHECKPOINT" ]; then
        if [ -d "$CHECKPOINT" ] || [ -f "$CHECKPOINT" ]; then
            CMD="$CMD --model $CHECKPOINT"
        else
            echo "SKIP $METHOD: checkpoint not found at $CHECKPOINT"
            SKIPPED=$((SKIPPED + 1))
            continue
        fi
    else
        # No checkpoint: must be an API-based method
        if [ -z "${API_URL:-}" ]; then
            echo "SKIP $METHOD: no checkpoint and no API_URL set"
            SKIPPED=$((SKIPPED + 1))
            continue
        fi
        CMD="$CMD --api_url $API_URL"
        if [ -n "${API_MODEL:-}" ]; then
            CMD="$CMD --api_model $API_MODEL"
        fi
    fi

    # Add playbook if specified and exists
    if [ -n "$PLAYBOOK" ] && [ -f "$PLAYBOOK" ]; then
        CMD="$CMD --playbook $PLAYBOOK"
    fi

    echo "============================================"
    echo "Evaluating: $METHOD"
    echo "  CMD: $CMD"
    echo "============================================"

    eval $CMD

    EVALUATED=$((EVALUATED + 1))
    echo ""
done

echo "============================================"
echo "Evaluation complete: $EVALUATED methods evaluated, $SKIPPED skipped"
echo "============================================"

# ---- Collect metrics and generate outputs ----
if [ "$EVALUATED" -gt 0 ]; then
    echo "Collecting metrics and generating tables..."
    python eval/collect_metrics.py \
        --results_dir "$OUTPUT_DIR" \
        --output_dir "$OUTPUT_DIR"

    echo ""
    echo "Done! Results in $OUTPUT_DIR"
fi
