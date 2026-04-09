#!/bin/bash
# ============================================================================
# ACE Playbook 生成脚本（基于 ace-official 框架）
#
# 为 DPO+ACE 和 GRPO+ACE 方法生成 Playbook。
# 按 ACE 论文原理：
#   - Generator 用目标模型（DPO/GRPO checkpoint, 通过本地 vLLM serve）
#   - Reflector + Curator 用强模型（远程API, 如 DeepSeek-V3.1）
#   - 在训练集上跑 offline 模式，从空 Playbook 开始积累经验
#
# 前置条件：
#   1. ace-official/ 项目已部署到 ACE_PROJECT_DIR
#   2. 本地 vLLM 已 serve 目标模型（Generator用）
#   3. 远程 API key 已配置（Reflector/Curator用）
#
# 必须在 run_all_eval.sh 之前运行。
#
# 用法:
#   # 先启动 vLLM serve（另一个终端）
#   python -m vllm.entrypoints.openai.api_server \
#       --model ${MODEL_ROOT:-/path/to/models}/dpo_merged --port 8000
#
#   # 再运行本脚本
#   bash eval/generate_playbooks.sh
#
# 环境变量:
#   ACE_PROJECT_DIR  ace-official项目路径（默认: ~/ace-official）
#   MODEL_ROOT       模型根目录（默认: ${MODEL_ROOT:-/path/to/models}）
#   VLLM_PORT        vLLM服务端口（默认: 8000）
#   REFLECTOR_PROVIDER  Reflector/Curator的API provider（默认: sambanova）
#   REFLECTOR_MODEL     Reflector/Curator的模型名（默认: DeepSeek-V3.1）
# ============================================================================
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"

# ---- Configuration ----
ACE_PROJECT_DIR="${ACE_PROJECT_DIR:-${HOME}/ace-official}"
MODEL_ROOT="${MODEL_ROOT:-${MODEL_ROOT:-/path/to/models}}"
PLAYBOOK_DIR="${PLAYBOOK_DIR:-outputs/playbooks}"
VLLM_PORT="${VLLM_PORT:-8000}"
VLLM_BASE_URL="http://localhost:${VLLM_PORT}/v1"

# ACE mode and training params
ACE_MODE="${ACE_MODE:-offline}"
ACE_EPOCHS="${ACE_EPOCHS:-1}"
ACE_CURATOR_FREQ="${ACE_CURATOR_FREQ:-3}"
ACE_EVAL_STEPS="${ACE_EVAL_STEPS:-10}"
ACE_MAX_ROUNDS="${ACE_MAX_ROUNDS:-3}"

# Reflector/Curator use a stronger remote model
REFLECTOR_PROVIDER="${REFLECTOR_PROVIDER:-sambanova}"
REFLECTOR_MODEL="${REFLECTOR_MODEL:-DeepSeek-V3.1}"

mkdir -p "$PLAYBOOK_DIR"

echo "============================================"
echo "ACE Playbook Generation (ace-official)"
echo "============================================"
echo "  ACE project:     $ACE_PROJECT_DIR"
echo "  Model root:      $MODEL_ROOT"
echo "  vLLM URL:        $VLLM_BASE_URL"
echo "  Reflector:       ${REFLECTOR_PROVIDER}/${REFLECTOR_MODEL}"
echo "  Mode:            $ACE_MODE"
echo "  Output dir:      $PLAYBOOK_DIR"
echo "============================================"

# Verify ace-official exists
if [ ! -f "${ACE_PROJECT_DIR}/ace/__init__.py" ]; then
    echo "ERROR: ace-official not found at $ACE_PROJECT_DIR"
    echo "Set ACE_PROJECT_DIR to the correct path."
    exit 1
fi

# ---- Helper function: run ACE for one method ----
run_ace_playbook() {
    local METHOD_NAME="$1"
    local GENERATOR_MODEL="$2"  # model name for vLLM API
    local OUTPUT_PB="$3"

    if [ -f "$OUTPUT_PB" ]; then
        echo "${METHOD_NAME} playbook already exists: $OUTPUT_PB (skip)"
        return 0
    fi

    local SAVE_DIR="${PLAYBOOK_DIR}/${METHOD_NAME}"

    echo ""
    echo "Generating ${METHOD_NAME} Playbook..."
    echo "  Generator: vllm/${GENERATOR_MODEL}"
    echo "  Reflector: ${REFLECTOR_PROVIDER}/${REFLECTOR_MODEL}"

    # Export vLLM URL for the ACE framework
    export VLLM_BASE_URL="${VLLM_BASE_URL}"
    export VLLM_API_KEY="EMPTY"

    cd "$ACE_PROJECT_DIR"

    python -m eval.ifc_delivery.run \
        --task_name ifc \
        --mode "$ACE_MODE" \
        --api_provider "vllm,${REFLECTOR_PROVIDER}" \
        --generator_model "$GENERATOR_MODEL" \
        --reflector_model "$REFLECTOR_MODEL" \
        --curator_model "$REFLECTOR_MODEL" \
        --num_epochs "$ACE_EPOCHS" \
        --curator_frequency "$ACE_CURATOR_FREQ" \
        --eval_steps "$ACE_EVAL_STEPS" \
        --max_num_rounds "$ACE_MAX_ROUNDS" \
        --max_tokens 4096 \
        --save_path "$SAVE_DIR"

    cd "$PROJECT_DIR"

    # Find the best playbook from ACE output
    if [ -f "${SAVE_DIR}/best_playbook.txt" ]; then
        cp "${SAVE_DIR}/best_playbook.txt" "$OUTPUT_PB"
    elif [ -f "${SAVE_DIR}/final_playbook.txt" ]; then
        cp "${SAVE_DIR}/final_playbook.txt" "$OUTPUT_PB"
    else
        # Fallback: look for any playbook file
        local PB_FILE=$(find "$SAVE_DIR" -name "*playbook*" -type f | head -1)
        if [ -n "$PB_FILE" ]; then
            cp "$PB_FILE" "$OUTPUT_PB"
        else
            echo "WARNING: No playbook generated for $METHOD_NAME"
            return 1
        fi
    fi
    echo "  -> $OUTPUT_PB"
}

# ---- Generate Playbooks ----

# DPO+ACE: Generator = DPO model via vLLM
DPO_MODEL="${MODEL_ROOT}/dpo_merged"
DPO_PB="${PLAYBOOK_DIR}/dpo_ace_playbook.txt"

if [ -d "$DPO_MODEL" ]; then
    # NOTE: You must start vLLM serving this model before running.
    # The GENERATOR_MODEL name should match what vLLM reports.
    run_ace_playbook "dpo_ace" "dpo_merged" "$DPO_PB" || true
else
    echo "SKIP DPO+ACE: model not found at $DPO_MODEL"
fi

# GRPO+ACE: Generator = GRPO model via vLLM
GRPO_MODEL="${MODEL_ROOT}/grpo_merged"
GRPO_PB="${PLAYBOOK_DIR}/grpo_ace_playbook.txt"

if [ -d "$GRPO_MODEL" ]; then
    run_ace_playbook "grpo_ace" "grpo_merged" "$GRPO_PB" || true
else
    echo "SKIP GRPO+ACE: model not found at $GRPO_MODEL"
fi

# ---- Fallback: hand-written playbook ----
HANDWRITTEN="data/dpo_playbook.txt"
if [ -f "$HANDWRITTEN" ]; then
    cp "$HANDWRITTEN" "${PLAYBOOK_DIR}/handwritten_playbook.txt"
    echo ""
    echo "Copied hand-written playbook -> ${PLAYBOOK_DIR}/handwritten_playbook.txt"
fi

echo ""
echo "============================================"
echo "Playbook generation complete."
echo "  DPO+ACE:  $DPO_PB"
echo "  GRPO+ACE: $GRPO_PB"
echo ""
echo "Next: run unified evaluation"
echo "  PLAYBOOK_DPO_ACE=$DPO_PB PLAYBOOK_GRPO_ACE=$GRPO_PB \\"
echo "    GROUP_SIZE=5 TEMPERATURE=0.6 bash eval/run_all_eval.sh"
echo "============================================"
