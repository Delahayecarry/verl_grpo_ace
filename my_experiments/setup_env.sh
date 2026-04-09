#!/bin/bash
# ============================================================
# verl 单卡训练环境一键安装脚本 (vLLM 后端)
# 参考官方 scripts/install_vllm_sglang_mcore.sh
# 全部使用 uv 管理
# ============================================================
set -euxo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_DIR"

PYTHON=""
PIP=""

setup_venv() {
    if [ ! -d ".venv" ]; then
        uv venv --python 3.10
    fi
    PYTHON="$PROJECT_DIR/.venv/bin/python"
    PIP="uv pip install --python ${PYTHON}"
}

echo "============================================"
echo "[1/6] 环境诊断"
echo "============================================"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || echo "WARN: nvidia-smi 不可用"
uv --version || { echo "ERROR: uv 未安装"; exit 1; }

echo "============================================"
echo "[2/6] 创建 .venv 并安装 vLLM (会拉取正确的 torch)"
echo "============================================"
setup_venv
${PIP} --no-cache-dir "vllm==0.11.0"

echo "============================================"
echo "[3/6] 安装基础依赖包"
echo "============================================"
${PIP} "transformers>=4.48,<5" accelerate datasets peft \
    "numpy<2.0.0" "pyarrow>=15.0.0" pandas "tensordict>=0.8.0,<=0.10.0,!=0.9.0" torchdata \
    "ray[default]" codetiming hydra-core pylatexenc wandb dill pybind11 liger-kernel \
    tensorboard packaging swanlab "math-verify"

${PIP} "nvidia-ml-py>=12.560.30" "optree>=0.13.0" "pydantic>=2.9" "grpcio>=1.62.1"

# 安装 verl 本体（可编辑模式，不带 extras 避免冲突）
${PIP} --no-build-isolation --no-deps -e .

echo "============================================"
echo "[4/6] 安装 FlashAttention (预编译 wheel)"
echo "============================================"

# 检测环境
PYTHON_VER=$($PYTHON -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
TORCH_VERSION=$($PYTHON -c "import torch; print(torch.__version__)")
TORCH_MAJOR_MINOR=$(echo ${TORCH_VERSION} | sed 's/\([0-9]*\.[0-9]*\).*/\1/')
CXX11_ABI=$($PYTHON -c "import torch; print('TRUE' if torch._C._GLIBCXX_USE_CXX11_ABI else 'FALSE')")
CP_TAG="cp${PYTHON_VER//./}"

echo "Python:    ${PYTHON_VER} (${CP_TAG})"
echo "PyTorch:   ${TORCH_VERSION}"
echo "CXX11 ABI: ${CXX11_ABI}"

# 构造 wheel 文件名
FA_VERSION="2.8.3"
FA_WHEEL="flash_attn-${FA_VERSION}+cu12torch${TORCH_MAJOR_MINOR}cxx11abi${CXX11_ABI}-${CP_TAG}-${CP_TAG}-linux_x86_64.whl"
FA_URL="https://github.com/Dao-AILab/flash-attention/releases/download/v${FA_VERSION}/${FA_WHEEL}"

MIRRORS=(
    "https://mirror.ghproxy.com/${FA_URL}"
    "https://ghgo.xyz/${FA_URL}"
    "https://github.moeyy.xyz/${FA_URL}"
    "https://gh.ddlc.top/${FA_URL}"
    "https://ghfast.top/${FA_URL}"
    "https://gh-proxy.com/${FA_URL}"
    "${FA_URL}"
)

FA_LOCAL="/tmp/${FA_WHEEL}"
DOWNLOADED=0

if [ -f "${FA_LOCAL}" ]; then
    echo "已存在: ${FA_LOCAL}, 跳过下载"
    DOWNLOADED=1
fi

if [ ${DOWNLOADED} -eq 0 ]; then
    for mirror in "${MIRRORS[@]}"; do
        echo "尝试下载: ${mirror}"
        if wget -nv -O "${FA_LOCAL}" "${mirror}" --timeout=60 --tries=3; then
            DOWNLOADED=1
            echo "下载成功"
            break
        else
            echo "下载失败，尝试下一个镜像..."
            rm -f "${FA_LOCAL}"
        fi
    done
fi

if [ ${DOWNLOADED} -eq 1 ] && [ -f "${FA_LOCAL}" ]; then
    ${PIP} --no-cache-dir "${FA_LOCAL}"
    echo "flash-attn 安装成功"
else
    echo "WARN: 无法下载 flash-attn wheel (${FA_WHEEL})"
    echo "可手动下载放到 /tmp/ 后重新运行此脚本"
fi

echo "============================================"
echo "[5/6] 验证安装"
echo "============================================"

$PYTHON -c "
import sys
print(f'Python:        {sys.version}')

import torch
print(f'PyTorch:       {torch.__version__}')
print(f'CUDA:          {torch.version.cuda}')
print(f'GPU available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU name:      {torch.cuda.get_device_name(0)}')
    print(f'GPU memory:    {torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f} GB')

import transformers
print(f'Transformers:  {transformers.__version__}')
assert int(transformers.__version__.split('.')[0]) < 5, 'transformers must be < 5.0'

try:
    import flash_attn
    print(f'FlashAttn:     {flash_attn.__version__}')
except ImportError:
    print(f'FlashAttn:     NOT INSTALLED')

import vllm
print(f'vLLM:          {vllm.__version__}')

import ray
print(f'Ray:           {ray.__version__}')

try:
    import swanlab
    print(f'SwanLab:       {swanlab.__version__}')
except:
    print(f'SwanLab:       not installed')

import datasets
print(f'Datasets:      {datasets.__version__}')

import verl
print(f'verl:          installed')

print()
print('All checks passed!')
"

echo "============================================"
echo "[6/6] 安装完成"
echo "============================================"
echo ""
echo "接下来:"
echo "  1. 准备数据:  cd ~/verl && bash my_experiments/shared/preprocess_gsm8k.sh /root/data/gsm8k_raw"
echo "  2. 下载模型:  hfd_source Qwen/Qwen2.5-0.5B-Instruct --local-dir ~/models/Qwen2.5-0.5B-Instruct"
echo "  3. 开始训练:  bash my_experiments/gsm8k_tool/run_vllm_12gb.sh 2>&1 | tee /tmp/train.log"
echo ""
