#!/bin/bash
cd ~/autodl-tmp/verl/my_experiments/grpo_ace

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python train/train_sft.py \
    --model ~/autodl-tmp/models/Qwen3-4B-Instruct-2507 \
    --data data/sft/distilled_traces_v2.jsonl \
    --output_dir outputs/sft_v2/ \
    --epochs 3 \
    --batch_size 1 \
    --grad_accum 8 \
    --max_length 1536
