#!/usr/bin/env python3
"""
将 LoRA adapter 合并到 base model，输出完整模型用于评估。

用法：
    python train/merge_lora.py \
        --base_model ~/autodl-tmp/models/Qwen3-4B-Instruct-2507 \
        --adapter outputs/sft_v2/checkpoint-final \
        --output outputs/sft_v2/merged
"""

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


def main():
    parser = argparse.ArgumentParser(description="合并 LoRA adapter 到 base model")
    parser.add_argument("--base_model", required=True, help="Base model 路径")
    parser.add_argument("--adapter", required=True, help="LoRA adapter 路径（checkpoint-final）")
    parser.add_argument("--output", required=True, help="合并后模型输出路径")
    args = parser.parse_args()

    print(f"Loading base model: {args.base_model}")
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )

    print(f"Loading LoRA adapter: {args.adapter}")
    model = PeftModel.from_pretrained(model, args.adapter)

    print("Merging LoRA weights...")
    model = model.merge_and_unload()

    print(f"Saving merged model to: {args.output}")
    model.save_pretrained(args.output)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    tokenizer.save_pretrained(args.output)

    print("Done!")


if __name__ == "__main__":
    main()
