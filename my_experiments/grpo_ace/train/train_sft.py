#!/usr/bin/env python3
"""
SFT 训练脚本（v2）。
使用 transformers + peft 标准SFT流程，支持 prompt masking（只对 assistant 回复计算 loss）。

用法：
    python train/train_sft.py \
        --model Qwen/Qwen3-4B-Instruct-2507 \
        --data data/sft/distilled_traces_v2.jsonl \
        --output_dir outputs/sft/ \
        --lora_r 32 \
        --epochs 3

关键改进（相对 v1）：
    1. Prompt masking: system/user/tool 部分 label 设为 -100，只对 assistant 计算 loss
    2. LoRA target_modules 改为 all-linear，与 GRPO 阶段保持一致
    3. 默认模型和数据路径对齐当前实验配置
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model, TaskType
from chat_data_utils import normalize_messages

try:
    from swanlab.integration.transformers import SwanLabCallback
    HAS_SWANLAB = True
except ImportError:
    HAS_SWANLAB = False

# 用于标记不计算 loss 的 token
IGNORE_INDEX = -100


def load_sft_samples(path: str, tokenizer, max_length=2048) -> list[dict]:
    """
    加载 SFT 轨迹，返回 input_ids + labels 列表。
    只对 assistant 回复部分计算 loss（prompt masking）。
    """
    samples = []
    skipped = 0

    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            trace = json.loads(line)
            try:
                messages = normalize_messages(trace["messages"])

                # ---- 构建带 prompt masking 的 labels ----
                # 策略：先拿完整序列的 token ids，再用逐段拼接的方式
                # 标记哪些 token 属于 assistant（需要学习），哪些是 prompt（mask 掉）。

                # 1) 完整序列
                full_text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=False
                )
                full_ids = tokenizer(
                    full_text, max_length=max_length, truncation=True
                )["input_ids"]

                # 2) 逐条消息累加，找到每条 assistant 消息的 token 边界
                labels = [IGNORE_INDEX] * len(full_ids)

                prefix_messages = []
                for msg in messages:
                    prefix_messages.append(msg)

                    if msg["role"] == "assistant":
                        # 当前 prefix（含本条 assistant）的完整文本
                        with_text = tokenizer.apply_chat_template(
                            prefix_messages, tokenize=False, add_generation_prompt=False
                        )
                        with_ids = tokenizer(
                            with_text, max_length=max_length, truncation=True
                        )["input_ids"]

                        # 不含本条 assistant 的 prefix
                        without_text = tokenizer.apply_chat_template(
                            prefix_messages[:-1], tokenize=False, add_generation_prompt=True
                        )
                        without_ids = tokenizer(
                            without_text, max_length=max_length, truncation=True
                        )["input_ids"]

                        # assistant 的 token 范围: [len(without_ids), len(with_ids))
                        start = len(without_ids)
                        end = min(len(with_ids), len(full_ids))
                        for i in range(start, end):
                            labels[i] = full_ids[i]

                # 如果整条样本没有任何 assistant token 被标记，跳过
                if all(l == IGNORE_INDEX for l in labels):
                    skipped += 1
                    scenario_id = trace.get("scenario_id", "unknown")
                    print(f"  Skip (no assistant tokens): {scenario_id}")
                    continue

                samples.append({
                    "input_ids": full_ids,
                    "labels": labels,
                })
            except Exception as e:
                skipped += 1
                scenario_id = trace.get("scenario_id", "unknown")
                print(f"  Skip malformed trace {scenario_id}: {e}")

    print(f"Loaded {len(samples)} training samples from {path} (skipped {skipped})")
    return samples


def main():
    parser = argparse.ArgumentParser(description="SFT训练（v2，带prompt masking）")
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--data", default="data/sft/distilled_traces_v2.jsonl")
    parser.add_argument("--output_dir", default="outputs/sft/")
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max_length", type=int, default=2048)
    args = parser.parse_args()

    print(f"Loading tokenizer: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading model: {args.model}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )

    # LoRA — 与 GRPO 阶段保持一致：all-linear
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules="all-linear",
        lora_dropout=0.05,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 开启 gradient checkpointing 节省显存
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    # 数据（带 prompt masking）
    print(f"Loading data: {args.data}")
    samples = load_sft_samples(args.data, tokenizer, args.max_length)
    dataset = Dataset.from_dict({
        "input_ids": [s["input_ids"] for s in samples],
        "labels": [s["labels"] for s in samples],
    })

    # 统计 assistant token 占比
    total_tokens = sum(len(s["input_ids"]) for s in samples)
    assistant_tokens = sum(
        sum(1 for l in s["labels"] if l != IGNORE_INDEX) for s in samples
    )
    print(f"Total tokens: {total_tokens}, Assistant tokens: {assistant_tokens} "
          f"({assistant_tokens / total_tokens * 100:.1f}%)")

    # 训练
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        report_to="none",
        max_grad_norm=1.0,
    )

    # SwanLab回调
    callbacks = []
    if HAS_SWANLAB:
        callbacks.append(SwanLabCallback(
            project="grpo_ace_ifc",
            experiment_name="sft_v2_prompt_masked",
            config={
                "model": args.model,
                "lora_r": args.lora_r,
                "lr": args.lr,
                "prompt_masking": True,
                "target_modules": "all-linear",
            },
        ))
        print("SwanLab callback enabled")

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer, padding=True, pad_to_multiple_of=8
        ),
        callbacks=callbacks,
    )

    print("Starting SFT training (with prompt masking)...")
    trainer.train()
    trainer.save_model(f"{args.output_dir}/checkpoint-final")
    tokenizer.save_pretrained(f"{args.output_dir}/checkpoint-final")
    print(f"SFT training complete. Model saved to {args.output_dir}/checkpoint-final")


if __name__ == "__main__":
    main()
