#!/usr/bin/env python3
"""
DPO 基线训练脚本。
使用 trl 库的 DPOTrainer。
偏好数据从GRPO-only的rollout结果中构造（高奖励 vs 低奖励轨迹）。

用法：
    # 1. 先用GRPO-only跑出rollout数据
    # 2. 构造偏好对
    python train/train_dpo.py --generate_pairs \
        --rollouts outputs/grpo_only/rollouts.jsonl \
        --pairs_output data/dpo/preference_pairs.jsonl

    # 3. 训练DPO
    python train/train_dpo.py \
        --model Qwen/Qwen3-14B-Instruct \
        --data data/dpo/preference_pairs.jsonl \
        --output_dir outputs/dpo/
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from chat_data_utils import normalize_messages


try:
    from swanlab.integration.transformers import SwanLabCallback
    HAS_SWANLAB = True
except ImportError:
    HAS_SWANLAB = False


def generate_preference_pairs(rollouts_path: str, output_path: str):
    """
    从GRPO rollout结果构造DPO偏好对。
    同一个scenario的高reward轨迹为chosen，低reward轨迹为rejected。
    """
    # 按scenario分组
    by_scenario = {}
    with open(rollouts_path) as f:
        for line in f:
            if not line.strip():
                continue
            rollout = json.loads(line)
            sid = rollout.get("scenario_id", "unknown")
            by_scenario.setdefault(sid, []).append(rollout)

    pairs = []
    for sid, rollouts in by_scenario.items():
        if len(rollouts) < 2:
            continue
        rollouts.sort(key=lambda r: r.get("reward", 0), reverse=True)
        best = rollouts[0]
        worst = rollouts[-1]
        if best.get("reward", 0) > worst.get("reward", 0):
            pairs.append({
                "scenario_id": sid,
                "chosen": best.get("messages", []),
                "rejected": worst.get("messages", []),
                "chosen_reward": best.get("reward", 0),
                "rejected_reward": worst.get("reward", 0),
            })

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for pair in pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")
    print(f"Generated {len(pairs)} preference pairs -> {output_path}")


def train_dpo(args):
    """DPO训练"""
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer
    from peft import LoraConfig, TaskType

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, trust_remote_code=True
    )

    # 加载偏好数据
    raw = []
    with open(args.data) as f:
        for line in f:
            if line.strip():
                raw.append(json.loads(line))

    # 转为DPO格式
    dpo_data = []
    for pair in raw:
        chosen_messages = normalize_messages(pair["chosen"])
        rejected_messages = normalize_messages(pair["rejected"])
        chosen_text = tokenizer.apply_chat_template(chosen_messages, tokenize=False)
        rejected_text = tokenizer.apply_chat_template(rejected_messages, tokenize=False)
        # DPO需要prompt + chosen/rejected
        # 简单处理：prompt为第一轮user message
        prompt = ""
        for msg in chosen_messages:
            if msg.get("role") == "user":
                prompt = msg.get("content") or ""
                break
        dpo_data.append({
            "prompt": prompt,
            "chosen": chosen_text,
            "rejected": rejected_text,
        })

    dataset = Dataset.from_list(dpo_data)

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
    )

    training_args = DPOConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=5e-6,
        warmup_ratio=0.1,
        bf16=True,
        beta=args.beta,
        logging_steps=10,
        save_strategy="epoch",
        report_to="none",
    )

    callbacks = []
    if HAS_SWANLAB:
        callbacks.append(SwanLabCallback(
            project="grpo_ace_ifc",
            experiment_name="dpo_baseline",
            config={"model": args.model, "beta": args.beta},
        ))

    trainer = DPOTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=lora_config,
        callbacks=callbacks,
    )

    trainer.train()
    trainer.save_model(f"{args.output_dir}/checkpoint-final")
    tokenizer.save_pretrained(f"{args.output_dir}/checkpoint-final")
    print(f"DPO training complete. Saved to {args.output_dir}/checkpoint-final")


def main():
    parser = argparse.ArgumentParser(description="DPO基线训练")
    parser.add_argument("--generate_pairs", action="store_true", help="生成偏好对模式")
    parser.add_argument("--rollouts", default=None, help="rollout结果文件（生成偏好对用）")
    parser.add_argument("--pairs_output", default="data/dpo/preference_pairs.jsonl")
    parser.add_argument("--model", default="Qwen/Qwen3-14B-Instruct")
    parser.add_argument("--data", default="data/dpo/preference_pairs.jsonl")
    parser.add_argument("--output_dir", default="outputs/dpo/")
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--beta", type=float, default=0.1)
    args = parser.parse_args()

    if args.generate_pairs:
        if not args.rollouts:
            print("ERROR: --rollouts required for --generate_pairs")
            sys.exit(1)
        generate_preference_pairs(args.rollouts, args.pairs_output)
    else:
        train_dpo(args)


if __name__ == "__main__":
    main()
