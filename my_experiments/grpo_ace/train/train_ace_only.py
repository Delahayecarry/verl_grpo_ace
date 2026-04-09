#!/usr/bin/env python3
"""
ACE-only 基线训练脚本。
模型权重冻结，不做梯度更新。仅通过ACE积累经验改善上下文。
对应论文引用的 Training-Free GRPO 思路。

用法：
    python train/train_ace_only.py \
        --model Qwen/Qwen3-14B-Instruct \
        --scenarios data/scenarios/train.jsonl \
        --output_dir outputs/ace_only/
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from env.simulated_ifc import SimulatedIFCEnv
from env.scenarios import load_jsonl, batch_scenarios
from ace.playbook import Playbook
from ace.reflector import Reflector
from ace.curator import Curator
from reward.ifc_reward import compute_reward

try:
    import swanlab
    HAS_SWANLAB = True
except ImportError:
    HAS_SWANLAB = False


def run_ace_only(args):
    """ACE-only: 用frozen model跑rollout，仅更新playbook"""

    try:
        from vllm import LLM, SamplingParams
    except ImportError:
        print("ERROR: vllm not installed")
        sys.exit(1)

    scenarios = load_jsonl(args.scenarios)
    playbook = Playbook(f"{args.output_dir}/playbook.txt")
    reflector = Reflector()
    curator = Curator()

    print(f"Loading frozen model: {args.model}")
    llm = LLM(model=args.model, trust_remote_code=True)
    sampling_params = SamplingParams(temperature=0.7, max_tokens=2048)

    def model_fn(prompt: str) -> str:
        outputs = llm.generate([prompt], sampling_params)
        return outputs[0].outputs[0].text

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    log_file = open(f"{args.output_dir}/training.jsonl", "w")

    # SwanLab 初始化
    if HAS_SWANLAB:
        swanlab.init(
            project="grpo_ace_ifc",
            experiment_name="ace_only_baseline",
            config={
                "model": args.model,
                "epochs": args.epochs,
                "method": "ace_only",
                "scenario_count": len(scenarios),
            },
        )

    for epoch in range(args.epochs):
        print(f"\n=== Epoch {epoch+1}/{args.epochs} ===")
        epoch_rewards = []

        for step, scenario in enumerate(scenarios):
            env = SimulatedIFCEnv(scenario)

            # 构建带playbook的prompt
            system_prompt = _build_prompt(playbook.retrieve_for_prompt(), scenario)
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": scenario["query"]},
            ]

            # 用frozen model做rollout
            trajectory = _rollout(llm, sampling_params, messages, env)
            reward = compute_reward(trajectory, env)
            metrics = env.compute_metrics()
            epoch_rewards.append(reward)

            # ACE更新（核心）：reflector分析 → curator更新playbook
            env_feedback = f"reward={reward:.3f}, completed={metrics['task_completed']}"

            reflection_text, bullet_tags = reflector.reflect_on_trajectory(
                question=scenario["query"],
                trajectory=trajectory,
                predicted_metrics=metrics,
                ground_truth=json.dumps(scenario.get("optimal_actions", []), ensure_ascii=False),
                environment_feedback=env_feedback,
                bullets_used=playbook.retrieve_for_prompt(),
                model_fn=model_fn,
                use_ground_truth=True,
            )

            if bullet_tags:
                playbook.update_bullet_counts(bullet_tags)

            # Curator每5步执行一次
            if (step + 1) % 5 == 0:
                curator.curate(
                    playbook=playbook,
                    recent_reflection=reflection_text,
                    question_context=scenario["query"],
                    current_step=step + 1,
                    total_samples=len(scenarios),
                    model_fn=model_fn,
                )

            # 日志
            log_entry = {
                "epoch": epoch + 1,
                "step": step + 1,
                "scenario_id": scenario["id"],
                "reward": reward,
                "avg_reward": sum(epoch_rewards) / len(epoch_rewards),
                "playbook_size": playbook.get_stats()["total_bullets"],
                **metrics,
            }
            log_file.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
            log_file.flush()

            # SwanLab 打点
            global_step = epoch * len(scenarios) + step + 1
            if HAS_SWANLAB:
                swanlab.log({
                    "train/reward": reward,
                    "train/avg_reward": sum(epoch_rewards) / len(epoch_rewards),
                    "train/tool_accuracy": metrics["tool_accuracy"],
                    "train/task_completed": metrics["task_completed"],
                    "train/collision_resolution_rate": metrics["collision_resolution_rate"],
                    "train/playbook_size": playbook.get_stats()["total_bullets"],
                    "train/num_steps": metrics["num_steps"],
                }, step=global_step)

            if (step + 1) % 10 == 0:
                avg = sum(epoch_rewards) / len(epoch_rewards)
                print(f"  Step {step+1}/{len(scenarios)}: avg_reward={avg:.3f}, "
                      f"playbook_size={playbook.get_stats()['total_bullets']}")

        # Epoch结束，剪枝
        removed = playbook.prune()
        playbook.save()
        avg = sum(epoch_rewards) / len(epoch_rewards)
        print(f"Epoch {epoch+1}: avg_reward={avg:.3f}, pruned={removed}")

    log_file.close()
    playbook.save()
    if HAS_SWANLAB:
        swanlab.finish()
    print(f"\nACE-only complete. Playbook: {args.output_dir}/playbook.txt")


def _build_prompt(playbook_text: str, scenario: dict) -> str:
    return f"""你是一个数字交付智能决策体。通过工具调用解决BIM构件冲突和合规问题。

## 可用工具
- query_entity / modify_property / check_collision / query_specification

## 历史操作经验
{playbook_text}

## 约束
- 修改必须满足规范要求
- 修改后验证碰撞是否消除
- 用最少步骤完成"""


def _rollout(llm, sampling_params, messages, env, max_turns=8):
    """简化的rollout循环"""
    trajectory = []
    for _ in range(max_turns):
        prompt = "\n".join(
            f"<|{m['role']}|>\n{m.get('content', '')}" for m in messages
        ) + "\n<|assistant|>\n"

        outputs = llm.generate([prompt], sampling_params)
        text = outputs[0].outputs[0].text

        # 尝试解析tool call
        tool_call = _parse_tool_call(text)
        if tool_call is None:
            break

        name, params = tool_call
        result = env.execute(name, params)
        trajectory.append({
            "tool": name,
            "params": params,
            "result": result,
            "valid": env.action_log[-1]["valid"],
        })

        messages.append({"role": "assistant", "content": text})
        messages.append({
            "role": "tool",
            "name": name,
            "content": json.dumps(result, ensure_ascii=False),
        })

    return trajectory


def _parse_tool_call(text):
    import re
    patterns = [
        r'"name"\s*:\s*"(\w+)".*?"arguments"\s*:\s*(\{[^}]+\})',
        r'<tool_call>\s*\{.*?"name"\s*:\s*"(\w+)".*?"arguments"\s*:\s*(\{.*?\})\s*\}',
    ]
    for pat in patterns:
        m = re.search(pat, text, re.DOTALL)
        if m:
            try:
                return m.group(1), json.loads(m.group(2))
            except json.JSONDecodeError:
                continue
    return None


def main():
    parser = argparse.ArgumentParser(description="ACE-only基线（无梯度更新）")
    parser.add_argument("--model", default="Qwen/Qwen3-14B-Instruct")
    parser.add_argument("--scenarios", default="data/scenarios/train.jsonl")
    parser.add_argument("--output_dir", default="outputs/ace_only/")
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()

    run_ace_only(args)


if __name__ == "__main__":
    main()
