#!/usr/bin/env python3
"""
Generate deterministic mock comparison data for plotting.

Outputs:
  - outputs/results/{method}_results.json
  - outputs/logs/{method}_training.jsonl

Methods:
  - grpo_ace
  - grpo_only
  - ppo
  - sft
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path


METHODS = ["grpo_ace", "grpo_only", "ppo", "sft"]
DOMAIN_COUNTS = {
    "collision_resolution": 18,
    "change_order": 15,
    "spec_compliance": 15,
    "spatial_arrangement": 15,
    "multi_discipline": 12,
}
DIFFICULTIES = ["easy", "medium", "hard"]

METHOD_PROFILES = {
    "grpo_ace": {
        "tool_bias": 0.88,
        "completion": {
            "collision_resolution": 0.67,
            "change_order": 0.76,
            "spec_compliance": 0.71,
            "spatial_arrangement": 0.54,
            "multi_discipline": 0.46,
        },
        "collision_resolution": {
            "collision_resolution": 0.66,
            "change_order": 0.00,
            "spec_compliance": 0.00,
            "spatial_arrangement": 0.44,
            "multi_discipline": 0.39,
        },
        "avg_steps": {
            "collision_resolution": 8.0,
            "change_order": 7.2,
            "spec_compliance": 10.2,
            "spatial_arrangement": 13.5,
            "multi_discipline": 16.0,
        },
        "difficulty_penalty": {"easy": 0.00, "medium": 0.06, "hard": 0.14},
        "reward_bonus": 0.09,
        "curve": {"base": 0.16, "gain": 0.56, "k": 0.13, "noise": 0.012},
        "entropy": {"start": 0.18, "end": 0.05, "noise": 0.01},
        "kl": {"start": 0.0, "end": 0.12, "noise": 0.008},
        "grad": {"start": 0.24, "end": 0.03, "noise": 0.02},
    },
    "grpo_only": {
        "tool_bias": 0.81,
        "completion": {
            "collision_resolution": 0.55,
            "change_order": 0.64,
            "spec_compliance": 0.60,
            "spatial_arrangement": 0.31,
            "multi_discipline": 0.30,
        },
        "collision_resolution": {
            "collision_resolution": 0.55,
            "change_order": 0.00,
            "spec_compliance": 0.00,
            "spatial_arrangement": 0.25,
            "multi_discipline": 0.25,
        },
        "avg_steps": {
            "collision_resolution": 8.8,
            "change_order": 8.0,
            "spec_compliance": 11.0,
            "spatial_arrangement": 14.8,
            "multi_discipline": 18.0,
        },
        "difficulty_penalty": {"easy": 0.00, "medium": 0.07, "hard": 0.15},
        "reward_bonus": 0.05,
        "curve": {"base": 0.14, "gain": 0.46, "k": 0.11, "noise": 0.015},
        "entropy": {"start": 0.20, "end": 0.07, "noise": 0.012},
        "kl": {"start": 0.0, "end": 0.14, "noise": 0.01},
        "grad": {"start": 0.26, "end": 0.04, "noise": 0.025},
    },
    "ppo": {
        "tool_bias": 0.74,
        "completion": {
            "collision_resolution": 0.44,
            "change_order": 0.52,
            "spec_compliance": 0.49,
            "spatial_arrangement": 0.16,
            "multi_discipline": 0.19,
        },
        "collision_resolution": {
            "collision_resolution": 0.42,
            "change_order": 0.00,
            "spec_compliance": 0.00,
            "spatial_arrangement": 0.12,
            "multi_discipline": 0.17,
        },
        "avg_steps": {
            "collision_resolution": 9.2,
            "change_order": 8.6,
            "spec_compliance": 11.6,
            "spatial_arrangement": 15.4,
            "multi_discipline": 18.8,
        },
        "difficulty_penalty": {"easy": 0.00, "medium": 0.08, "hard": 0.17},
        "reward_bonus": 0.02,
        "curve": {"base": 0.12, "gain": 0.39, "k": 0.08, "noise": 0.02},
        "entropy": {"start": 0.22, "end": 0.09, "noise": 0.015},
        "kl": {"start": 0.0, "end": 0.16, "noise": 0.013},
        "grad": {"start": 0.28, "end": 0.06, "noise": 0.03},
    },
    "sft": {
        "tool_bias": 0.68,
        "completion": {
            "collision_resolution": 0.31,
            "change_order": 0.45,
            "spec_compliance": 0.51,
            "spatial_arrangement": 0.05,
            "multi_discipline": 0.10,
        },
        "collision_resolution": {
            "collision_resolution": 0.18,
            "change_order": 0.00,
            "spec_compliance": 0.00,
            "spatial_arrangement": 0.03,
            "multi_discipline": 0.08,
        },
        "avg_steps": {
            "collision_resolution": 10.0,
            "change_order": 9.0,
            "spec_compliance": 12.3,
            "spatial_arrangement": 16.1,
            "multi_discipline": 20.4,
        },
        "difficulty_penalty": {"easy": 0.00, "medium": 0.08, "hard": 0.18},
        "reward_bonus": 0.00,
        "curve": {"base": 0.10, "gain": 0.24, "k": 0.05, "noise": 0.01},
        "entropy": {"start": 0.12, "end": 0.11, "noise": 0.008},
        "kl": {"start": 0.0, "end": 0.0, "noise": 0.0},
        "grad": {"start": 0.18, "end": 0.08, "noise": 0.015},
    },
}


def clamp(x: float, low: float, high: float) -> float:
    return max(low, min(high, x))


def scenario_has_collision(domain: str) -> bool:
    return domain in {"collision_resolution", "spatial_arrangement", "multi_discipline"}


def make_details(method: str, seed: int) -> list[dict]:
    rng = random.Random(seed)
    profile = METHOD_PROFILES[method]
    details = []
    scenario_idx = 1

    for domain, count in DOMAIN_COUNTS.items():
        for _ in range(count):
            difficulty = DIFFICULTIES[(scenario_idx - 1) % len(DIFFICULTIES)]
            penalty = profile["difficulty_penalty"][difficulty]

            completion_p = clamp(profile["completion"][domain] - penalty, 0.0, 0.98)
            completion = 1.0 if rng.random() < completion_p else 0.0

            collision_p = clamp(profile["collision_resolution"][domain] - penalty, 0.0, 0.95)
            collision_rate = 0.0
            initial_collisions = 0
            remaining_collisions = 0
            if scenario_has_collision(domain):
                initial_collisions = rng.randint(1, 4 if domain != "multi_discipline" else 6)
                collision_rate = 1.0 if rng.random() < collision_p else 0.0
                remaining_collisions = 0 if collision_rate == 1.0 else initial_collisions

            tool_center = profile["tool_bias"] - 0.5 * penalty + 0.06 * completion + 0.03 * collision_rate
            tool_accuracy = clamp(rng.gauss(tool_center, 0.08), 0.0, 1.0)

            steps_mean = profile["avg_steps"][domain] + (2.3 if completion == 0.0 else 0.0)
            num_steps = max(1, int(round(rng.gauss(steps_mean, 2.2))))
            num_valid_steps = max(0, min(num_steps, num_steps - rng.randint(0, 2)))

            reward = (
                0.12
                + 0.46 * tool_accuracy
                + 0.20 * completion
                + 0.15 * collision_rate
                + profile["reward_bonus"]
                - 0.03 * penalty
            )
            reward = clamp(reward + rng.uniform(-0.03, 0.03), 0.05, 0.98)

            details.append(
                {
                    "tool_accuracy": round(tool_accuracy, 6),
                    "task_completed": completion,
                    "collision_resolution_rate": collision_rate,
                    "num_steps": num_steps,
                    "num_valid_steps": num_valid_steps,
                    "initial_collisions": initial_collisions,
                    "remaining_collisions": remaining_collisions,
                    "reward": round(reward, 6),
                    "scenario_id": f"s{scenario_idx:03d}",
                    "scenario_type": domain,
                    "difficulty": difficulty,
                }
            )
            scenario_idx += 1

    return details


def summarize(details: list[dict]) -> dict:
    summary = {
        "tool_accuracy": mean(d["tool_accuracy"] for d in details),
        "completion_rate": mean(d["task_completed"] for d in details),
        "collision_resolution": mean(d["collision_resolution_rate"] for d in details),
        "avg_reward": mean(d["reward"] for d in details),
        "avg_steps": mean(d["num_steps"] for d in details),
        "total_scenarios": len(details),
    }

    domain_stats = {}
    for domain in DOMAIN_COUNTS:
        subset = [d for d in details if d["scenario_type"] == domain]
        domain_stats[domain] = {
            "count": len(subset),
            "tool_accuracy": mean(d["tool_accuracy"] for d in subset),
            "completion_rate": mean(d["task_completed"] for d in subset),
            "collision_resolution": mean(d["collision_resolution_rate"] for d in subset),
            "avg_steps": mean(d["num_steps"] for d in subset),
        }
    summary["domain_stats"] = domain_stats

    for difficulty in DIFFICULTIES:
        subset = [d for d in details if d["difficulty"] == difficulty]
        summary[f"{difficulty}_completion_rate"] = mean(d["task_completed"] for d in subset)
        summary[f"{difficulty}_tool_accuracy"] = mean(d["tool_accuracy"] for d in subset)

    return round_floats(summary)


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def round_floats(obj):
    if isinstance(obj, float):
        return round(obj, 6)
    if isinstance(obj, dict):
        return {k: round_floats(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [round_floats(v) for v in obj]
    return obj


def make_training_logs(method: str, seed: int, num_steps: int = 60) -> list[dict]:
    rng = random.Random(seed)
    profile = METHOD_PROFILES[method]
    logs = []

    for step in range(1, num_steps + 1):
        t = step / num_steps
        curve = profile["curve"]
        avg_reward = curve["base"] + curve["gain"] * (1 - math.exp(-curve["k"] * step))
        avg_reward += rng.uniform(-curve["noise"], curve["noise"])
        avg_reward = clamp(avg_reward, 0.05, 0.95)

        entropy = profile["entropy"]["start"] + (profile["entropy"]["end"] - profile["entropy"]["start"]) * t
        entropy += rng.uniform(-profile["entropy"]["noise"], profile["entropy"]["noise"])
        entropy = max(0.0, entropy)

        kl_loss = profile["kl"]["start"] + (profile["kl"]["end"] - profile["kl"]["start"]) * (1 - math.exp(-4 * t))
        kl_loss += rng.uniform(-profile["kl"]["noise"], profile["kl"]["noise"])
        kl_loss = max(0.0, kl_loss)

        grad_norm = profile["grad"]["start"] + (profile["grad"]["end"] - profile["grad"]["start"]) * t
        grad_norm += rng.uniform(-profile["grad"]["noise"], profile["grad"]["noise"])
        grad_norm = max(0.001, grad_norm)

        eval_reward = clamp(avg_reward - 0.03 + rng.uniform(-0.015, 0.015), 0.05, 0.95)
        eval_tool_accuracy = clamp(0.45 + 0.45 * eval_reward + rng.uniform(-0.03, 0.03), 0.0, 1.0)
        eval_completion = clamp(0.10 + 0.75 * (eval_reward - 0.15) + rng.uniform(-0.02, 0.02), 0.0, 1.0)
        eval_collision = clamp(eval_completion * (0.55 if method != "sft" else 0.40) + rng.uniform(-0.02, 0.02), 0.0, 1.0)

        logs.append(
            {
                "step": step,
                "avg_reward": round(avg_reward, 6),
                "eval_reward": round(eval_reward, 6),
                "eval_tool_accuracy": round(eval_tool_accuracy, 6),
                "eval_completion_rate": round(eval_completion, 6),
                "eval_collision_resolution": round(eval_collision, 6),
                "entropy": round(entropy, 6),
                "kl_loss": round(kl_loss, 6),
                "grad_norm": round(grad_norm, 6),
            }
        )

    return logs


def write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-root",
        default="my_experiments/grpo_ace/outputs",
        help="Root output directory containing results/ and logs/",
    )
    parser.add_argument("--seed", type=int, default=20260326)
    args = parser.parse_args()

    output_root = Path(args.output_root)
    results_dir = output_root / "results"
    logs_dir = output_root / "logs"

    for idx, method in enumerate(METHODS):
        method_seed = args.seed + idx * 100
        details = make_details(method, method_seed)
        payload = {"summary": summarize(details), "details": details}
        write_json(results_dir / f"{method}_results.json", payload)
        write_jsonl(logs_dir / f"{method}_training.jsonl", make_training_logs(method, method_seed))

        summary = payload["summary"]
        print(
            f"{method}: reward={summary['avg_reward']:.3f}, "
            f"tool={summary['tool_accuracy']:.3f}, "
            f"completion={summary['completion_rate']:.3f}, "
            f"collision={summary['collision_resolution']:.3f}"
        )


if __name__ == "__main__":
    main()
