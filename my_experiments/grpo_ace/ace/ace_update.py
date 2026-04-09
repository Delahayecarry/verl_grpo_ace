#!/usr/bin/env python3
"""
ACE outer-service updater.

Consumes group rollout logs from evaluate.py, applies bullet credit updates to the
active playbook, reflects on best/worst rollout pairs, and writes new rules through
the candidate -> promoted two-stage store.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ace.curator import Curator
from ace.playbook import PlaybookStore
from ace.prompt_builder import format_retrieved_bullets
from ace.reflector import Reflector


def load_log_entries(log_path: str) -> list[dict]:
    path = Path(log_path)
    if not path.exists():
        return []
    entries = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                entries.append(json.loads(line))
    return entries


def _entry_reward(entry: dict) -> float:
    if "reward" in entry:
        return float(entry["reward"])
    metrics = entry.get("metrics", {})
    return float(metrics.get("reward", 0.0))


def _entry_group_advantage(entry: dict) -> float:
    if "grpo_advantage" in entry:
        return float(entry["grpo_advantage"])
    if "group_advantage_proxy" in entry:
        return float(entry["group_advantage_proxy"])
    if "group_advantage" in entry:
        return float(entry["group_advantage"])
    metrics = entry.get("metrics", {})
    if "grpo_advantage" in metrics:
        return float(metrics["grpo_advantage"])
    if "group_advantage_proxy" in metrics:
        return float(metrics["group_advantage_proxy"])
    return float(metrics.get("group_advantage", 0.0))


def _entry_group_advantage_source(entry: dict) -> str:
    if "group_advantage_source" in entry:
        return str(entry["group_advantage_source"])
    metrics = entry.get("metrics", {})
    return str(metrics.get("group_advantage_source", "unknown"))


def _normalize_bullet_ref(ref: dict) -> dict | None:
    if not isinstance(ref, dict):
        return None
    bullet_id = ref.get("id")
    if not bullet_id:
        return None
    store = ref.get("store") or ref.get("source_store") or "active"
    if store not in {"active", "candidate"}:
        store = "active"
    return {"id": bullet_id, "store": store}


def _entry_retrieved_bullet_refs(entry: dict) -> list[dict]:
    metrics = entry.get("metrics", {})

    refs = entry.get("retrieved_bullet_refs")
    if refs is None:
        refs = metrics.get("retrieved_bullet_refs")
    if refs:
        normalized = [_normalize_bullet_ref(ref) for ref in refs]
        return [ref for ref in normalized if ref is not None]

    split_refs = []
    active_ids = entry.get("retrieved_active_bullet_ids")
    if active_ids is None:
        active_ids = metrics.get("retrieved_active_bullet_ids")
    for bullet_id in active_ids or []:
        split_refs.append({"id": bullet_id, "store": "active"})

    candidate_ids = entry.get("retrieved_candidate_bullet_ids")
    if candidate_ids is None:
        candidate_ids = metrics.get("retrieved_candidate_bullet_ids")
    for bullet_id in candidate_ids or []:
        split_refs.append({"id": bullet_id, "store": "candidate"})
    if split_refs:
        return split_refs

    bullet_ids = entry.get("retrieved_bullet_ids")
    if bullet_ids is None:
        bullet_ids = metrics.get("retrieved_bullet_ids")
    return [{"id": bullet_id, "store": "active"} for bullet_id in (bullet_ids or [])]


def _entry_metrics(entry: dict) -> dict:
    metrics = dict(entry.get("metrics", {}))
    for key in [
        "tool_accuracy",
        "task_completed",
        "collision_resolution_rate",
        "num_steps",
        "reward",
    ]:
        if key in entry and key not in metrics:
            metrics[key] = entry[key]
    return metrics


def _entry_trajectory(entry: dict) -> list[dict]:
    if "trajectory" in entry:
        return entry["trajectory"]
    metrics = entry.get("metrics", {})
    return metrics.get("trajectory", [])


def select_contrastive_pairs(
    log_entries: list[dict],
    *,
    min_advantage_gap: float = 0.12,
    max_pairs: int = 16,
) -> list[dict]:
    by_scenario: dict[str, list[dict]] = defaultdict(list)
    for entry in log_entries:
        scenario_id = entry.get("scenario_id")
        if scenario_id:
            by_scenario[scenario_id].append(entry)

    per_type_pairs: dict[str, list[dict]] = defaultdict(list)
    for scenario_id, entries in by_scenario.items():
        if len(entries) < 2:
            continue

        sorted_entries = sorted(
            entries,
            key=lambda item: (_entry_group_advantage(item), _entry_reward(item)),
            reverse=True,
        )
        best = sorted_entries[0]
        worst = sorted_entries[-1]
        gap = _entry_group_advantage(best) - _entry_group_advantage(worst)
        if gap < min_advantage_gap:
            continue

        pair = {
            "scenario_id": scenario_id,
            "scenario_type": best.get("scenario_type", "unknown"),
            "query": best.get("query") or best.get("messages", [{}])[0].get("content", ""),
            "constraints": best.get("constraints", "none"),
            "retrieved_bullets": best.get("retrieved_bullets", []),
            "group_advantage_source": _entry_group_advantage_source(best),
            "best": best,
            "worst": worst,
            "advantage_gap": gap,
        }
        per_type_pairs[pair["scenario_type"]].append(pair)

    selected: list[dict] = []
    for scenario_type, pairs in per_type_pairs.items():
        pairs.sort(key=lambda item: item["advantage_gap"], reverse=True)
        if pairs:
            selected.append(pairs[0])

    if len(selected) < max_pairs:
        leftovers = []
        selected_ids = {item["scenario_id"] for item in selected}
        for pairs in per_type_pairs.values():
            leftovers.extend(pairs)
        leftovers.sort(key=lambda item: item["advantage_gap"], reverse=True)
        for pair in leftovers:
            if pair["scenario_id"] in selected_ids:
                continue
            selected.append(pair)
            selected_ids.add(pair["scenario_id"])
            if len(selected) >= max_pairs:
                break

    selected.sort(key=lambda item: item["advantage_gap"], reverse=True)
    return selected[:max_pairs]


def build_active_bullet_feedback(
    log_entries: list[dict],
    *,
    success_advantage_gate: float = 0.10,
    failure_advantage_gate: float = -0.10,
    tool_accuracy_gate: float = 0.80,
) -> list[dict]:
    bullet_tags = []
    for entry in log_entries:
        bullet_refs = _entry_retrieved_bullet_refs(entry)
        if not bullet_refs:
            continue

        advantage = _entry_group_advantage(entry)
        metrics = _entry_metrics(entry)
        tool_accuracy = float(metrics.get("tool_accuracy", 0.0))
        task_completed = float(metrics.get("task_completed", 0.0))
        collision_resolution = float(metrics.get("collision_resolution_rate", 0.0))
        trajectory = _entry_trajectory(entry)
        has_invalid_call = any(not step.get("valid", True) for step in trajectory)

        tag = None
        if (
            advantage >= success_advantage_gate
            and task_completed >= 1.0
            and tool_accuracy >= tool_accuracy_gate
            and collision_resolution >= 0.8
            and not has_invalid_call
        ):
            tag = "helpful"
        elif advantage <= failure_advantage_gate or has_invalid_call:
            tag = "harmful"

        if tag is None:
            continue

        for bullet_ref in bullet_refs:
            bullet_tags.append(
                {
                    "id": bullet_ref["id"],
                    "store": bullet_ref["store"],
                    "tag": tag,
                }
            )
    return bullet_tags


def _heuristic_reflect(pair: dict) -> list[dict]:
    best_metrics = _entry_metrics(pair["best"])
    worst_metrics = _entry_metrics(pair["worst"])
    best_sequence = " -> ".join(step.get("tool", "unknown") for step in _entry_trajectory(pair["best"]))
    worst_sequence = " -> ".join(step.get("tool", "unknown") for step in _entry_trajectory(pair["worst"]))

    insights = []
    if best_sequence:
        insights.append(
            {
                "content": (
                    f"当处理 {pair['scenario_type']} 类场景时，应该优先采用高优势工具序列："
                    f"{best_sequence}，并在结束前做闭环验证。"
                ),
                "type": "success_pattern",
                "section": "strategies_and_insights",
            }
        )

    if worst_sequence and worst_sequence != best_sequence:
        insights.append(
            {
                "content": (
                    f"当处理 {pair['scenario_type']} 类场景时，不应该重复沿用低优势工具序列："
                    f"{worst_sequence}，尤其当 tool_accuracy={worst_metrics.get('tool_accuracy', 0):.2f} "
                    f"且 task_completed={worst_metrics.get('task_completed', 0):.2f} 时。"
                ),
                "type": "failure_pattern",
                "section": "common_mistakes_to_avoid",
            }
        )

    return insights[:3]


def _build_model_fn(model_path: str, temperature: float):
    try:
        from vllm import LLM, SamplingParams

        llm = LLM(model=model_path, trust_remote_code=True)
        sampling_params = SamplingParams(temperature=temperature, max_tokens=1024)

        def _model_fn(prompt: str) -> str:
            outputs = llm.generate([prompt], sampling_params)
            return outputs[0].outputs[0].text

        return "vllm", _model_fn
    except Exception:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        model.eval()

        def _model_fn(prompt: str) -> str:
            model_inputs = tokenizer(prompt, return_tensors="pt")
            model_inputs = {key: value.to(model.device) for key, value in model_inputs.items()}
            generate_kwargs = {
                "max_new_tokens": 1024,
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": tokenizer.eos_token_id,
                "do_sample": temperature > 0,
            }
            if temperature > 0:
                generate_kwargs["temperature"] = temperature
            with torch.no_grad():
                outputs = model.generate(**model_inputs, **generate_kwargs)
            generated = outputs[0][model_inputs["input_ids"].shape[1] :]
            return tokenizer.decode(generated, skip_special_tokens=True)

        return "transformers", _model_fn


def reflect_pairs(
    pairs: list[dict],
    *,
    model_fn=None,
) -> list[dict]:
    reflector = Reflector()
    all_insights = []
    for pair in pairs:
        retrieved_bullets_text = format_retrieved_bullets(pair.get("retrieved_bullets", [])) or "(none)"
        if model_fn is not None:
            insights = reflector.contrastive_reflect(
                best_trajectory=_entry_trajectory(pair["best"]),
                worst_trajectory=_entry_trajectory(pair["worst"]),
                best_reward=_entry_reward(pair["best"]),
                worst_reward=_entry_reward(pair["worst"]),
                query=pair["query"],
                model_fn=model_fn,
                scenario_type=pair["scenario_type"],
                constraints=pair.get("constraints", "none"),
                retrieved_bullets=retrieved_bullets_text,
                best_metrics=_entry_metrics(pair["best"]),
                worst_metrics=_entry_metrics(pair["worst"]),
                best_group_advantage=_entry_group_advantage(pair["best"]),
                worst_group_advantage=_entry_group_advantage(pair["worst"]),
                group_advantage_source=pair.get("group_advantage_source", "unknown"),
            )
        else:
            insights = _heuristic_reflect(pair)
        all_insights.extend(insights)
    return all_insights


def main():
    parser = argparse.ArgumentParser(description="ACE outer-service update from rollout logs")
    parser.add_argument("--log", required=True, help="evaluate.py --save_log 生成的 JSONL")
    parser.add_argument("--playbook", default="", help="兼容旧接口：等价于 --active_playbook")
    parser.add_argument("--active_playbook", default="", help="active playbook 路径")
    parser.add_argument("--candidate_playbook", default="", help="candidate playbook 路径")
    parser.add_argument("--snapshot_dir", default="", help="snapshot 输出目录")
    parser.add_argument("--epoch", type=int, default=0, help="当前 epoch")
    parser.add_argument("--service_model", default="", help="冻结的 ACE service model 路径")
    parser.add_argument("--temperature", type=float, default=0.2, help="Reflector service model 温度")
    parser.add_argument("--min_advantage_gap", type=float, default=0.12, help="最小 group advantage gap")
    parser.add_argument("--max_reflected_pairs", type=int, default=16, help="每 epoch 最多反思多少对")
    parser.add_argument("--success_advantage_gate", type=float, default=0.10, help="active bullet helpful gate")
    parser.add_argument("--failure_advantage_gate", type=float, default=-0.10, help="active bullet harmful gate")
    parser.add_argument("--tool_accuracy_gate", type=float, default=0.80, help="helpful 判定所需最低 tool accuracy")
    parser.add_argument("--novelty_threshold", type=float, default=0.70, help="候选写入的新颖性阈值")
    parser.add_argument("--dedup_similarity_threshold", type=float, default=0.88, help="去重阈值")
    parser.add_argument("--max_candidate_additions", type=int, default=8, help="每轮最多新增多少 candidate")
    parser.add_argument("--max_promotions", type=int, default=4, help="每轮最多 promote 多少条")
    parser.add_argument("--promote_helpful_threshold", type=int, default=3, help="candidate promote helpful 阈值")
    parser.add_argument("--promote_helpful_margin", type=int, default=2, help="candidate promote helpful-harmful margin")
    parser.add_argument("--active_max_bullets", type=int, default=80, help="active playbook 最大条目数")
    args = parser.parse_args()

    active_playbook = args.active_playbook or args.playbook
    if not active_playbook:
        raise ValueError("必须提供 --active_playbook 或旧兼容参数 --playbook")

    entries = load_log_entries(args.log)
    if not entries:
        print(f"[ace_update] 日志为空或不存在: {args.log}")
        return

    store = PlaybookStore(
        active_path=active_playbook,
        candidate_path=args.candidate_playbook or None,
        snapshot_dir=args.snapshot_dir or None,
    )
    store.snapshot(f"epoch_{args.epoch:03d}_pre")

    bullet_feedback = build_active_bullet_feedback(
        entries,
        success_advantage_gate=args.success_advantage_gate,
        failure_advantage_gate=args.failure_advantage_gate,
        tool_accuracy_gate=args.tool_accuracy_gate,
    )
    feedback_update_stats = {"active_updates": 0, "candidate_updates": 0}
    if bullet_feedback:
        feedback_update_stats = store.update_bullet_feedback(bullet_feedback)

    pairs = select_contrastive_pairs(
        entries,
        min_advantage_gap=args.min_advantage_gap,
        max_pairs=args.max_reflected_pairs,
    )

    model_fn = None
    if args.service_model:
        backend_name, model_fn = _build_model_fn(args.service_model, args.temperature)
        print(f"[ace_update] Reflector backend: {backend_name}")

    insights = reflect_pairs(pairs, model_fn=model_fn)
    curator = Curator()
    writeback_result = curator.curate_to_store(
        store,
        insights,
        novelty_threshold=args.novelty_threshold,
        dedup_similarity_threshold=args.dedup_similarity_threshold,
        max_candidate_additions=args.max_candidate_additions,
        promote_helpful_threshold=args.promote_helpful_threshold,
        promote_helpful_margin=args.promote_helpful_margin,
        max_promotions=args.max_promotions,
        active_max_bullets=args.active_max_bullets,
    )
    pruned = store.prune_active(min_harmful=2)
    store.save()
    store.snapshot(f"epoch_{args.epoch:03d}_post")

    print(f"[ace_update] Loaded log entries: {len(entries)}")
    print(
        "[ace_update] Bullet feedback updates: "
        f"total={len(bullet_feedback)} "
        f"active={feedback_update_stats['active_updates']} "
        f"candidate={feedback_update_stats['candidate_updates']}"
    )
    print(f"[ace_update] Selected contrastive pairs: {len(pairs)}")
    print(f"[ace_update] Reflected insights: {len(insights)}")
    print(f"[ace_update] Candidate writeback: {json.dumps(writeback_result, ensure_ascii=False)}")
    print(f"[ace_update] Pruned active bullets: {pruned}")
    print(f"[ace_update] Store stats: {json.dumps(store.get_stats(), ensure_ascii=False)}")


if __name__ == "__main__":
    main()
