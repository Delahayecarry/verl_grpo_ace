#!/usr/bin/env python3
"""
统一评估脚本。
在测试集上评估模型（或checkpoint），收集三个核心指标 + 分域统计。

支持两种模式：
1. 离线评估：加载checkpoint，用vllm推理
2. 轨迹回放：从已有的rollout结果JSON中计算指标

用法：
    # 离线评估（需要GPU）
    python eval/evaluate.py \
        --model outputs/grpo_ace/checkpoint-final \
        --test_data data/scenarios/test.jsonl \
        --output outputs/results/grpo_ace_results.json \
        --playbook outputs/playbook.txt

    # 轨迹回放（不需要GPU）
    python eval/evaluate.py \
        --replay outputs/rollouts/grpo_ace_rollouts.jsonl \
        --output outputs/results/grpo_ace_results.json
"""

import argparse
import json
import os
import sys
from pathlib import Path
from statistics import mean, pstdev

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ace.prompt_builder import build_prompt_bundle
from ace.retriever import RetrieverConfig
from env.simulated_ifc import SimulatedIFCEnv
from env.scenarios import load_jsonl
from reward.ifc_reward import compute_reward


def evaluate_from_replay(rollouts_path: str) -> tuple[dict, list]:
    """从已有rollout结果中计算指标"""
    rollouts = load_jsonl(rollouts_path)
    return _compute_all_metrics(rollouts)


def evaluate_with_model(
    model_path: str,
    test_path: str,
    playbook_path: str | None = None,
    candidate_playbook_path: str | None = None,
    temperature: float = 0.0,
    debug_outputs: int = 0,
    max_turns: int = 16,
    save_log: str | None = None,
    group_size: int = 1,
    retriever_config: RetrieverConfig | None = None,
    api_url: str | None = None,
    api_model: str | None = None,
) -> tuple[dict, list]:
    """
    加载模型，在测试集上做推理并评估。
    需要GPU + vllm。
    """
    scenarios = load_jsonl(test_path)

    print(f"Loading model from {model_path}...")
    prompt_formatter = _build_prompt_formatter(model_path)
    backend_name, generate_text = _build_text_generator(model_path, temperature, api_url, api_model)
    print(f"Using inference backend: {backend_name}")

    scenario_summaries = []
    details = []
    for i, scenario in enumerate(scenarios):
        print(f"  Evaluating {i+1}/{len(scenarios)}: {scenario['id']}...", end=" ")
        prompt_bundle = build_prompt_bundle(
            scenario,
            playbook_path=playbook_path,
            candidate_playbook_path=candidate_playbook_path,
            retriever_config=retriever_config,
        )

        group_results = []
        for sample_idx in range(group_size):
            sample = _run_single_rollout(
                scenario=scenario,
                system_prompt=prompt_bundle["system_prompt"],
                user_prompt=prompt_bundle["user_prompt"],
                prompt_formatter=prompt_formatter,
                generate_text=generate_text,
                max_turns=max_turns,
                debug_outputs=debug_outputs,
                scenario_idx=i,
                sample_idx=sample_idx,
            )
            group_results.append(sample)

        rewards = [sample["reward"] for sample in group_results]
        reward_mean = mean(rewards)
        reward_std = pstdev(rewards) if len(rewards) > 1 else 0.0

        for sample in group_results:
            if reward_std > 1e-8:
                group_advantage_proxy = (sample["reward"] - reward_mean) / reward_std
            else:
                group_advantage_proxy = sample["reward"] - reward_mean
            sample["group_size"] = group_size
            sample["group_reward_mean"] = reward_mean
            sample["group_reward_std"] = reward_std
            sample["group_advantage"] = group_advantage_proxy
            sample["group_advantage_proxy"] = group_advantage_proxy
            sample["group_advantage_source"] = "eval_reward_zscore_proxy"
            sample["query"] = scenario["query"]
            sample["reference_standards"] = scenario.get("reference_standards", [])
            sample["constraints"] = _build_constraints_summary(scenario)
            sample["retrieved_bullet_ids"] = prompt_bundle["retrieved_bullet_ids"]
            sample["retrieved_bullet_refs"] = prompt_bundle["retrieved_bullet_refs"]
            sample["retrieved_active_bullet_ids"] = prompt_bundle["retrieved_active_bullet_ids"]
            sample["retrieved_candidate_bullet_ids"] = prompt_bundle["retrieved_candidate_bullet_ids"]
            sample["retrieved_bullets"] = prompt_bundle["retrieved_entries"]
            details.append(sample)

            if save_log:
                log_entry = {
                    "scenario_id": scenario["id"],
                    "scenario_type": scenario["type"],
                    "difficulty": scenario["difficulty"],
                    "query": scenario["query"],
                    "reference_standards": scenario.get("reference_standards", []),
                    "constraints": _build_constraints_summary(scenario),
                    "reward": sample["reward"],
                    "sample_idx": sample["sample_idx"],
                    "group_size": group_size,
                    "group_reward_mean": reward_mean,
                    "group_reward_std": reward_std,
                    "group_advantage": group_advantage_proxy,
                    "group_advantage_proxy": group_advantage_proxy,
                    "group_advantage_source": "eval_reward_zscore_proxy",
                    "num_turns": len(sample["trajectory"]),
                    "retrieved_bullet_ids": prompt_bundle["retrieved_bullet_ids"],
                    "retrieved_bullet_refs": prompt_bundle["retrieved_bullet_refs"],
                    "retrieved_active_bullet_ids": prompt_bundle["retrieved_active_bullet_ids"],
                    "retrieved_candidate_bullet_ids": prompt_bundle["retrieved_candidate_bullet_ids"],
                    "retrieved_bullets": prompt_bundle["retrieved_entries"],
                    "messages": sample["messages"],
                    "trajectory": sample["trajectory"],
                    "metrics": {k: v for k, v in sample.items() if k not in {"messages", "trajectory"}},
                }
                Path(save_log).parent.mkdir(parents=True, exist_ok=True)
                with open(save_log, "a", encoding="utf-8") as f:
                    f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")

        scenario_summaries.append(_summarize_group_results(group_results))
        best_reward = max(rewards)
        print(f"group_mean={reward_mean:.3f}, best={best_reward:.3f}")

    summary, _ = _compute_all_metrics_from_env_results(scenario_summaries)

    # Compute bootstrap CIs when group_size > 1
    if group_size > 1 and details:
        try:
            from stats import bootstrap_ci, compute_scenario_level_stats
            for metric_key in ["reward", "tool_accuracy", "task_completed", "collision_resolution_rate"]:
                stats = compute_scenario_level_stats(details, metric_key)
                summary_key = {
                    "reward": "avg_reward",
                    "tool_accuracy": "tool_accuracy",
                    "task_completed": "completion_rate",
                    "collision_resolution_rate": "collision_resolution",
                }.get(metric_key, metric_key)
                summary[f"{summary_key}_ci_low"] = stats["ci_low"]
                summary[f"{summary_key}_ci_high"] = stats["ci_high"]
        except ImportError:
            pass

    return summary, details


def _build_prompt_formatter(model_path: str):
    """Prefer tokenizer.apply_chat_template to keep eval format aligned with SFT."""
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

        def _format_with_tokenizer(messages: list[dict], tools: list[dict]) -> str:
            try:
                return tokenizer.apply_chat_template(
                    messages,
                    tools=tools,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except TypeError:
                return tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )

        return _format_with_tokenizer
    except Exception as e:
        print(f"Tokenizer chat template unavailable, falling back to manual formatting: {e}")
        return _format_messages


def _build_text_generator(model_path: str, temperature: float, api_url: str = None, api_model: str = None):
    """Build a text generator with vLLM first and Transformers as fallback.

    When api_url is provided, uses an OpenAI-compatible API endpoint instead
    of loading model weights locally. This supports remote vLLM servers,
    commercial APIs, etc.
    """
    # ---- API backend (no local GPU needed) ----
    if api_url:
        import openai

        client = openai.OpenAI(
            base_url=api_url,
            api_key=os.environ.get("VLLM_API_KEY", "EMPTY"),
        )
        model_name = api_model or model_path or "default"

        def _generate_with_api(prompt_text: str) -> str:
            response = client.completions.create(
                model=model_name,
                prompt=prompt_text,
                max_tokens=2048,
                temperature=temperature,
            )
            return response.choices[0].text

        return f"api:{api_url}", _generate_with_api

    # ---- Local vLLM ----
    try:
        from vllm import LLM, SamplingParams

        llm = LLM(model=model_path, trust_remote_code=True)
        sampling_params = SamplingParams(temperature=temperature, max_tokens=2048)

        def _generate_with_vllm(prompt_text: str) -> str:
            outputs = llm.generate([prompt_text], sampling_params)
            return outputs[0].outputs[0].text

        return "vllm", _generate_with_vllm
    except ImportError:
        print("vLLM not installed, falling back to Transformers.")
    except Exception as e:
        print(f"vLLM load failed, falling back to Transformers: {e}")

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        print("ERROR: neither vLLM nor Transformers is available for model evaluation.")
        sys.exit(1)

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

    def _generate_with_transformers(prompt_text: str) -> str:
        model_inputs = tokenizer(prompt_text, return_tensors="pt")
        model_inputs = {k: v.to(model.device) for k, v in model_inputs.items()}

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

        generated = outputs[0][model_inputs["input_ids"].shape[1]:]
        return tokenizer.decode(generated, skip_special_tokens=True)

    return "transformers", _generate_with_transformers


def _build_assistant_tool_call_message(response_text: str, tool_calls: list[tuple[str, dict]]) -> dict:
    # 从 response_text 中提取 <tool_call> 标签之前的思考文本作为 content
    # 避免把原始 <tool_call> XML 重复放入 content（template 会从 tool_calls 字段重新渲染）
    import re
    thinking_text = re.split(r"<tool_call>", response_text, maxsplit=1)[0].strip()
    return {
        "role": "assistant",
        "content": thinking_text if thinking_text else None,
        "tool_calls": [{"name": tool_name, "arguments": params} for tool_name, params in tool_calls],
    }


def _run_single_rollout(
    *,
    scenario: dict,
    system_prompt: str,
    user_prompt: str,
    prompt_formatter,
    generate_text,
    max_turns: int,
    debug_outputs: int,
    scenario_idx: int,
    sample_idx: int,
) -> dict:
    env = SimulatedIFCEnv(scenario)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    trajectory = []
    tools = [{"type": "function", "function": tool} for tool in env.get_tools()]

    for turn in range(max_turns):
        prompt_text = prompt_formatter(messages, tools)
        response_text = generate_text(prompt_text)

        if debug_outputs > 0 and scenario_idx < debug_outputs:
            print(f"\n    [debug] sample={sample_idx} raw output turn {turn+1}:")
            print(response_text[:1200])

        if debug_outputs >= 10 and scenario_idx < (debug_outputs - 10):
            print(f"\n{'='*60}")
            print(f"[FULL DEBUG] Scenario {scenario['id']} Sample {sample_idx} Turn {turn+1}")
            print(f"{'='*60}")
            print(f"--- PROMPT (last 2000 chars) ---")
            print(prompt_text[-2000:])
            print(f"--- RESPONSE (full) ---")
            print(response_text)
            print(f"{'='*60}")

        tool_calls = _parse_tool_calls(response_text)
        if not tool_calls:
            break

        messages.append(_build_assistant_tool_call_message(response_text, tool_calls))

        for tool_name, params in tool_calls:
            result = env.execute(tool_name, params)
            trajectory.append(
                {
                    "tool": tool_name,
                    "params": params,
                    "result": result,
                    "valid": env.action_log[-1]["valid"],
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "name": tool_name,
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )

    metrics = env.compute_metrics()
    reward = compute_reward(trajectory, env)
    metrics["reward"] = reward
    metrics["scenario_id"] = scenario["id"]
    metrics["scenario_type"] = scenario["type"]
    metrics["difficulty"] = scenario["difficulty"]
    metrics["trajectory"] = trajectory
    metrics["messages"] = messages
    metrics["sample_idx"] = sample_idx
    return metrics


def _build_constraints_summary(scenario: dict) -> str:
    parts = []
    if scenario.get("reference_standards"):
        parts.append(f"reference_standards={','.join(scenario['reference_standards'])}")
    entities = scenario.get("entities") or {}
    if entities:
        entity_types = sorted({str(entity.get('type', 'unknown')) for entity in entities.values()})
        parts.append(f"entity_types={','.join(entity_types)}")
        if len(entities) > 1:
            parts.append(f"entity_count={len(entities)}")
    return "; ".join(parts) if parts else "none"


def _summarize_group_results(group_results: list[dict]) -> dict:
    return {
        "tool_accuracy": mean([item["tool_accuracy"] for item in group_results]),
        "task_completed": mean([item["task_completed"] for item in group_results]),
        "collision_resolution_rate": mean([item["collision_resolution_rate"] for item in group_results]),
        "reward": mean([item["reward"] for item in group_results]),
        "num_steps": mean([item["num_steps"] for item in group_results]),
        "scenario_id": group_results[0]["scenario_id"],
        "scenario_type": group_results[0]["scenario_type"],
        "difficulty": group_results[0]["difficulty"],
    }


def _format_messages(messages: list[dict], tools: list[dict] | None = None) -> str:
    """简单格式化messages为文本（实际使用tokenizer.apply_chat_template）"""
    parts = []
    for msg in messages:
        role = msg["role"]
        content = msg.get("content", "")
        if content:
            parts.append(f"<|{role}|>\n{content}")
    parts.append("<|assistant|>\n")
    return "\n".join(parts)


def _parse_tool_calls(text: str) -> list[tuple[str, dict]]:
    """从模型输出中解析一个或多个tool call，兼容JSON和XML风格格式。"""
    parsed_calls = []

    xml_calls = _parse_xml_style_tool_calls(text)
    if xml_calls:
        parsed_calls.extend(xml_calls)

    json_calls = _parse_json_style_tool_calls(text)
    for call in json_calls:
        if call not in parsed_calls:
            parsed_calls.append(call)

    return parsed_calls


def _parse_json_style_tool_calls(text: str) -> list[tuple[str, dict]]:
    """从模型输出中解析 JSON/tool_call 风格调用。"""
    import re

    candidates = []

    # First, try to capture tool_call fenced blocks.
    fenced_matches = re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.DOTALL)
    candidates.extend(fenced_matches)

    # Then try markdown json/code fences.
    fenced_json = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidates.extend(fenced_json)

    # Finally, try scanning for any object containing both name and arguments.
    for start in [m.start() for m in re.finditer(r'"name"\s*:', text)]:
        left = text.rfind("{", 0, start)
        if left == -1:
            continue
        obj = _extract_balanced_braces(text, left)
        if obj and '"arguments"' in obj:
            candidates.append(obj)

    seen = set()
    parsed_calls = []
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        parsed = _parse_tool_call_object(candidate)
        if parsed is not None:
            parsed_calls.append(parsed)
    return parsed_calls


def _parse_xml_style_tool_calls(text: str) -> list[tuple[str, dict]]:
    """Parse outputs like:
    <tool_call>
    <function=query_entity>
    <parameter=id>
    slab_1373
    </parameter>
    </function>
    </tool_call>
    """
    import re

    tool_calls = []
    blocks = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.DOTALL)
    for block in blocks:
        func_match = re.search(r"<function=(\w+)>\s*(.*?)\s*</function>", block, re.DOTALL)
        if not func_match:
            continue

        tool_name = func_match.group(1)
        func_body = func_match.group(2)
        params = {}
        for key, value in re.findall(
            r"<parameter=(\w+)>\s*(.*?)\s*</parameter>", func_body, re.DOTALL
        ):
            cleaned = value.strip()
            if key == "ids":
                parsed_list = _parse_xml_list_value(cleaned)
                params[key] = parsed_list if parsed_list is not None else [cleaned]
            else:
                parsed_scalar = _parse_scalar_value(cleaned)
                params[key] = parsed_scalar

        if params:
            tool_calls.append((tool_name, params))

    return tool_calls


def _parse_xml_list_value(text: str) -> list[str] | None:
    try:
        value = json.loads(text)
        if isinstance(value, list):
            return [str(v) for v in value]
    except json.JSONDecodeError:
        pass

    if "," in text:
        return [part.strip() for part in text.split(",") if part.strip()]

    return None


def _parse_scalar_value(text: str):
    try:
        value = json.loads(text)
        if isinstance(value, (str, int, float, bool, list, dict)):
            return value
    except json.JSONDecodeError:
        pass

    try:
        if "." in text:
            return float(text)
        return int(text)
    except ValueError:
        return text


def _extract_balanced_braces(text: str, start_idx: int) -> str | None:
    depth = 0
    in_string = False
    escaped = False
    for idx in range(start_idx, len(text)):
        ch = text[idx]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start_idx : idx + 1]
    return None


def _parse_tool_call_object(candidate: str) -> tuple[str, dict] | None:
    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError:
        return None

    if not isinstance(obj, dict):
        return None

    if "name" in obj and "arguments" in obj:
        name = obj["name"]
        args = obj["arguments"]
        if isinstance(name, str) and isinstance(args, dict):
            return name, args

    if "function" in obj and isinstance(obj["function"], dict):
        func = obj["function"]
        name = func.get("name")
        args = func.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                return None
        if isinstance(name, str) and isinstance(args, dict):
            return name, args

    return None


def _compute_all_metrics_from_env_results(results: list[dict]) -> tuple[dict, list]:
    """从环境结果列表计算汇总指标"""
    if not results:
        return {"error": "no results"}, []

    summary = {
        "tool_accuracy": mean([r["tool_accuracy"] for r in results]),
        "completion_rate": mean([r["task_completed"] for r in results]),
        "collision_resolution": mean([r["collision_resolution_rate"] for r in results]),
        "avg_reward": mean([r.get("reward", 0) for r in results]),
        "avg_steps": mean([r["num_steps"] for r in results]),
        "total_scenarios": len(results),
    }

    # 分域统计
    types = ["collision_resolution", "change_order", "spec_compliance",
             "spatial_arrangement", "multi_discipline"]
    domain_stats = {}
    for stype in types:
        subset = [r for r in results if r.get("scenario_type") == stype]
        if subset:
            domain_stats[stype] = {
                "count": len(subset),
                "tool_accuracy": mean([r["tool_accuracy"] for r in subset]),
                "completion_rate": mean([r["task_completed"] for r in subset]),
                "collision_resolution": mean([r["collision_resolution_rate"] for r in subset]),
                "avg_steps": mean([r["num_steps"] for r in subset]),
            }
    summary["domain_stats"] = domain_stats

    # 难度分组
    for diff in ["easy", "medium", "hard"]:
        subset = [r for r in results if r.get("difficulty") == diff]
        if subset:
            summary[f"{diff}_completion_rate"] = mean([r["task_completed"] for r in subset])
            summary[f"{diff}_tool_accuracy"] = mean([r["tool_accuracy"] for r in subset])

    return summary, results


def _compute_all_metrics(rollouts: list[dict]) -> tuple[dict, list]:
    """从rollout记录重新计算（回放模式）"""
    results = []
    for rollout in rollouts:
        scenario = rollout.get("scenario", {})
        trajectory = rollout.get("trajectory", [])

        env = SimulatedIFCEnv(scenario)
        # 回放trajectory
        for step in trajectory:
            env.execute(step["tool"], step["params"])

        metrics = env.compute_metrics()
        metrics["reward"] = compute_reward(trajectory, env)
        metrics["scenario_id"] = scenario.get("id", "unknown")
        metrics["scenario_type"] = scenario.get("type", "unknown")
        metrics["difficulty"] = scenario.get("difficulty", "unknown")
        results.append(metrics)

    return _compute_all_metrics_from_env_results(results)


def main():
    parser = argparse.ArgumentParser(description="评估模型在IFC测试集上的表现")
    parser.add_argument("--model", default=None, help="模型路径或checkpoint")
    parser.add_argument("--api_url", default=None,
                        help="OpenAI-compatible API URL (e.g. http://localhost:8000/v1). "
                             "When set, uses API instead of loading model locally.")
    parser.add_argument("--api_model", default=None,
                        help="Model name for API calls (required when --api_url is set)")
    parser.add_argument("--test_data", default="data/scenarios/test.jsonl", help="测试集")
    parser.add_argument("--playbook", default=None, help="Playbook文件路径")
    parser.add_argument("--candidate_playbook", default=None, help="candidate Playbook 文件路径")
    parser.add_argument("--replay", default=None, help="回放模式：rollout结果文件")
    parser.add_argument("--output", default="outputs/results/eval_results.json", help="输出路径")
    parser.add_argument("--temperature", type=float, default=0.0, help="推理温度")
    parser.add_argument("--debug_outputs", type=int, default=0, help="打印前N个样本的原始模型输出")
    parser.add_argument("--max_turns", type=int, default=16, help="每个scenario最大推理轮数")
    parser.add_argument("--save_log", default=None, help="保存完整对话日志的JSONL文件路径")
    parser.add_argument("--group_size", type=int, default=1, help="每个 scenario 采样多少条 rollout")
    parser.add_argument("--retrieve_top_k", type=int, default=3, help="ACE 检索 top-k")
    parser.add_argument("--max_bullets_per_scenario", type=int, default=6, help="单场景注入 bullet 上限")
    parser.add_argument("--retrieval_min_score", type=float, default=0.35, help="低于该分数不注入")
    parser.add_argument("--duplicate_suppression_threshold", type=float, default=0.85, help="检索去重阈值")
    parser.add_argument(
        "--scenario_type_aware_retrieval",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否按 scenario_type 做检索偏置",
    )
    args = parser.parse_args()

    retriever_config = RetrieverConfig(
        top_k=args.retrieve_top_k,
        max_bullets_per_scenario=args.max_bullets_per_scenario,
        min_score_to_inject=args.retrieval_min_score,
        duplicate_suppression_threshold=args.duplicate_suppression_threshold,
        scenario_type_aware=args.scenario_type_aware_retrieval,
    )

    if args.replay:
        print(f"Replay mode: {args.replay}")
        summary, details = evaluate_from_replay(args.replay)
    elif args.model or args.api_url:
        model_label = args.api_url or args.model
        print(f"Model evaluation: {model_label}")
        summary, details = evaluate_with_model(
            args.model or args.api_model or "api",
            args.test_data,
            args.playbook,
            args.candidate_playbook,
            args.temperature,
            args.debug_outputs,
            args.max_turns,
            args.save_log,
            args.group_size,
            retriever_config,
            api_url=args.api_url,
            api_model=args.api_model,
        )
    else:
        print("ERROR: specify --model, --api_url, or --replay")
        sys.exit(1)

    # 输出
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    output = {
        "summary": summary,
        "details": [{k: v for k, v in d.items() if k not in {"trajectory", "messages"}} for d in details],
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*50}")
    print(f"Results saved to {args.output}")
    print(f"{'='*50}")
    print(f"  Tool Accuracy:         {summary['tool_accuracy']:.3f}")
    print(f"  Completion Rate:       {summary['completion_rate']:.3f}")
    print(f"  Collision Resolution:  {summary['collision_resolution']:.3f}")
    print(f"  Avg Reward:            {summary.get('avg_reward', 0):.3f}")
    print(f"  Avg Steps:             {summary['avg_steps']:.1f}")

    if "domain_stats" in summary:
        print(f"\nDomain breakdown:")
        for stype, stats in summary["domain_stats"].items():
            print(f"  {stype}: acc={stats['tool_accuracy']:.3f} "
                  f"comp={stats['completion_rate']:.3f} "
                  f"col={stats['collision_resolution']:.3f}")


if __name__ == "__main__":
    main()
