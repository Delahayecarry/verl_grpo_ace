"""
Reflector —— 分析轨迹并标记playbook条目。
支持两种模式：
1. 标准Reflector（分析单条轨迹）
2. GRPO对比Reflector（对比高/低奖励轨迹提取经验）
"""

import json
import re
from .prompts.reflector import (
    REFLECTOR_PROMPT,
    REFLECTOR_PROMPT_NO_GT,
    GRPO_CONTRASTIVE_REFLECTOR_PROMPT,
)


def _extract_json(text: str) -> dict | None:
    """从LLM输出中提取JSON"""
    # 尝试直接解析
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass
    # 尝试提取```json块
    m = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    # 尝试找到第一个完整JSON对象
    brace_start = text.find("{")
    if brace_start >= 0:
        depth = 0
        in_str = False
        i = brace_start
        while i < len(text):
            c = text[i]
            if in_str:
                if c == "\\" :
                    i += 1
                elif c == '"':
                    in_str = False
            else:
                if c == '"':
                    in_str = True
                elif c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(text[brace_start : i + 1])
                        except json.JSONDecodeError:
                            break
            i += 1
    return None


def format_trajectory(trajectory: list) -> str:
    """将工具调用轨迹格式化为可读文本"""
    lines = []
    for i, step in enumerate(trajectory):
        if isinstance(step, dict):
            tool = step.get("tool", "unknown")
            params = step.get("params", {})
            result = step.get("result", {})
            valid = step.get("valid", True)
            lines.append(f"Step {i+1}: {tool}({json.dumps(params, ensure_ascii=False)})")
            lines.append(f"  Result: {json.dumps(result, ensure_ascii=False)}")
            if not valid:
                lines.append("  [INVALID CALL]")
        elif isinstance(step, str):
            lines.append(f"Step {i+1}: {step}")
    return "\n".join(lines) if lines else "(empty trajectory)"


class Reflector:
    """
    Reflector：分析推理轨迹，标记playbook条目。
    在GRPO+ACE融合中，负责从GRPO组内的高/低优势轨迹中提取经验。
    """

    def reflect_on_trajectory(
        self,
        question: str,
        trajectory: list,
        predicted_metrics: dict,
        ground_truth: str | None,
        environment_feedback: str,
        bullets_used: str,
        model_fn,
        use_ground_truth: bool = True,
    ) -> tuple[str, list[dict]]:
        """
        标准Reflector：分析单条轨迹。

        Args:
            question: 场景query
            trajectory: 工具调用轨迹
            predicted_metrics: 环境返回的指标
            ground_truth: 正确答案/最优轨迹（可选）
            environment_feedback: 环境反馈字符串
            bullets_used: 本次使用的playbook条目文本
            model_fn: LLM调用函数 (prompt) -> response_text
            use_ground_truth: 是否使用ground truth

        Returns:
            (reflection_text, bullet_tags)
        """
        trace_text = format_trajectory(trajectory)
        predicted_text = json.dumps(predicted_metrics, ensure_ascii=False)

        if use_ground_truth and ground_truth:
            prompt = REFLECTOR_PROMPT.format(
                question=question,
                reasoning_trace=trace_text,
                predicted_answer=predicted_text,
                ground_truth=ground_truth,
                environment_feedback=environment_feedback,
                bullets_used=bullets_used,
            )
        else:
            prompt = REFLECTOR_PROMPT_NO_GT.format(
                question=question,
                reasoning_trace=trace_text,
                predicted_answer=predicted_text,
                environment_feedback=environment_feedback,
                bullets_used=bullets_used,
            )

        response = model_fn(prompt)
        parsed = _extract_json(response)

        if parsed:
            bullet_tags = parsed.get("bullet_tags", [])
            # 返回完整反思内容
            reflection = json.dumps(parsed, ensure_ascii=False, indent=2)
            return reflection, bullet_tags

        return response, []

    def contrastive_reflect(
        self,
        best_trajectory: list,
        worst_trajectory: list,
        best_reward: float,
        worst_reward: float,
        query: str,
        model_fn,
        *,
        scenario_type: str = "unknown",
        constraints: str = "none",
        retrieved_bullets: str = "(none)",
        best_metrics: dict | None = None,
        worst_metrics: dict | None = None,
        best_group_advantage: float = 0.0,
        worst_group_advantage: float = 0.0,
        group_advantage_source: str = "unknown",
    ) -> list[dict]:
        """
        GRPO对比Reflector：对比高/低奖励轨迹提取经验。
        这是论文核心协同点：GRPO高优势轨迹 → Reflector → Playbook。

        Args:
            best_trajectory: 高奖励轨迹
            worst_trajectory: 低奖励轨迹
            best_reward: 高奖励值
            worst_reward: 低奖励值
            query: 场景query
            model_fn: LLM调用函数

        Returns:
            insights列表 [{"content": ..., "type": ..., "section": ...}]
        """
        prompt = GRPO_CONTRASTIVE_REFLECTOR_PROMPT.format(
            best_reward=f"{best_reward:.3f}",
            best_trajectory=format_trajectory(best_trajectory),
            worst_reward=f"{worst_reward:.3f}",
            worst_trajectory=format_trajectory(worst_trajectory),
            query=query,
            scenario_type=scenario_type,
            constraints=constraints,
            retrieved_bullets=retrieved_bullets,
            best_metrics=json.dumps(best_metrics or {}, ensure_ascii=False),
            worst_metrics=json.dumps(worst_metrics or {}, ensure_ascii=False),
            best_group_advantage=f"{best_group_advantage:.3f}",
            worst_group_advantage=f"{worst_group_advantage:.3f}",
            group_advantage_source=group_advantage_source,
        )

        response = model_fn(prompt)
        parsed = _extract_json(response)

        if parsed and "insights" in parsed:
            return parsed["insights"]

        # 降级：尝试从文本中提取规则
        return _fallback_extract_insights(response)


def _fallback_extract_insights(text: str) -> list[dict]:
    """从非JSON文本中尝试提取规则"""
    insights = []
    for line in text.split("\n"):
        line = line.strip()
        if "当" in line and "应该" in line:
            insights.append({
                "content": line,
                "type": "success_pattern",
                "section": "strategies_and_insights",
            })
    return insights
