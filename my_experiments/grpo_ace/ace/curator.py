"""
Curator —— 管理Playbook的增量更新。
从Reflector的输出中提取操作（ADD），更新playbook。
"""

import json
import re
from .prompts.curator import CURATOR_PROMPT, CURATOR_PROMPT_NO_GT


def _extract_json(text: str) -> dict | None:
    """从LLM输出中提取JSON"""
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass
    m = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    brace_start = text.find("{")
    if brace_start >= 0:
        depth = 0
        in_str = False
        i = brace_start
        while i < len(text):
            c = text[i]
            if in_str:
                if c == "\\":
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


class Curator:
    """
    Curator：管理Playbook增量更新。
    接收Reflector的反思内容，决定是否向Playbook添加新规则。
    """

    def curate(
        self,
        playbook,
        recent_reflection: str,
        question_context: str,
        current_step: int,
        total_samples: int,
        model_fn,
        token_budget: int = 80000,
        use_ground_truth: bool = True,
    ) -> list[dict]:
        """
        执行一次Curator操作。

        Args:
            playbook: Playbook实例
            recent_reflection: 最近的反思内容
            question_context: 场景上下文
            current_step: 当前训练步
            total_samples: 总样本数
            model_fn: LLM调用函数
            token_budget: token预算
            use_ground_truth: 是否使用ground truth

        Returns:
            operations列表
        """
        stats_str = json.dumps(playbook.get_stats(), indent=2, ensure_ascii=False)

        prompt_template = CURATOR_PROMPT if use_ground_truth else CURATOR_PROMPT_NO_GT
        prompt = prompt_template.format(
            token_budget=token_budget,
            current_step=current_step,
            total_samples=total_samples,
            playbook_stats=stats_str,
            recent_reflection=recent_reflection,
            current_playbook=playbook.text,
            question_context=question_context,
        )

        response = model_fn(prompt)
        parsed = _extract_json(response)

        if parsed and "operations" in parsed:
            operations = parsed["operations"]
            # 验证操作格式
            valid_ops = []
            for op in operations:
                if isinstance(op, dict) and op.get("type") == "ADD" and op.get("content"):
                    valid_ops.append(op)
            if valid_ops:
                playbook.apply_operations(valid_ops)
            return valid_ops

        return []

    def curate_from_grpo_insights(self, playbook, insights: list[dict]):
        """
        直接从GRPO对比Reflector的insights更新Playbook。
        不需要额外LLM调用——insights已经是结构化的。

        Args:
            playbook: Playbook实例
            insights: [{"content": ..., "type": ..., "section": ...}]
        """
        operations = []
        for insight in insights:
            section = insight.get("section", "strategies_and_insights")
            if insight.get("type") == "failure_pattern":
                section = "common_mistakes_to_avoid"
            operations.append({
                "type": "ADD",
                "section": section,
                "content": insight["content"],
            })
        if operations:
            playbook.apply_operations(operations)
        return operations

    def curate_to_store(
        self,
        store,
        insights: list[dict],
        *,
        novelty_threshold: float = 0.70,
        dedup_similarity_threshold: float = 0.88,
        max_candidate_additions: int = 8,
        promote_helpful_threshold: int = 3,
        promote_helpful_margin: int = 2,
        max_promotions: int = 4,
        active_max_bullets: int = 80,
    ) -> dict:
        """
        对齐 ACE 外层服务的两阶段写回：
        1. 新 insight 先进入 candidate
        2. 达到门槛再 promote 到 active
        """
        candidate_result = store.add_candidate_insights(
            insights,
            novelty_threshold=novelty_threshold,
            dedup_similarity_threshold=dedup_similarity_threshold,
            max_additions=max_candidate_additions,
        )
        promote_result = store.promote_candidates(
            helpful_threshold=promote_helpful_threshold,
            helpful_margin=promote_helpful_margin,
            max_promotions=max_promotions,
            active_max_bullets=active_max_bullets,
            dedup_similarity_threshold=dedup_similarity_threshold,
        )
        return {
            "candidate_result": candidate_result,
            "promote_result": promote_result,
        }
