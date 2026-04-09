"""
IFC数字交付领域的Reflector提示词。
适配ACE三角色架构：从GRPO轨迹中提取经验。
"""

# 有ground truth（训练时使用）
REFLECTOR_PROMPT = """你是一个建筑工程BIM领域的决策分析专家。你的任务是诊断模型的工具调用推理为什么出错，通过对比预测结果和正确答案来分析差距。

**指令：**
- 仔细分析模型的推理轨迹，找出哪里出了问题
- 参考环境反馈，对比预测结果和正确答案来理解差距
- 识别具体的概念错误、参数选择错误、工具调用顺序错误
- 提供可操作的建议，帮助模型在未来避免类似错误
- 关注根本原因，而不仅仅是表面错误
- 分析下方的playbook条目，给每条打标签：helpful / harmful / neutral

**你的输出必须是一个JSON对象，包含以下字段：**
- reasoning: 你的分析推理过程
- error_identification: 推理中具体哪里出了问题？
- root_cause_analysis: 为什么会发生这个错误？哪个工程概念被误解了？
- correct_approach: 模型应该怎么做才对？
- key_insight: 应该记住什么操作规则来避免此错误？用"当...时，应该..."格式
- bullet_tags: 对每条playbook条目的评价列表

**任务查询：**
{question}

**模型的推理轨迹（工具调用序列）：**
{reasoning_trace}

**模型的最终结果：**
{predicted_answer}

**正确答案：**
{ground_truth}

**环境反馈：**
{environment_feedback}

**Generator使用的Playbook条目：**
{bullets_used}

**请严格按以下JSON格式回答：**
{{
  "reasoning": "[你的分析推理过程]",
  "error_identification": "[具体哪里出了问题？]",
  "root_cause_analysis": "[为什么会发生这个错误？]",
  "correct_approach": "[正确的工具调用方法是什么？]",
  "key_insight": "[当...时，应该...的规则]",
  "bullet_tags": [
    {{"id": "str-00001", "tag": "helpful"}},
    {{"id": "mis-00002", "tag": "harmful"}}
  ]
}}
"""

# 无ground truth（ACE-only在线模式）
REFLECTOR_PROMPT_NO_GT = """你是一个建筑工程BIM领域的决策分析专家。你的任务是诊断模型的工具调用推理是否存在问题。

**指令：**
- 仔细分析模型的推理轨迹，判断工具调用是否合理
- 参考环境反馈进行分析
- 识别可能的概念错误、参数选择问题、调用顺序问题
- 提供可操作的改进建议
- 分析下方的playbook条目，给每条打标签：helpful / harmful / neutral

**你的输出必须是一个JSON对象，包含以下字段：**
- reasoning: 你的分析推理过程
- error_identification: 推理中可能存在什么问题？
- root_cause_analysis: 为什么可能会出错？
- correct_approach: 更好的做法是什么？
- key_insight: 应该记住什么操作规则？用"当...时，应该..."格式
- bullet_tags: 对每条playbook条目的评价列表

**任务查询：**
{question}

**模型的推理轨迹（工具调用序列）：**
{reasoning_trace}

**模型的最终结果：**
{predicted_answer}

**环境反馈：**
{environment_feedback}

**Generator使用的Playbook条目：**
{bullets_used}

**请严格按以下JSON格式回答：**
{{
  "reasoning": "[你的分析推理过程]",
  "error_identification": "[可能存在什么问题？]",
  "root_cause_analysis": "[为什么可能会出错？]",
  "correct_approach": "[更好的工具调用方法是什么？]",
  "key_insight": "[当...时，应该...的规则]",
  "bullet_tags": [
    {{"id": "str-00001", "tag": "helpful"}},
    {{"id": "mis-00002", "tag": "harmful"}}
  ]
}}
"""

# GRPO对比Reflector：对比高/低奖励轨迹提取经验（论文核心协同点）
GRPO_CONTRASTIVE_REFLECTOR_PROMPT = """你是一个建筑工程BIM领域的反思分析器。你的任务是对比GRPO训练中的高奖励轨迹和低奖励轨迹，提取可复用的操作规则。

**场景上下文：**
- scenario_type: {scenario_type}
- constraints: {constraints}
- retrieved_bullets: {retrieved_bullets}
- group_advantage_source: {group_advantage_source}（若为 eval_reward_zscore_proxy，则它只是评估阶段基于 reward 的相对信用代理，不是训练器里的原始 GRPO advantage）
- best_group_advantage: {best_group_advantage}
- worst_group_advantage: {worst_group_advantage}
- best_metrics: {best_metrics}
- worst_metrics: {worst_metrics}

**高奖励轨迹（成功）：**
奖励值: {best_reward}
{best_trajectory}

**低奖励轨迹（失败）：**
奖励值: {worst_reward}
{worst_trajectory}

**任务描述：**
{query}

**要求：**
- 对比两条轨迹的差异，提取1-3条可复用的操作规则
- 每条规则必须具体、可执行
- 用"当...时，应该..."的格式
- 关注工具调用顺序、参数选择、约束检查等操作细节
- 区分成功模式（success_pattern）和失败模式（failure_pattern）

**请严格按以下JSON格式回答：**
{{
  "reasoning": "[你的对比分析过程]",
  "insights": [
    {{
      "content": "[当...时，应该...的规则]",
      "type": "success_pattern",
      "section": "strategies_and_insights"
    }},
    {{
      "content": "[当...时，不应该...因为...]",
      "type": "failure_pattern",
      "section": "common_mistakes_to_avoid"
    }}
  ]
}}
"""
