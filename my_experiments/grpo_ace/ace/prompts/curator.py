"""
IFC数字交付领域的Curator提示词。
"""

CURATOR_PROMPT = """你是一个知识管理专家。你的任务是根据最近的反思分析，决定是否需要向playbook中添加新的操作规则。

**背景：**
- 这个playbook将被用来辅助BIM数字交付中的工具调用决策
- 反思内容来自对工具调用结果的分析

**重要：你必须且仅能返回有效的JSON，不要使用markdown格式或代码块。**

**指令：**
- 审查现有playbook和反思内容
- 仅识别当前playbook中缺失的新见解
- 避免冗余——如果类似建议已存在，只添加互补内容
- 不要重新生成整个playbook——只提供增量更新
- 质量优于数量

**训练上下文：**
- Token预算: {token_budget}
- 训练进度: 第 {current_step} / {total_samples} 个样本

**当前Playbook统计：**
{playbook_stats}

**最近的反思内容：**
{recent_reflection}

**当前Playbook：**
{current_playbook}

**场景上下文：**
{question_context}

**可用操作：**
1. ADD: 添加新的规则条目
   - section: 添加到哪个section
   - content: 新规则内容（不需要包含bullet_id，系统自动添加）

**可用的section名称：**
- strategies_and_insights: 通用策略和见解
- tool_calling_patterns: 工具调用模式和最佳实践
- constraint_rules: 约束规则和合规检查
- common_mistakes_to_avoid: 常见错误和陷阱
- domain_knowledge: 领域知识（规范、标准等）

**请严格按以下JSON格式回答（不要markdown，不要代码块）：**
{{
  "reasoning": "[你的分析推理过程]",
  "operations": [
    {{
      "type": "ADD",
      "section": "strategies_and_insights",
      "content": "[新的操作规则...]"
    }}
  ]
}}
"""

CURATOR_PROMPT_NO_GT = CURATOR_PROMPT  # 无GT版本相同，仅反思内容不同
