"""
Shared ACE prompt construction utilities.
"""

from __future__ import annotations

from pathlib import Path

from .playbook import Playbook
from .retriever import PlaybookRetriever, RetrieverConfig


BASE_SYSTEM_PROMPT = """你是一个资深的BIM数字交付工程师，精通建筑工程中的碰撞检测、管线综合、规范校验等工作。

## 你的任务
通过调用工具，分步骤解决用户描述的BIM构件冲突或合规问题。

## 可用工具
1. **query_entity(id)** — 查询构件属性（标高、厚度、直径、材料等）
2. **modify_property(id, property, value)** — 修改构件属性值
3. **check_collision(ids)** — 检测构件间是否存在碰撞
4. **query_specification(standard_id, keyword)** — 检索工程规范条文

## 工作原则
- **先查后改**：修改前必须先查询构件当前状态
- **规范先行**：涉及标高、间距、材料变更时，先检索相关规范
- **验证闭环**：修改后必须用check_collision验证碰撞是否消除
- **最少步骤**：在满足要求的前提下，用尽可能少的步骤完成
- **直接执行**：用户消息里会提供完成任务所需的构件ID和上下文，不要向用户追问额外信息
- **禁止泄露思维链**：不要输出<think>标签、内部推理草稿或自言自语

## 思考过程
每次调用工具前，先简要说明你的推理：
- 为什么要调用这个工具？
- 你期望得到什么信息？
- 这一步在整体方案中的作用是什么？

完成任务后，用一段话总结：做了什么修改、为什么这样做、最终结果如何。"""


def build_user_message(scenario: dict) -> str:
    parts = [scenario["query"]]
    parts.append("")
    parts.append("已知场景上下文（无需向用户追问，直接使用以下信息完成任务）:")

    if scenario.get("reference_standards"):
        parts.append(f"可优先参考规范: {', '.join(scenario['reference_standards'])}")

    parts.append("相关构件:")
    for entity_id, entity_data in (scenario.get("entities") or {}).items():
        props = []
        for key, value in entity_data.items():
            if key == "type":
                props.insert(0, f"type={value}")
            elif key == "elevation":
                props.append(f"elevation={value}m")
            elif key == "thickness":
                props.append(f"thickness={value}m")
            elif key == "diameter":
                props.append(f"diameter={value}m")
            elif key == "material":
                props.append(f"material={value}")
            elif key == "system":
                props.append(f"system={value}")
            else:
                props.append(f"{key}={value}")
        parts.append(f"- {entity_id}: {', '.join(props)}")

    parts.append("要求: 直接查询上述实体并完成必要修改；如果涉及规范或净高/间距判断，请先检索规范，再做闭环验证。")
    return "\n".join(parts)


def format_retrieved_bullets(retrieved_entries: list[dict]) -> str:
    if not retrieved_entries:
        return ""

    lines = [
        "## 当前可参考的历史操作经验",
        "以下经验由 ACE 外层服务按场景检索，只读注入，不属于可调用工具。优先参考相关经验，但不要机械照搬。",
    ]
    for entry in retrieved_entries:
        store_label = entry.get("source_store")
        store_prefix = f"store={store_label}, " if store_label else ""
        lines.append(
            f"- [{entry['id']}] ({store_prefix}{entry['section']}, score={entry['score']:.2f}) {entry['content']}"
        )
    return "\n".join(lines)


def build_system_prompt(retrieved_entries: list[dict]) -> str:
    block = format_retrieved_bullets(retrieved_entries)
    if not block:
        return BASE_SYSTEM_PROMPT
    return f"{BASE_SYSTEM_PROMPT}\n\n{block}"


def build_prompt_bundle(
    scenario: dict,
    *,
    playbook_path: str | None = None,
    candidate_playbook_path: str | None = None,
    retriever_config: RetrieverConfig | None = None,
) -> dict:
    retrieved_entries: list[dict] = []
    playbooks: list[tuple[str, Playbook]] = []
    if playbook_path and Path(playbook_path).exists():
        playbooks.append(("active", Playbook(path=playbook_path)))
    if candidate_playbook_path and Path(candidate_playbook_path).exists():
        playbooks.append(("candidate", Playbook(path=candidate_playbook_path)))

    if playbooks:
        retriever = PlaybookRetriever(config=retriever_config)
        retrieved_entries = retriever.retrieve_from_playbooks(playbooks, scenario)

    retrieved_bullet_refs = [
        {
            "id": entry["id"],
            "store": entry.get("source_store", "active"),
        }
        for entry in retrieved_entries
    ]

    return {
        "system_prompt": build_system_prompt(retrieved_entries),
        "user_prompt": build_user_message(scenario),
        "retrieved_entries": retrieved_entries,
        "retrieved_bullet_ids": [entry["id"] for entry in retrieved_entries],
        "retrieved_bullet_refs": retrieved_bullet_refs,
        "retrieved_active_bullet_ids": [
            entry["id"] for entry in retrieved_entries if entry.get("source_store", "active") == "active"
        ],
        "retrieved_candidate_bullet_ids": [
            entry["id"] for entry in retrieved_entries if entry.get("source_store") == "candidate"
        ],
        "retrieved_bullets_text": format_retrieved_bullets(retrieved_entries) if retrieved_entries else "",
    }
