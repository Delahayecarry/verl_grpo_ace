"""
场景加载器。
从 JSONL 文件读取场景，按 batch 返回。
"""

import json
from pathlib import Path


def load_jsonl(path: str) -> list:
    """加载 JSONL 文件，每行一个 JSON 对象"""
    scenarios = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                scenarios.append(json.loads(line))
    return scenarios


def save_jsonl(data: list, path: str):
    """保存为 JSONL 文件"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def batch_scenarios(scenarios: list, batch_size: int = 4):
    """将场景列表按 batch_size 切分"""
    for i in range(0, len(scenarios), batch_size):
        yield scenarios[i : i + batch_size]


def split_by_type(scenarios: list) -> dict:
    """按 type 字段分组"""
    groups = {}
    for s in scenarios:
        t = s.get("type", "unknown")
        groups.setdefault(t, []).append(s)
    return groups


def split_by_difficulty(scenarios: list) -> dict:
    """按 difficulty 字段分组"""
    groups = {}
    for s in scenarios:
        d = s.get("difficulty", "unknown")
        groups.setdefault(d, []).append(s)
    return groups
