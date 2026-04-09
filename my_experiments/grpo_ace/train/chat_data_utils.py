#!/usr/bin/env python3
"""
Utilities for normalizing chat-format training data produced by distillation.
"""

import json


def _parse_list_like_string(text: str):
    """Best-effort parse for malformed JSON list strings like '["a", "b"]]'."""
    text = text.strip()
    if not text.startswith("["):
        return None

    candidates = [text]
    # Try trimming trailing unmatched closing brackets/braces.
    trimmed = text
    while trimmed and trimmed[-1] in "]}":
        trimmed = trimmed[:-1].rstrip()
        if trimmed:
            candidates.append(trimmed)

    for candidate in candidates:
        try:
            value = json.loads(candidate)
            if isinstance(value, list):
                return value
        except json.JSONDecodeError:
            continue
    return None


def _normalize_tool_arguments(arguments):
    if not isinstance(arguments, dict):
        return arguments

    normalized = {}
    for key, value in arguments.items():
        if key == "ids" and isinstance(value, str):
            parsed = _parse_list_like_string(value)
            normalized[key] = parsed if parsed is not None else [value]
            continue

        # Keep scalar values as-is for chat templating.
        normalized[key] = value

    return normalized


def normalize_messages(messages: list[dict]) -> list[dict]:
    """Normalize distilled messages into a tokenizer-friendly chat structure."""
    normalized = []

    for msg in messages:
        role = msg.get("role")
        if role not in {"system", "user", "assistant", "tool"}:
            continue

        item = {"role": role}

        if "content" in msg:
            item["content"] = msg["content"]
        elif role != "tool":
            item["content"] = ""

        if role == "assistant" and "tool_calls" in msg and msg["tool_calls"] is not None:
            tool_calls = []
            for tc in msg["tool_calls"]:
                if not isinstance(tc, dict):
                    continue
                name = tc.get("name")
                arguments = _normalize_tool_arguments(tc.get("arguments", {}))
                if name:
                    tool_calls.append({"name": name, "arguments": arguments})
            if tool_calls:
                item["tool_calls"] = tool_calls
                if not item.get("content"):
                    item["content"] = None

        if role == "tool":
            if "name" in msg and msg["name"]:
                item["name"] = msg["name"]
            item["content"] = msg.get("content", "")

        normalized.append(item)

    return normalized
