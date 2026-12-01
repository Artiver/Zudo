"""Tolerant JSON extraction helpers for agent replies."""

from __future__ import annotations

import json
from typing import Any


def extract_json_array(text: str) -> list[Any]:
    """Extract a JSON array from an agent reply, tolerating surrounding prose."""
    if not text:
        return []
    try:
        start = text.index("[")
        end = text.rindex("]") + 1
        parsed = json.loads(text[start:end])
    except (ValueError, json.JSONDecodeError):
        return []
    return parsed if isinstance(parsed, list) else []


def extract_json_paths(text: str) -> list[str]:
    """Extract a JSON array of strings from an agent reply, tolerating surrounding prose."""
    return [item for item in extract_json_array(text) if isinstance(item, str)]


def extract_json_objects(text: str) -> list[dict[str, Any]]:
    """Extract a JSON array of objects from an agent reply, tolerating surrounding prose."""
    return [item for item in extract_json_array(text) if isinstance(item, dict)]


def extract_findings(text: str) -> list[dict[str, Any]]:
    """Extract the findings objects from an audit agent reply."""
    return extract_json_objects(text)
