"""Tolerant JSON extraction from LLM replies."""

from __future__ import annotations

import json
from typing import Any


def extract_json_array(text: str) -> list[Any]:
    """Extract the outermost JSON array from a reply, tolerating surrounding prose.

    Returns ``[]`` when there is no array or it does not parse.
    """
    if not text:
        return []
    try:
        parsed = json.loads(text[text.index("[") : text.rindex("]") + 1])
    except ValueError:  # no brackets, or not valid JSON
        return []
    return parsed if isinstance(parsed, list) else []


def extract_json_objects(text: str) -> list[dict[str, Any]]:
    """Extract the JSON array of objects from a reply, dropping anything that is not an object."""
    return [item for item in extract_json_array(text) if isinstance(item, dict)]
