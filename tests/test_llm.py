from __future__ import annotations

import pytest

from zudo.llm.extract import extract_json_array, extract_json_objects
from zudo.llm.tools import TOOL_NAMES, TOOLS, parse_arguments, tools_by_name


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", []),
        ("no json here", []),
        ("[1, 2, 3]", [1, 2, 3]),
        ('Here it is:\n[{"a": 1}, {"b": 2}]\nDone.', [{"a": 1}, {"b": 2}]),
        ("[not json]", []),
        ('["x", {"a": 1}, 5]', ["x", {"a": 1}, 5]),
    ],
)
def test_extract_json_array(text: str, expected: list) -> None:
    assert extract_json_array(text) == expected


def test_extract_json_objects_keeps_only_dicts() -> None:
    assert extract_json_objects('["x", {"a": 1}, 5, null]') == [{"a": 1}]


def test_parse_arguments() -> None:
    assert parse_arguments(None) == {}
    assert parse_arguments("") == {}
    assert parse_arguments('{"path": "/etc"}') == {"path": "/etc"}
    with pytest.raises(ValueError, match="invalid tool arguments JSON"):
        parse_arguments("{not json")
    with pytest.raises(ValueError, match="must be an object"):
        parse_arguments("[1]")


def test_tool_schemas_are_unique_and_selectable() -> None:
    names = [tool["function"]["name"] for tool in TOOLS]
    assert len(names) == len(set(names))
    assert set(names) == TOOL_NAMES
    selected = tools_by_name({"namei", "read_local_file"})
    assert [tool["function"]["name"] for tool in selected] == ["read_local_file", "namei"]
    assert tools_by_name({"nope"}) == []
