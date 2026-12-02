from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from zudo.config import AgentConfig
from zudo.llm.extract import extract_json_array, extract_json_objects
from zudo.llm.runner import AgentRunner
from zudo.llm.tools import TOOL_NAMES, TOOLS, parse_arguments, tools_by_name


class _Message:
    def __init__(self, content: str):
        self.content = content
        self.tool_calls = None

    def model_dump(self, **_: bool) -> dict:
        return {"role": "assistant", "content": self.content}


class _FakeCompletions:
    def __init__(self, reply: str):
        self.reply = reply
        self.requests: list[dict] = []

    async def create(self, **request):
        self.requests.append(request)
        return SimpleNamespace(choices=[SimpleNamespace(message=_Message(self.reply))], usage=None)


def _runner(reply: str = "[]") -> tuple[AgentRunner, _FakeCompletions]:
    completions = _FakeCompletions(reply)
    return AgentRunner(
        SimpleNamespace(chat=SimpleNamespace(completions=completions)), AgentConfig(api_key="k"), None
    ), completions  # type: ignore[arg-type]


def test_agent_runner_sends_no_tool_parameters_when_no_tools_are_allowed() -> None:
    # The API rejects an empty tool list, so a tool-less agent (phase 2) must not send one.
    runner, completions = _runner()
    result = asyncio.run(runner.run(agent_name="a", system_prompt="s", user_prompt="u", allowed_tools=[]))
    assert result == "[]"
    request = completions.requests[0]
    assert set(request) == {"model", "messages"}  # no "tools" / "tool_choice"
    assert request["model"] == "gpt-4o"
    assert request["messages"][:2] == [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]


def test_agent_runner_sends_the_allowed_tools_with_auto_choice() -> None:
    runner, completions = _runner()
    asyncio.run(runner.run(agent_name="a", system_prompt="s", user_prompt="u", allowed_tools=tools_by_name({"namei"})))
    request = completions.requests[0]
    assert [tool["function"]["name"] for tool in request["tools"]] == ["namei"]
    assert request["tool_choice"] == "auto"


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
