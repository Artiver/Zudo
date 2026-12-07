from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from zudo.config import AgentConfig
from zudo.llm.extract import extract_json_array, extract_json_objects
from zudo.llm.runner import AgentRunner
from zudo.llm.tools import TOOL_NAMES, TOOLS, parse_arguments, tools_by_name


class _Message:
    def __init__(self, content: str, tool_calls: list | None = None):
        self.content = content
        self.tool_calls = tool_calls

    def model_dump(self, **_: bool) -> dict:
        return {"role": "assistant", "content": self.content}


def _response(content: str, usage: object | None = None, tool_calls: list | None = None) -> SimpleNamespace:
    """One fake chat-completion response: the assistant message and its usage block (``None`` = the API sent none)."""
    return SimpleNamespace(choices=[SimpleNamespace(message=_Message(content, tool_calls))], usage=usage)


class _ResponseStream:
    """An async context manager yielding one chunk that carries a whole fake response."""

    def __init__(self, response: SimpleNamespace):
        self.response = response
        self.done = False

    async def __aenter__(self) -> _ResponseStream:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    def __aiter__(self) -> _ResponseStream:
        return self

    async def __anext__(self) -> SimpleNamespace:
        if self.done:
            raise StopAsyncIteration
        self.done = True
        message = self.response.choices[0].message
        return SimpleNamespace(
            id="chatcmpl-test",
            created=0,
            model="gpt-4o",
            service_tier=None,
            system_fingerprint=None,
            choices=[
                SimpleNamespace(
                    index=0,
                    delta=SimpleNamespace(
                        role="assistant",
                        content=message.content,
                        refusal=None,
                        tool_calls=[
                            SimpleNamespace(
                                index=index,
                                id=call.id,
                                type="function",
                                function=SimpleNamespace(name=call.function.name, arguments=call.function.arguments),
                            )
                            for index, call in enumerate(message.tool_calls or [])
                        ],
                    ),
                    finish_reason="tool_calls" if message.tool_calls else "stop",
                )
            ],
            usage=self.response.usage,
        )


class _FakeCompletions:
    """Answers from a fixed list of responses, repeating the last one; records every request."""

    def __init__(self, *responses: SimpleNamespace):
        self.responses = responses or [_response("[]")]
        self.requests: list[dict] = []

    async def create(self, **request):
        self.requests.append(request)
        response = self.responses[min(len(self.requests), len(self.responses)) - 1]
        return _ResponseStream(response)


class _FakeTools:
    """Stands in for AgentTools: every tool call succeeds."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    async def execute(self, name: str, arguments: dict) -> str:
        self.calls.append((name, arguments))
        return "tool output"


def _runner(*responses: SimpleNamespace) -> tuple[AgentRunner, _FakeCompletions]:
    completions = _FakeCompletions(*responses)
    runner = AgentRunner(
        SimpleNamespace(chat=SimpleNamespace(completions=completions)), AgentConfig(api_key="k"), _FakeTools()
    )  # type: ignore[arg-type]
    return runner, completions


def test_agent_runner_sends_no_tool_parameters_when_no_tools_are_allowed() -> None:
    # The API rejects an empty tool list, so a tool-less agent (phase 2) must not send one.
    runner, completions = _runner()
    result = asyncio.run(runner.run(agent_name="a", system_prompt="s", user_prompt="u", allowed_tools=[]))
    assert result == "[]"
    request = completions.requests[0]
    assert set(request) == {"model", "messages", "stream", "stream_options"}  # no "tools" / "tool_choice"
    assert request["model"] == "gpt-4o"
    assert request["stream"] is True
    assert request["stream_options"] == {"include_usage": True}
    assert request["messages"][:2] == [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]


def test_agent_runner_sends_the_allowed_tools_with_auto_choice() -> None:
    runner, completions = _runner()
    asyncio.run(runner.run(agent_name="a", system_prompt="s", user_prompt="u", allowed_tools=tools_by_name({"namei"})))
    request = completions.requests[0]
    assert [tool["function"]["name"] for tool in request["tools"]] == ["namei"]
    assert request["tool_choice"] == "auto"


def test_agent_runner_reports_the_usage_of_every_response_as_it_arrives(usage_block) -> None:
    tool_call = SimpleNamespace(id="c1", function=SimpleNamespace(name="read_local_file", arguments="{}"))
    runner, completions = _runner(
        _response("reading the file first", usage_block(100, 20, cached=40), tool_calls=[tool_call]),
        _response("[]", usage_block(130, 5, reasoning=2)),
    )
    seen: list[object | None] = []

    result = asyncio.run(
        runner.run(
            agent_name="a",
            system_prompt="s",
            user_prompt="u",
            allowed_tools=tools_by_name({"read_local_file"}),
            on_usage=seen.append,
        )
    )

    assert result == "[]"
    assert len(completions.requests) == 2  # one per iteration: the tool call, then the final answer
    assert [(usage.prompt_tokens, usage.completion_tokens) for usage in seen] == [(100, 20), (130, 5)]


def test_agent_runner_reports_a_response_without_usage_as_none() -> None:
    seen: list[object | None] = []
    runner, _ = _runner(_response("[]", None))
    asyncio.run(runner.run(agent_name="a", system_prompt="s", user_prompt="u", allowed_tools=[], on_usage=seen.append))
    assert seen == [None]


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
    assert "exec_command" not in TOOL_NAMES  # no agent is ever offered a shell; only the pipeline probes with it
    selected = tools_by_name({"namei", "read_local_file"})
    assert [tool["function"]["name"] for tool in selected] == ["read_local_file", "namei"]
    assert tools_by_name({"nope"}) == []
