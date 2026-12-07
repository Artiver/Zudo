from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import httpx2
import pytest
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionChunk
from openai.types.completion_usage import CompletionUsage

from zudo.config import AgentConfig
from zudo.llm.runner import AgentRunner
from zudo.llm.streaming import collect_completion, create_completion


def _chunk(
    *,
    content: str | None = None,
    calls: list[dict[str, Any]] | None = None,
    finish: str | None = None,
    usage: CompletionUsage | None = None,
    choices: bool = True,
) -> ChatCompletionChunk:
    delta: dict[str, Any] = {"role": "assistant"}
    if content is not None:
        delta["content"] = content
    if calls:
        delta["tool_calls"] = calls
    return ChatCompletionChunk.model_validate(
        {
            "id": "chatcmpl-test",
            "created": 123,
            "model": "my-model",
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}] if choices else [],
            "usage": usage,
        }
    )


class _Stream:
    """A fake AsyncStream: yields its chunks, optionally failing after the last one, and records closure."""

    def __init__(self, *chunks: ChatCompletionChunk, error: Exception | None = None):
        self.chunks = chunks
        self.error = error
        self.index = 0
        self.closed = False

    async def __aenter__(self) -> _Stream:
        return self

    async def __aexit__(self, *_: object) -> None:
        self.closed = True

    def __aiter__(self) -> _Stream:
        return self

    async def __anext__(self) -> ChatCompletionChunk:
        if self.index == len(self.chunks):
            if self.error is not None:
                raise self.error
            raise StopAsyncIteration
        chunk = self.chunks[self.index]
        self.index += 1
        return chunk


def test_collect_completion_joins_content_tool_calls_and_the_final_usage_chunk() -> None:
    usage = CompletionUsage(
        prompt_tokens=12,
        completion_tokens=5,
        total_tokens=17,
        prompt_tokens_details={"cached_tokens": 3},
    )
    stream = _Stream(
        _chunk(
            content="Checking",
            calls=[
                {"index": 1, "id": "call-b", "type": "function", "function": {"name": "second", "arguments": '{"b":'}},
                {"index": 0, "id": "call-a", "type": "function", "function": {"name": "first", "arguments": '{"a":'}},
            ],
        ),
        _chunk(
            content=" done",
            calls=[
                {"index": 1, "function": {"arguments": "2}"}},
                {"index": 0, "function": {"arguments": "1}"}},
            ],
        ),
        _chunk(finish="tool_calls"),
        _chunk(usage=usage, choices=False),
    )

    response = asyncio.run(collect_completion(stream))  # type: ignore[arg-type]

    assert response.id == "chatcmpl-test"
    assert response.created == 123
    assert response.model == "my-model"
    assert response.object == "chat.completion"
    assert response.usage is usage
    assert response.choices[0].finish_reason == "tool_calls"
    message = response.choices[0].message
    assert message.content == "Checking done"
    assert message.role == "assistant"
    assert [call.model_dump(exclude_none=True) for call in message.tool_calls or []] == [
        {"id": "call-a", "type": "function", "function": {"name": "first", "arguments": '{"a":1}'}},
        {"id": "call-b", "type": "function", "function": {"name": "second", "arguments": '{"b":2}'}},
    ]
    assert stream.closed


def test_collect_completion_keeps_tool_only_content_null_and_empty_text_distinct() -> None:
    tool_call = {"index": 0, "id": "call-a", "function": {"name": "first", "arguments": "{}"}}
    tool_stream = _Stream(_chunk(calls=[tool_call], finish="tool_calls"))
    empty_stream = _Stream(_chunk(content="", finish="stop"))

    tool_message = asyncio.run(collect_completion(tool_stream)).choices[0].message  # type: ignore[arg-type]
    empty_message = asyncio.run(collect_completion(empty_stream)).choices[0].message  # type: ignore[arg-type]

    assert tool_message.content is None
    assert len(tool_message.tool_calls or []) == 1
    assert empty_message.content == ""


@pytest.mark.parametrize(
    ("stream", "message"),
    [
        (_Stream(), "no chunks"),
        (_Stream(_chunk(usage=None, choices=False)), "no choices"),
        (_Stream(_chunk(content="partial")), "before a finish reason"),
        (_Stream(_chunk(content="x", finish="stop"), error=RuntimeError("connection lost")), "connection lost"),
    ],
)
def test_collect_completion_rejects_an_incomplete_or_failed_stream(stream: _Stream, message: str) -> None:
    with pytest.raises((ValueError, RuntimeError), match=message):
        asyncio.run(collect_completion(stream))  # type: ignore[arg-type]
    assert stream.closed


def test_collect_completion_rejects_a_tool_call_without_an_id_or_name() -> None:
    stream = _Stream(
        _chunk(
            calls=[{"index": 0, "id": "", "function": {"name": "read_local_file", "arguments": "{}"}}],
            finish="tool_calls",
        )
    )

    with pytest.raises(ValueError, match="missing its id or function name"):
        asyncio.run(collect_completion(stream))  # type: ignore[arg-type]


def test_create_completion_sends_a_streaming_request_through_the_openai_sdk() -> None:
    bodies: list[dict[str, Any]] = []
    usage = CompletionUsage(prompt_tokens=8, completion_tokens=2, total_tokens=10)
    chunks = [
        _chunk(content="O"),
        _chunk(content="K", finish="stop"),
        _chunk(usage=usage, choices=False),
    ]

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        events = "".join(f"data: {chunk.model_dump_json()}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=events)

    async def run() -> None:
        client = AsyncOpenAI(
            api_key="k",
            base_url="https://example.invalid/v1",
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler), trust_env=False),
            max_retries=0,
        )
        try:
            response = await create_completion(
                client, model="my-model", messages=[{"role": "user", "content": "Reply OK"}]
            )
        finally:
            await client.close()
        assert response.choices[0].message.content == "OK"
        assert response.usage == usage

    asyncio.run(run())
    assert bodies == [
        {
            "model": "my-model",
            "messages": [{"role": "user", "content": "Reply OK"}],
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ]


def test_agent_runner_executes_a_tool_only_after_its_streamed_arguments_are_complete() -> None:
    requests: list[dict[str, Any]] = []
    executed: list[tuple[str, dict]] = []
    seen: list[object | None] = []
    streams = [
        _Stream(
            _chunk(
                calls=[
                    {
                        "index": 0,
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "read_local_file", "arguments": '{"path":'},
                    }
                ]
            ),
            _chunk(calls=[{"index": 0, "function": {"arguments": '"/etc/hosts"}'}}], finish="tool_calls"),
            _chunk(usage=CompletionUsage(prompt_tokens=10, completion_tokens=3, total_tokens=13), choices=False),
        ),
        _Stream(_chunk(content="[]", finish="stop")),
    ]

    async def create(**request: Any) -> _Stream:
        requests.append(request)
        return streams[min(len(requests), len(streams)) - 1]

    async def execute(name: str, arguments: dict) -> str:
        executed.append((name, arguments))
        return "file contents"

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    runner = AgentRunner(client, AgentConfig(api_key="k"), SimpleNamespace(execute=execute))  # type: ignore[arg-type]

    result = asyncio.run(
        runner.run(
            agent_name="a",
            system_prompt="s",
            user_prompt="u",
            allowed_tools=[{"type": "function", "function": {"name": "read_local_file"}}],
            on_usage=seen.append,
        )
    )

    assert result == "[]"
    assert executed == [("read_local_file", {"path": "/etc/hosts"})]
    assert len(seen) == 2  # one usage report per API request, not one per chunk
    assert seen[0] is not None
    assert seen[1] is None
    assistant = requests[1]["messages"][2]
    assert assistant["tool_calls"][0]["function"]["arguments"] == '{"path":"/etc/hosts"}'
    assert requests[1]["messages"][3] == {"role": "tool", "tool_call_id": "call-1", "content": "file contents"}
