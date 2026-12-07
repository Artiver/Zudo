"""Streaming chat completions: send every request as SSE and rebuild one complete response for the agent loop."""

from __future__ import annotations

from typing import Any

from openai import AsyncOpenAI, AsyncStream
from openai.types.chat import ChatCompletion, ChatCompletionChunk


async def create_completion(client: AsyncOpenAI, **request: Any) -> ChatCompletion:
    """Send one streaming chat-completions request and return its fully assembled response.

    ``stream_options.include_usage`` asks for the usage block in the last chunk. A gateway that ignores it simply
    produces a response without usage, which the existing token accounting already handles.
    """
    stream = await client.chat.completions.create(
        **request,
        stream=True,
        stream_options={"include_usage": True},
    )
    return await collect_completion(stream)


async def collect_completion(stream: AsyncStream[ChatCompletionChunk]) -> ChatCompletion:
    """Join the chunks of one default-``n`` completion into the response the non-streaming API would have returned.

    Tool-call arguments arrive as deltas and must be joined before any tool runs. A stream that ends without a
    choice or a finish reason, or with an incomplete tool call, raises ``ValueError`` rather than yielding a response
    that looks complete. Reading inside ``async with`` also closes the connection when iteration is interrupted.
    """
    first: ChatCompletionChunk | None = None
    content: list[str] = []
    refusals: list[str] = []
    tool_calls: dict[int, dict[str, Any]] = {}
    finish_reason: str | None = None
    usage = None
    saw_choice = False

    async with stream:
        async for chunk in stream:
            if first is None:
                first = chunk
            if chunk.usage is not None:
                usage = chunk.usage
            for choice in chunk.choices:
                if choice.index != 0:
                    raise ValueError(f"unexpected choice index {choice.index}: zudo requests only one choice")
                saw_choice = True
                delta = choice.delta
                if delta.content is not None:
                    content.append(delta.content)
                if delta.refusal is not None:
                    refusals.append(delta.refusal)
                for call in delta.tool_calls or []:
                    entry = tool_calls.setdefault(
                        call.index, {"id": "", "type": "function", "name": "", "arguments": ""}
                    )
                    if call.id:
                        entry["id"] = call.id
                    if call.type is not None:
                        entry["type"] = call.type
                    if call.function is not None:
                        if call.function.name is not None:
                            entry["name"] = call.function.name
                        if call.function.arguments is not None:
                            entry["arguments"] += call.function.arguments
                if choice.finish_reason is not None:
                    finish_reason = choice.finish_reason

    if first is None:
        raise ValueError("the response stream carried no chunks")
    if not saw_choice:
        raise ValueError("the response carries no choices")
    if finish_reason is None:
        raise ValueError("the response stream ended before a finish reason arrived")

    calls = []
    for index, entry in sorted(tool_calls.items()):
        if not entry["id"] or not entry["name"]:
            raise ValueError(f"streamed tool call {index} is missing its id or function name")
        calls.append(
            {
                "id": entry["id"],
                "type": entry["type"],
                "function": {"name": entry["name"], "arguments": entry["arguments"]},
            }
        )

    message: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(content) if content else None,
    }
    if refusals:
        message["refusal"] = "".join(refusals)
    if calls:
        message["tool_calls"] = calls

    return ChatCompletion.model_validate(
        {
            "id": first.id,
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
            "created": first.created,
            "model": first.model,
            "object": "chat.completion",
            "service_tier": first.service_tier,
            "system_fingerprint": first.system_fingerprint,
            "usage": usage,
        }
    )
