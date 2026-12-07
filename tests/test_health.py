from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx2
import pytest
from openai import APITimeoutError, AuthenticationError, RateLimitError
from openai.types.completion_usage import CompletionUsage

from zudo.llm.health import ECHO_PROMPT, describe_failure, probe_model

_REQUEST = httpx2.Request("POST", "https://example.invalid/v1/chat/completions")


def _response(content: str | None, usage: object | None = None, *, choices: bool = True) -> SimpleNamespace:
    """One fake chat-completion response."""
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))] if choices else [], usage=usage
    )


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
        content = self.response.choices[0].message.content if self.response.choices else None
        return SimpleNamespace(
            id="chatcmpl-test",
            created=0,
            model="my-model",
            service_tier=None,
            system_fingerprint=None,
            choices=[
                SimpleNamespace(
                    index=0,
                    delta=SimpleNamespace(role="assistant", content=content, refusal=None, tool_calls=None),
                    finish_reason="stop",
                )
            ]
            if self.response.choices
            else [],
            usage=self.response.usage,
        )


def _client(response: object) -> SimpleNamespace:
    """A fake AsyncOpenAI client: answers every chat-completions request with ``response`` and records the request."""
    completions = SimpleNamespace(request=None)

    async def create(**request: object) -> object:
        completions.request = request
        return _ResponseStream(response)

    completions.create = create
    return SimpleNamespace(chat=SimpleNamespace(completions=completions))


def _status_error(kind: type, status: int) -> Exception:
    return kind(f"Error code: {status}", response=httpx2.Response(status, request=_REQUEST), body=None)


def test_probe_model_sends_one_tool_less_request_and_times_the_round_trip() -> None:
    usage = CompletionUsage(prompt_tokens=8, completion_tokens=1, total_tokens=9)
    client = _client(_response("OK", usage))

    reply = asyncio.run(probe_model(client, "my-model"))  # type: ignore[arg-type]

    assert client.chat.completions.request == {
        "model": "my-model",
        "messages": [{"role": "user", "content": ECHO_PROMPT}],
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    assert reply.content == "OK"
    assert reply.usage is usage
    assert reply.seconds >= 0


def test_probe_model_sends_a_custom_prompt() -> None:
    client = _client(_response("Roses are red"))

    reply = asyncio.run(probe_model(client, "my-model", "Write a one-line poem"))  # type: ignore[arg-type]

    assert client.chat.completions.request == {
        "model": "my-model",
        "messages": [{"role": "user", "content": "Write a one-line poem"}],
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    assert reply.content == "Roses are red"


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (_response(None), "the response carries no message content"),
        (_response(" \n"), "the response carries no message content"),
        (_response("OK", choices=False), "the response carries no choices"),
    ],
)
def test_probe_model_rejects_a_response_without_a_usable_message(response: SimpleNamespace, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        asyncio.run(probe_model(_client(response), "m"))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("exc", "hint"),
    [
        (
            _status_error(AuthenticationError, 401),
            "OPENAI_API_KEY is missing, invalid or not accepted by this endpoint",
        ),
        (_status_error(RateLimitError, 429), "the quota is exhausted or the endpoint is rate limiting"),
        (APITimeoutError(request=_REQUEST), "no reply arrived within the timeout"),
    ],
)
def test_describe_failure_names_the_type_the_message_and_the_hint(exc: Exception, hint: str) -> None:
    assert describe_failure(exc) == f"{type(exc).__name__}: {exc} — {hint}"


def test_describe_failure_has_no_hint_for_an_unknown_error() -> None:
    assert describe_failure(ValueError("boom")) == "ValueError: boom"
