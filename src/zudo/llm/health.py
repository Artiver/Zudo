"""API health check: one minimal chat-completions request against the configured model."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
)

from .streaming import create_completion

if TYPE_CHECKING:
    from openai.types.completion_usage import CompletionUsage

ECHO_WORD = "OK"
ECHO_PROMPT = f"Reply with exactly the word {ECHO_WORD} and nothing else."

# The failure classes the probe can hit and the hint for each; checked in order.
_HINTS: tuple[tuple[type[Exception], str], ...] = (
    (AuthenticationError, "OPENAI_API_KEY is missing, invalid or not accepted by this endpoint"),
    (PermissionDeniedError, "the key is not allowed to use this endpoint or model"),
    (NotFoundError, "check OPENAI_BASE_URL (it usually ends with /v1) and OPENAI_MODEL"),
    (RateLimitError, "the quota is exhausted or the endpoint is rate limiting"),
    (APITimeoutError, "no reply arrived within the timeout"),
    (APIConnectionError, "the endpoint cannot be reached from here (system proxy settings are ignored)"),
)


@dataclass(frozen=True)
class ModelReply:
    """What the probe got back: the reply text, the round-trip time and the usage block (``None`` = not sent)."""

    content: str
    seconds: float
    usage: CompletionUsage | None


async def probe_model(client: AsyncOpenAI, model: str, prompt: str = ECHO_PROMPT) -> ModelReply:
    """Send one streaming, tool-less chat-completions request with ``prompt`` to ``model`` and time the round trip.

    The request carries no ``tools`` and no token limit, like the requests of the tool-less
    phase 2 agents, so the probe exercises the streaming transport the pipeline uses. A stream
    without choices or without message content (the pipeline could not work with it) raises ``ValueError``.
    """
    start = time.perf_counter()
    response = await create_completion(client, model=model, messages=[{"role": "user", "content": prompt}])
    if not response.choices:
        raise ValueError("the response carries no choices")
    content = response.choices[0].message.content or ""
    if not content.strip():
        raise ValueError("the response carries no message content")
    return ModelReply(content=content, seconds=time.perf_counter() - start, usage=getattr(response, "usage", None))


def describe_failure(exc: Exception) -> str:
    """One readable line for an exception raised by the probe: its type, its message and the hint for its class."""
    hint = next((hint for kind, hint in _HINTS if isinstance(exc, kind)), "")
    return f"{type(exc).__name__}: {exc}" + (f" — {hint}" if hint else "")
