"""AsyncOpenAI client factory."""

from __future__ import annotations

from typing import Any

import httpx2
from openai import AsyncOpenAI

from ..config import AgentConfig


def create_client(config: AgentConfig, *, timeout: float | None = None, max_retries: int | None = None) -> AsyncOpenAI:
    """Create an AsyncOpenAI client whose transport ignores system proxy settings.

    ``timeout`` (seconds) and ``max_retries`` replace the SDK defaults (600 seconds, 2 retries) when given;
    a given timeout keeps the SDK's 5 second limit for the connect phase.
    """
    options: dict[str, Any] = {}
    if timeout is not None:
        options["timeout"] = httpx2.Timeout(timeout, connect=5.0)
    if max_retries is not None:
        options["max_retries"] = max_retries
    return AsyncOpenAI(
        api_key=config.api_key,
        base_url=config.base_url,
        http_client=httpx2.AsyncClient(trust_env=False),
        **options,
    )
