"""AsyncOpenAI client factory."""

from __future__ import annotations

import httpx2
from openai import AsyncOpenAI

from ...config import AgentConfig


def create_client(config: AgentConfig) -> AsyncOpenAI:
    """Create an AsyncOpenAI client with a proxy-ignoring httpx2 transport."""
    http_client = httpx2.AsyncClient(trust_env=False)
    return AsyncOpenAI(api_key=config.api_key, base_url=config.base_url, http_client=http_client)
