from __future__ import annotations

import asyncio

from zudo.config import AgentConfig
from zudo.llm.client import create_client


def test_create_client_keeps_the_sdk_defaults_unless_overridden() -> None:
    async def run() -> None:
        default = create_client(AgentConfig(api_key="k"))
        quick = create_client(AgentConfig(api_key="k"), timeout=5, max_retries=0)
        try:
            assert (default.timeout.read, default.timeout.connect, default.max_retries) == (600, 5.0, 2)
            assert (quick.timeout.read, quick.timeout.connect, quick.max_retries) == (5, 5.0, 0)
        finally:
            await default.close()
            await quick.close()

    asyncio.run(run())
