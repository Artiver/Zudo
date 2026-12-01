"""Agent configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass
class AgentConfig:
    api_key: str
    base_url: str | None = None
    model: str = "gpt-4o"
    max_api_concurrency: int = 1
    max_iterations: int = 1
    agent_concurrency: int = 1

    @classmethod
    def from_env(cls) -> "AgentConfig":
        load_dotenv()
        max_iterations = int(os.getenv("MAX_ITERATIONS", "1"))
        agent_concurrency = int(os.getenv("AGENT_CONCURRENCY", "1"))
        max_api_concurrency = int(os.getenv("MAX_API_CONCURRENCY", "1"))
        return cls(
            api_key=os.getenv("OPENAI_API_KEY", ""),
            base_url=os.getenv("OPENAI_BASE_URL", ""),
            model=os.getenv("OPENAI_MODEL", ""),
            max_api_concurrency=max(1, max_api_concurrency),
            max_iterations=max(1, max_iterations),
            agent_concurrency=max(1, agent_concurrency),
        )
