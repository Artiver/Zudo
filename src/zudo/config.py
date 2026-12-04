"""Configuration: LLM settings from the environment and the agent prompts from YAML."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml
from dotenv import load_dotenv

PROMPTS_FILE = Path(__file__).parent / "prompts" / "prompts.yaml"

DEFAULT_MODEL = "gpt-4o"
DEFAULT_MAX_ITERATIONS = 30
# Characters a tool may return to the model; the largest file download_file fetches (32 MiB; scripts are a few KB).
DEFAULT_MAX_TOOL_OUTPUT = 20_000
DEFAULT_MAX_DOWNLOAD_BYTES = 32 * 1024 * 1024

# Agents that have a prompt; the YAML holds ``<name>_system`` and ``<name>_user`` for each.
AGENT_PROMPTS = ("analyze_sudoers", "audit_script", "judge")


@dataclass(frozen=True)
class AgentConfig:
    """LLM endpoint, concurrency and tool-limit settings."""

    api_key: str
    base_url: str | None = None
    model: str = DEFAULT_MODEL
    max_api_concurrency: int = 1
    max_iterations: int = DEFAULT_MAX_ITERATIONS
    agent_concurrency: int = 1
    max_tool_output: int = DEFAULT_MAX_TOOL_OUTPUT
    max_download_bytes: int = DEFAULT_MAX_DOWNLOAD_BYTES

    @classmethod
    def from_env(cls) -> AgentConfig:
        """Build the config from ``OPENAI_*`` / ``MAX_*`` / ``*_CONCURRENCY`` (``.env`` is honoured)."""
        load_dotenv()
        return cls(
            api_key=os.getenv("OPENAI_API_KEY", ""),
            base_url=os.getenv("OPENAI_BASE_URL") or None,
            model=os.getenv("OPENAI_MODEL") or DEFAULT_MODEL,
            max_api_concurrency=_positive_int("MAX_API_CONCURRENCY"),
            max_iterations=_positive_int("MAX_ITERATIONS", DEFAULT_MAX_ITERATIONS),
            agent_concurrency=_positive_int("AGENT_CONCURRENCY"),
            max_tool_output=_positive_int("MAX_TOOL_OUTPUT", DEFAULT_MAX_TOOL_OUTPUT),
            max_download_bytes=_positive_int("MAX_DOWNLOAD_BYTES", DEFAULT_MAX_DOWNLOAD_BYTES),
        )


def _positive_int(name: str, default: int = 1) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {os.getenv(name)!r}") from exc
    return max(1, value)


def load_prompts() -> dict[str, tuple[str, str]]:
    """Load the ``(system, user)`` prompt pair of every agent from the YAML prompt file."""
    data = yaml.safe_load(PROMPTS_FILE.read_text(encoding="utf-8")) or {}
    try:
        return {name: (data[f"{name}_system"].strip(), data[f"{name}_user"].strip()) for name in AGENT_PROMPTS}
    except KeyError as exc:
        raise ValueError(f"prompt {exc.args[0]!r} is missing from {PROMPTS_FILE}") from exc
