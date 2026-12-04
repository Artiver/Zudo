from __future__ import annotations

import pytest

from zudo.config import AGENT_PROMPTS, AgentConfig, load_prompts


def test_defaults_are_used_when_env_is_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_MODEL",
        "MAX_ITERATIONS",
        "AGENT_CONCURRENCY",
        "MAX_API_CONCURRENCY",
        "MAX_TOOL_OUTPUT",
        "MAX_DOWNLOAD_BYTES",
    ):
        monkeypatch.delenv(name, raising=False)
    config = AgentConfig.from_env()
    assert config.api_key == ""
    assert config.base_url is None  # never "" so the SDK default endpoint applies
    assert config.model == "gpt-4o"
    assert config.max_iterations == 30
    assert config.agent_concurrency == 1
    assert config.max_api_concurrency == 1
    assert config.max_tool_output == 20_000
    assert config.max_download_bytes == 32 * 1024 * 1024


def test_env_overrides_and_floors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("OPENAI_MODEL", "my-model")
    monkeypatch.setenv("MAX_ITERATIONS", "0")
    monkeypatch.setenv("AGENT_CONCURRENCY", "5")
    monkeypatch.setenv("MAX_TOOL_OUTPUT", "5000")
    monkeypatch.setenv("MAX_DOWNLOAD_BYTES", "0")
    config = AgentConfig.from_env()
    assert config.api_key == "sk-test"
    assert config.base_url == "https://example.invalid/v1"
    assert config.model == "my-model"
    assert config.max_iterations == 1  # floored at 1
    assert config.agent_concurrency == 5
    assert config.max_tool_output == 5000
    assert config.max_download_bytes == 1  # floored at 1


def test_non_integer_setting_is_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAX_ITERATIONS", "many")
    with pytest.raises(ValueError, match="MAX_ITERATIONS"):
        AgentConfig.from_env()


def test_load_prompts_returns_system_and_user_for_every_agent() -> None:
    prompts = load_prompts()
    assert set(prompts) == set(AGENT_PROMPTS)
    for system_prompt, user_prompt in prompts.values():
        assert system_prompt and user_prompt
        assert system_prompt == system_prompt.strip()
