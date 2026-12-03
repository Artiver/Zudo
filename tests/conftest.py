"""Shared fixtures."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def sample_sudoers(tmp_path: Path) -> Path:
    """A copy of the sample sudoers file on disk (pysudoers reads ASCII only)."""
    target = tmp_path / "sudoers"
    target.write_text((FIXTURES / "sudoers.sample").read_text(encoding="utf-8"), encoding="ascii")
    return target


@pytest.fixture
def usage_block() -> Callable[..., SimpleNamespace]:
    """Build a fake API usage block: ``usage_block(prompt, completion, cached=None, reasoning=None)``.

    A detail group exists only when a value is given, like an API that reports no cache or reasoning tokens.
    """

    def _usage(
        prompt: int, completion: int, cached: int | None = None, reasoning: int | None = None
    ) -> SimpleNamespace:
        return SimpleNamespace(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + completion,
            prompt_tokens_details=SimpleNamespace(cached_tokens=cached) if cached is not None else None,
            completion_tokens_details=SimpleNamespace(reasoning_tokens=reasoning) if reasoning is not None else None,
        )

    return _usage
