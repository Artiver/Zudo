"""Shared fixtures."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from openai.types.completion_usage import CompletionUsage


@pytest.fixture
def usage_block() -> Callable[..., CompletionUsage]:
    """Build an API usage block: ``usage_block(prompt, completion, cached=None, reasoning=None)``.

    A detail group exists only when a value is given, like an API that reports no cache or reasoning tokens.
    """

    def _usage(
        prompt: int, completion: int, cached: int | None = None, reasoning: int | None = None
    ) -> CompletionUsage:
        return CompletionUsage(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + completion,
            prompt_tokens_details={"cached_tokens": cached} if cached is not None else None,
            completion_tokens_details={"reasoning_tokens": reasoning} if reasoning is not None else None,
        )

    return _usage
