"""Shared fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def sample_sudoers(tmp_path: Path) -> Path:
    """A copy of the sample sudoers file on disk (pysudoers reads ASCII only)."""
    target = tmp_path / "sudoers"
    target.write_text((FIXTURES / "sudoers.sample").read_text(encoding="utf-8"), encoding="ascii")
    return target
