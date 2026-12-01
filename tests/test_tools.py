from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from zudo.llm.tools import AgentTools


@pytest.fixture
def output_dir(tmp_path: Path) -> Path:
    """The local output directory with one downloaded script; a sibling file sits outside it."""
    out = tmp_path / "out"
    (out / "scripts").mkdir(parents=True)
    (out / "scripts" / "a.sh").write_text("one\ntwo\nthree\n", encoding="utf-8")
    (tmp_path / "outside.txt").write_text("secret", encoding="utf-8")
    return out


@pytest.fixture
def tools(output_dir: Path) -> AgentTools:
    return AgentTools(ssh=None, output_dir=output_dir, semaphore=asyncio.Semaphore(1))


def test_read_local_file_relative_and_absolute(tools: AgentTools, output_dir: Path) -> None:
    relative = asyncio.run(tools.read_local_file("scripts/a.sh"))
    absolute = asyncio.run(tools.read_local_file(str(output_dir / "scripts" / "a.sh")))
    assert relative == absolute
    assert relative.splitlines() == ["     1\tone", "     2\ttwo", "     3\tthree"]


def test_read_local_file_line_range_is_1_based_and_inclusive(tools: AgentTools) -> None:
    text = asyncio.run(tools.read_local_file("scripts/a.sh", start=2, end=3))
    assert text == "[lines 2-3 of 3]\n     2\ttwo\n     3\tthree"


def test_read_local_file_rejects_escapes_and_bad_arguments(tools: AgentTools, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="escapes"):
        asyncio.run(tools.read_local_file("../outside.txt"))
    with pytest.raises(ValueError, match="escapes"):
        asyncio.run(tools.read_local_file(str(tmp_path / "outside.txt")))
    with pytest.raises(ValueError, match="non-empty"):
        asyncio.run(tools.read_local_file("  "))
    with pytest.raises(ValueError, match="positive integer"):
        asyncio.run(tools.read_local_file("scripts/a.sh", start=0))
    with pytest.raises(ValueError, match="not found"):
        asyncio.run(tools.read_local_file("missing.txt"))


def test_execute_reports_errors_to_the_model_as_json(tools: AgentTools) -> None:
    assert json.loads(asyncio.run(tools.execute("nope", {}))) == {"ok": False, "error": "unknown tool: nope"}
    assert json.loads(asyncio.run(tools.execute("read_local_file", {"path": "../outside.txt"})))["ok"] is False
    remote = asyncio.run(tools.execute("read_file", {"path": "/etc/hosts"}))
    assert "no SSH connection" in json.loads(remote)["error"]
    # A name outside the schema never reaches arbitrary methods.
    assert json.loads(asyncio.run(tools.execute("execute", {})))["ok"] is False
