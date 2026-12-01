from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from zudo.config import AgentConfig
from zudo.pipeline.context import CollectionState, PipelineContext
from zudo.pipeline.phases.analyze import (
    AnalyzePhase,
    build_script_rules,
    collect_script_metadata,
    parse_sudoers_file,
)


def test_parse_sudoers_file(sample_sudoers: Path) -> None:
    entries, scripts, dir_specs = parse_sudoers_file(sample_sudoers)
    assert [entry["rule"] for entry in entries] == [
        "alice ALL = (root) /opt/scripts/deploy.sh /srv/app",
        "bob ALL = (root) ADMIN_CMDS",
        "charlie ALL = (root) /usr/bin/vi /etc/hosts",
        "dave ALL = (ALL,ALL) /opt/sudo/dir/",
    ]
    assert scripts == {"/opt/scripts/deploy.sh", "/opt/scripts/backup.sh", "/usr/bin/systemctl", "/usr/bin/vi"}
    assert dir_specs == {"/opt/sudo/dir/"}
    # The include lines are skipped (pysudoers yields an empty rule for them).
    assert len(entries) == 4


def test_build_script_rules_follows_resolved_symlinks() -> None:
    per_file = {
        "/etc/sudoers": [
            {"rule": "alice ALL = /opt/link.sh", "paths": ["/opt/link.sh"]},
            {"rule": "bob ALL = /opt/other.sh", "paths": ["/opt/other.sh"]},
        ]
    }
    rules = build_script_rules(per_file, resolved={"/opt/link.sh": "/opt/real.sh"})
    assert rules == {"/opt/real.sh": ["alice ALL = /opt/link.sh"], "/opt/other.sh": ["bob ALL = /opt/other.sh"]}


def _context(output_dir: Path) -> PipelineContext:
    return PipelineContext(
        ssh=None,
        config=AgentConfig(api_key="x"),
        state=CollectionState(output_dir=output_dir),
        tools=None,  # type: ignore[arg-type]
        agent_semaphore=asyncio.Semaphore(2),
        prompts={},
        start_phase=2,
    )


# Nothing in these tests touches the disk, so no tmp_path is needed.
NO_DIR = Path("/nonexistent-zudo-output")


def test_collect_script_metadata_without_paths_returns_three_empty_mappings() -> None:
    # Regression: this used to return a 2-tuple and crash the analyze phase with a ValueError.
    assert asyncio.run(collect_script_metadata(_context(NO_DIR), set())) == ({}, {}, {})


class _FakeTools:
    """Stubs the remote probes: read_file_metadata answers from a dict, exec_command resolves links."""

    def __init__(self, metadata: dict[str, str], links: dict[str, str]):
        self.metadata = metadata
        self.links = links

    async def read_file_metadata(self, path: str) -> str:
        return self.metadata.get(path, "")

    async def exec_command(self, command: str, as_root: bool = False) -> str:
        for link, real in self.links.items():
            if link in command:  # the real implementation wraps the path with shlex.quote
                return real
        return ""


def test_collect_script_metadata_classifies_paths() -> None:
    def info(kind: str, mode: str) -> str:
        return f"File: x\nType: {kind}\nOwner: root:root\nSize: 1 bytes\nMode: {mode}\nAttrs: ---"

    ctx = _context(NO_DIR)
    ctx.tools = _FakeTools(  # type: ignore[assignment]
        metadata={
            "/opt/ok.sh": info("file", "-rwxr-xr-x"),
            "/opt/dir": info("directory", "drwxr-xr-x"),
            "/opt/link.sh": info("file", "lrwxrwxrwx"),
            "/opt/real.sh": info("file", "-rwxr-xr-x"),
        },
        links={"/opt/link.sh": "/opt/real.sh"},
    )
    metadata, dropped, resolved = asyncio.run(
        collect_script_metadata(ctx, {"/opt/ok.sh", "/opt/dir", "/opt/link.sh", "/opt/missing.sh"})
    )
    assert set(metadata) == {"/opt/ok.sh", "/opt/real.sh"}
    assert resolved == {"/opt/link.sh": "/opt/real.sh"}
    assert "is a directory" in dropped["/opt/dir"]
    assert "does not exist" in dropped["/opt/missing.sh"]
    assert "replaced by actual path /opt/real.sh" in dropped["/opt/link.sh"]


def test_analyze_phase_load_saved_tolerant() -> None:
    phase = AnalyzePhase(_context(NO_DIR))
    with pytest.raises(RuntimeError, match=r"agent2\.json"):
        phase.load_saved()
    phase.load_saved(tolerant=True)  # only warns
    assert phase.ctx.script_paths == set()
