from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from zudo.config import AgentConfig
from zudo.llm.usage import TokenUsage
from zudo.pipeline.context import CollectionState, PipelineContext
from zudo.pipeline.phases.analyze import (
    MISSING_ON_REMOTE,
    NON_ABSOLUTE_SCRIPT,
    SUDOERS_ITSELF,
    AnalyzePhase,
    collect_script_metadata,
    index_escalations,
    normalize_escalations,
)
from zudo.reporting import load_phase_result, save_phase_result

ESCALATION = {
    "rule": "user ALL=(root) NOPASSWD: /bin/bash /opt/a/b.sh *",
    "escalation_path": "user -> root",
    "script_path": "/opt/a/b.sh",
    "command": "sudo /bin/bash /opt/a/b.sh",
}


def _info(path: str, mode: str = "-rwxr-xr-x") -> str:
    return f"File: {path}\nType: file\nOwner: root:root\nSize: 12 bytes\nMode: {mode}\nAttrs: ---"


def _write_sudoers(output_dir: Path, remote: str, text: str) -> Path:
    """Mimic a phase-1 download: the local copy mirrors the remote path under ``output_dir/zudo``."""
    local = output_dir / "zudo" / remote.lstrip("/")
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_text(text, encoding="utf-8")
    return local


def _context(output_dir: Path, tools: object) -> PipelineContext:
    return PipelineContext(
        ssh=None,
        config=AgentConfig(api_key="x"),
        state=CollectionState(output_dir=output_dir),
        tools=tools,  # type: ignore[arg-type]
        agent_semaphore=asyncio.Semaphore(2),
        prompts={"analyze_sudoers": ("sys", "analyze {path} | {local_path} | {content}")},
        start_phase=2,
    )


# Nothing in these tests touches the disk, so no tmp_path is needed.
NO_DIR = Path("/nonexistent-zudo-output")


def test_normalize_escalations_keeps_the_contract_and_drops_junk() -> None:
    items = [
        ESCALATION,
        {**ESCALATION, "command": " sudo /bin/bash /opt/a/b.sh "},  # same once stripped
        {"escalation_path": " root ", "script_path": None, "extra": "dropped"},
        {"rule": "x ALL=ALL", "escalation_path": "", "script_path": "", "command": ""},
        "junk",
        None,
    ]
    assert normalize_escalations(items, "/etc/sudoers") == [
        {**ESCALATION, "config": "/etc/sudoers"},
        {"config": "/etc/sudoers", "rule": "", "escalation_path": "root", "script_path": "", "command": ""},
    ]


def test_index_escalations_groups_by_downloaded_path() -> None:
    items = [
        {**ESCALATION, "script_path": "/opt/link.sh"},
        {**ESCALATION, "rule": "ops ALL=(root) /opt/real.sh", "script_path": "/opt/real.sh"},
        {**ESCALATION, "rule": "user ALL=(root) ALL", "script_path": ""},  # no script -> not indexed
    ]
    grouped = index_escalations(items, resolved={"/opt/link.sh": "/opt/real.sh"})
    assert list(grouped) == ["/opt/real.sh"]
    assert [item["rule"] for item in grouped["/opt/real.sh"]] == [ESCALATION["rule"], "ops ALL=(root) /opt/real.sh"]
    assert index_escalations(items) == {"/opt/link.sh": [items[0]], "/opt/real.sh": [items[1]]}


def test_collect_script_metadata_without_paths_returns_three_empty_mappings() -> None:
    # Regression: this used to return a 2-tuple and crash the analyze phase with a ValueError.
    assert asyncio.run(collect_script_metadata(_context(NO_DIR, None), set())) == ({}, {}, {})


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

    ctx = _context(NO_DIR, None)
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


class _FakeAgent:
    """Stands in for AgentRunner: records every prompt, reports the given usage blocks and replies (or raises)."""

    def __init__(self, replies: dict[str, str | Exception], usage: dict[str, list[object | None]] | None = None):
        self.replies = replies
        self.usage = usage or {}
        self.seen: list[dict[str, object]] = []

    async def run(self, **kwargs):
        self.seen.append(kwargs)
        for block in self.usage.get(kwargs["agent_name"], []):
            kwargs["on_usage"](block)
        reply = self.replies.get(kwargs["agent_name"], "[]")
        if isinstance(reply, Exception):
            raise reply
        return reply


def test_analyze_phase_extracts_escalations_then_verifies_scripts(tmp_path: Path) -> None:
    text = "user ALL=(root) NOPASSWD: /bin/bash /opt/a/b.sh *\n"
    local = _write_sudoers(tmp_path, "/etc/sudoers", text)
    extracted = [
        ESCALATION,
        {
            **ESCALATION,
            "rule": "ops ALL=(root) /opt/link.sh",
            "script_path": "/opt/link.sh",
            "command": "sudo /opt/link.sh",
        },
        {**ESCALATION, "rule": "user ALL=(root) /usr/bin/vi /etc/hosts", "script_path": "/usr/bin/vi"},
        {**ESCALATION, "rule": "user ALL=(root) /opt/missing.sh", "script_path": "/opt/missing.sh"},
        {**ESCALATION, "rule": "user ALL=(root) visudo", "script_path": "visudo", "command": "sudo visudo"},
        {**ESCALATION, "rule": "user ALL=(root) sudoedit /etc/sudoers", "script_path": "/etc/sudoers"},
        {**ESCALATION, "rule": "user ALL=(root) ALL", "script_path": "", "command": "sudo -i"},
    ]
    ctx = _context(
        tmp_path,
        _FakeTools(
            metadata={
                "/opt/a/b.sh": _info("/opt/a/b.sh"),
                "/opt/link.sh": _info("/opt/link.sh", "lrwxrwxrwx"),
                "/opt/real.sh": _info("/opt/real.sh"),
                "/usr/bin/vi": _info("/usr/bin/vi"),
            },
            links={"/opt/link.sh": "/opt/real.sh"},
        ),
    )
    ctx.sudoers_files = ["/etc/sudoers"]
    ctx.downloaded["/etc/sudoers"] = local
    agent = _FakeAgent({"analyze[/etc/sudoers]": f"Result:\n```json\n{json.dumps(extracted)}\n```"})
    phase = AnalyzePhase(ctx, agent)  # type: ignore[arg-type]

    data, md = asyncio.run(phase.execute())

    # One agent per sudoers file: the file content goes in the prompt, and it gets no tools.
    assert [call["agent_name"] for call in agent.seen] == ["analyze[/etc/sudoers]"]
    assert agent.seen[0]["allowed_tools"] == []
    assert agent.seen[0]["system_prompt"] == "sys"
    assert f"analyze /etc/sudoers | {local} | {text.strip()}" in agent.seen[0]["user_prompt"]

    items = [{**item, "config": "/etc/sudoers"} for item in extracted]
    assert data["escalations"] == items
    assert data["files_analyzed"] == ["/etc/sudoers"]
    # Only scripts confirmed on the host go to phase 3; a symlink is replaced by its actual path.
    assert data["script_paths"] == ["/opt/a/b.sh", "/opt/real.sh", "/usr/bin/vi"]
    assert data["resolved"] == {"/opt/link.sh": "/opt/real.sh"}
    assert data["metadata"] == {path: _info(path) for path in data["script_paths"]}
    assert data["dropped"] == {
        "/opt/missing.sh": MISSING_ON_REMOTE,
        "visudo": NON_ABSOLUTE_SCRIPT,
        "/etc/sudoers": SUDOERS_ITSELF,
        "/opt/link.sh": "symbolic link — replaced by actual path /opt/real.sh",
    }
    # Rule mappings cover every referenced script, including the ones dropped below.
    assert data["script_rules"] == {
        "/opt/a/b.sh": [ESCALATION["rule"]],
        "/opt/real.sh": ["ops ALL=(root) /opt/link.sh"],
        "/usr/bin/vi": ["user ALL=(root) /usr/bin/vi /etc/hosts"],
        "/opt/missing.sh": ["user ALL=(root) /opt/missing.sh"],
        "visudo": ["user ALL=(root) visudo"],
        "/etc/sudoers": ["user ALL=(root) sudoedit /etc/sudoers"],
    }
    assert ctx.state.escalations == items
    assert ctx.script_paths == set(data["script_paths"])
    assert ctx.script_rules == data["script_rules"]
    by_rule = {item["rule"]: item for item in items}
    assert ctx.script_escalations == {
        "/opt/a/b.sh": [by_rule[ESCALATION["rule"]]],
        "/opt/real.sh": [by_rule["ops ALL=(root) /opt/link.sh"]],
        "/usr/bin/vi": [by_rule["user ALL=(root) /usr/bin/vi /etc/hosts"]],
        "/opt/missing.sh": [by_rule["user ALL=(root) /opt/missing.sh"]],
        "visudo": [by_rule["user ALL=(root) visudo"]],
        "/etc/sudoers": [by_rule["user ALL=(root) sudoedit /etc/sudoers"]],
    }
    assert ctx.script_metadata == data["metadata"]

    assert "> 分析进度：1/1 文件已分析（全部完成）" in md
    assert "提权路径：user -> root" in md
    assert "执行命令：`sudo /bin/bash /opt/a/b.sh`" in md
    assert "脚本路径：`/opt/a/b.sh`" in md and "Owner: root:root" in md
    assert "脚本路径：`/opt/link.sh`" in md and "（符号链接，实际路径为 `/opt/real.sh`）" in md
    assert "脚本路径：（无，命令不是单个具体文件）" in md
    assert "校验时移除的路径" in md and f"`visudo` — {NON_ABSOLUTE_SCRIPT}" in md


def test_analyze_phase_run_saves_agent2_artifacts(tmp_path: Path) -> None:
    local = _write_sudoers(tmp_path, "/etc/sudoers", "Defaults env_reset\n")
    ctx = _context(tmp_path, _FakeTools({}, {}))
    ctx.sudoers_files = ["/etc/sudoers"]
    ctx.downloaded["/etc/sudoers"] = local

    md_path = asyncio.run(AnalyzePhase(ctx, _FakeAgent({})).run())  # type: ignore[arg-type]

    assert md_path == tmp_path / "agent2.md"
    data = load_phase_result(tmp_path, 2)
    assert data is not None
    assert data["title"] == "Analyze" and data["model"] == "gpt-4o"
    assert data["escalations"] == [] and data["files_analyzed"] == ["/etc/sudoers"]
    assert data["script_paths"] == [] and data["script_rules"] == {} and data["metadata"] == {}
    assert md_path.read_text(encoding="utf-8").startswith("# Agent 2 · Analyze")
    assert "（无授权规则或分析失败）" in md_path.read_text(encoding="utf-8")


def test_analyze_phase_records_token_usage_in_its_artifacts(tmp_path: Path, usage_block) -> None:
    local = _write_sudoers(tmp_path, "/etc/sudoers", "Defaults env_reset\n")
    ctx = _context(tmp_path, _FakeTools({}, {}))
    ctx.sudoers_files = ["/etc/sudoers"]
    ctx.downloaded["/etc/sudoers"] = local
    agent = _FakeAgent({}, usage={"analyze[/etc/sudoers]": [usage_block(1234, 56), None]})

    md_path = asyncio.run(AnalyzePhase(ctx, agent).run())  # type: ignore[arg-type]

    totals = TokenUsage(
        api_calls=2, api_calls_without_usage=1, prompt_tokens=1234, completion_tokens=56, total_tokens=1290
    ).as_dict()
    data = load_phase_result(tmp_path, 2)
    assert data is not None and data["usage"] == {**totals, "agents": {"analyze[/etc/sudoers]": totals}}
    assert ctx.state.usage.summary()["phases"] == {"2": {**totals, "restored": False}}
    # The Markdown header shows the same numbers.
    header = "- Token 用量：prompt=1,234，completion=56，total=1,290（2 次请求，1 个 Agent；1 次请求未返回用量）"
    assert header in md_path.read_text(encoding="utf-8")


def test_analyze_phase_keeps_going_when_one_agent_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first = _write_sudoers(tmp_path, "/etc/sudoers", "user ALL=(root) /opt/a/b.sh\n")
    second = _write_sudoers(tmp_path, "/etc/sudoers.d/ops", "ops ALL=(root) /bin/bash\n")
    ctx = _context(tmp_path, _FakeTools({"/opt/a/b.sh": _info("/opt/a/b.sh")}, {}))
    ctx.sudoers_files = ["/etc/sudoers", "/etc/sudoers.d/ops"]
    ctx.downloaded.update({"/etc/sudoers": first, "/etc/sudoers.d/ops": second})
    agent = _FakeAgent(
        {"analyze[/etc/sudoers]": json.dumps([ESCALATION]), "analyze[/etc/sudoers.d/ops]": RuntimeError("boom")}
    )
    saved: list[str] = []
    original = AnalyzePhase.__dict__["_persist"]

    def record(self: AnalyzePhase, data: dict, total: int, failed: int) -> None:
        saved.append(self._render(data, self._progress(data["files_analyzed"], total, failed, final=False)))
        original(self, data, total, failed)

    monkeypatch.setattr(AnalyzePhase, "_persist", record)
    phase = AnalyzePhase(ctx, agent)  # type: ignore[arg-type]

    data, md = asyncio.run(phase.execute())

    assert [call["agent_name"] for call in agent.seen] == ["analyze[/etc/sudoers]", "analyze[/etc/sudoers.d/ops]"]
    assert data["escalations"] == [{**ESCALATION, "config": "/etc/sudoers"}]
    assert data["files_analyzed"] == ["/etc/sudoers", "/etc/sudoers.d/ops"]
    assert data["script_paths"] == ["/opt/a/b.sh"]  # the failing file does not stop the verification
    assert ctx.state.errors == ["analyze agent failed for /etc/sudoers.d/ops: boom"]
    assert "> 分析进度：2/2 文件已分析（存在失败 Agent）" in md
    # After every batch the items so far are saved, never claiming completion before the scripts are verified.
    header = "\n\n按 sudoers 文件整理的提权路径、提权脚本与执行命令（LLM 解析）"
    assert [text[: text.index(header)] for text in saved] == [
        "> 分析进度：1/2 文件已分析（未全部完成）",
        "> 分析进度：2/2 文件已分析（未全部完成）",
    ]
    assert all("脚本路径：**0**" in text for text in saved)  # nothing verified yet


def test_analyze_phase_load_saved_restores_escalations(tmp_path: Path) -> None:
    item = {**ESCALATION, "config": "/etc/sudoers"}
    usage = {
        "api_calls": 1,
        "prompt_tokens": 800,
        "completion_tokens": 40,
        "total_tokens": 840,
        "agents": {"analyze[/etc/sudoers]": {"api_calls": 1, "prompt_tokens": 800}},
    }
    save_phase_result(
        tmp_path,
        2,
        "Analyze",
        {
            "escalations": [item, "junk"],
            "files_analyzed": ["/etc/sudoers"],
            "script_paths": ["/opt/real.sh"],
            "script_rules": {"/opt/real.sh": [item["rule"]]},
            "metadata": {"/opt/real.sh": "Owner: root:root"},
            "resolved": {"/opt/a/b.sh": "/opt/real.sh"},
            "usage": usage,
        },
        "x",
    )
    ctx = _context(tmp_path, None)
    AnalyzePhase(ctx, None).load_saved()  # type: ignore[arg-type]
    assert ctx.state.escalations == [item]
    assert ctx.script_paths == {"/opt/real.sh"}
    assert ctx.script_escalations == {"/opt/real.sh": [item]}  # the saved symlink mapping is applied
    assert ctx.script_rules == {"/opt/real.sh": [item["rule"]]}
    assert ctx.script_metadata == {"/opt/real.sh": "Owner: root:root"}
    # The tokens spent by the earlier run are back in the ledger, flagged as restored.
    assert ctx.state.usage.phase_dict(2) == {
        **TokenUsage(api_calls=1, prompt_tokens=800, completion_tokens=40, total_tokens=840).as_dict(),
        "agents": {"analyze[/etc/sudoers]": TokenUsage(api_calls=1, prompt_tokens=800).as_dict()},
    }
    assert ctx.state.usage.summary()["phases"]["2"]["restored"] is True


def test_analyze_phase_load_saved_accepts_results_from_before_the_llm_phase(tmp_path: Path) -> None:
    save_phase_result(
        tmp_path,
        2,
        "Analyze",
        {
            "per_file": {},
            "script_paths": ["/opt/a.sh"],
            "script_rules": {"/opt/a.sh": ["alice ALL = /opt/a.sh"]},
            "metadata": {},
        },
        "x",
    )
    ctx = _context(tmp_path, None)
    AnalyzePhase(ctx, None).load_saved()  # type: ignore[arg-type]
    assert ctx.state.escalations == [] and ctx.script_escalations == {}
    assert ctx.script_rules == {"/opt/a.sh": ["alice ALL = /opt/a.sh"]}
    assert ctx.script_paths == {"/opt/a.sh"}


def test_analyze_phase_load_saved_tolerant() -> None:
    phase = AnalyzePhase(_context(NO_DIR, None), None)  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match=r"agent2\.json"):
        phase.load_saved()
    phase.load_saved(tolerant=True)  # only warns
    assert phase.ctx.script_paths == set()
