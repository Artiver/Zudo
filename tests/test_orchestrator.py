"""Orchestration flow with the phases' work stubbed out: who runs, in which order, for each ``-s``."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from zudo.config import AgentConfig
from zudo.pipeline.context import CollectionState, PipelineContext
from zudo.pipeline.orchestrator import SudoCollectionPipeline
from zudo.pipeline.phase import AgentPhase, Phase
from zudo.pipeline.phases import AnalyzePhase, AuditPhase, DiscoveryPhase, DownloadPhase, JudgePhase


class Recorder:
    """Replaces every phase's ``execute`` with a stub that notes the phase and saves a result."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def fake_execute(phase: type[Phase]):
            async def execute(phase_instance: Phase):
                self.calls.append(phase.title)
                if phase is DiscoveryPhase:
                    phase_instance.ctx.sudoers_files = ["/etc/sudoers"]
                if phase in (AuditPhase, JudgePhase):
                    phase_instance.ctx.state.audit_findings.append(
                        {"severity": "high", "file": "/opt/a.sh", "title": "t"}
                    )
                return {"phase": phase.title}, f"body of {phase.title}"

            return execute

        for phase in (DiscoveryPhase, AnalyzePhase, DownloadPhase, AuditPhase, JudgePhase):
            monkeypatch.setattr(phase, "execute", fake_execute(phase))


@pytest.fixture
def recorder(monkeypatch: pytest.MonkeyPatch) -> Recorder:
    rec = Recorder()
    rec.install(monkeypatch)
    return rec


@pytest.fixture
def output_dir(tmp_path: Path) -> Path:
    """A previous run's artifacts: phases 1-4 saved, with one downloaded script still on disk."""
    script = tmp_path / "zudo" / "opt" / "a.sh"
    script.parent.mkdir(parents=True)
    script.write_text("echo hi\n", encoding="utf-8")
    usage = {
        "api_calls": 2,
        "prompt_tokens": 20,
        "completion_tokens": 4,
        "total_tokens": 24,
        "agents": {"analyze[/etc/sudoers]": {"api_calls": 2, "prompt_tokens": 20}},
    }
    saved = {
        1: {"sudoers_files": ["/etc/sudoers"], "downloaded": {}},
        2: {"script_paths": ["/opt/a.sh"], "script_rules": {}, "metadata": {}, "per_file": {}, "usage": usage},
        3: {"downloaded": {"/opt/a.sh": str(script)}},
        4: {
            "findings": [{"severity": "high", "file": "/opt/a.sh"}],
            "files_audited": ["/opt/a.sh"],
            "usage": usage,
        },
    }
    for phase, data in saved.items():
        (tmp_path / f"agent{phase}.json").write_text(json.dumps({"phase": phase, **data}), encoding="utf-8")
    return tmp_path


def run(output_dir: Path, start_phase: int) -> CollectionState:
    config = AgentConfig(api_key="test-key", agent_concurrency=1)
    return asyncio.run(SudoCollectionPipeline(None, output_dir, config, start_phase).run())


@pytest.mark.parametrize(
    ("start_phase", "titles", "artifacts", "restored_usage"),
    [
        (1, ["Discovery", "Analyze", "Download", "Audit", "Judge"], ["1", "2", "3", "4", "5"], []),
        (2, ["Analyze", "Download", "Audit", "Judge"], ["2", "3", "4", "5"], []),
        (3, ["Download", "Audit", "Judge"], ["3", "4", "5"], ["2"]),
        (4, ["Audit"], ["4"], ["2"]),  # audit only: fully local, judge needs the live host
        (5, ["Judge"], ["5"], ["2", "4"]),
    ],
)
def test_phase_flow_per_start_phase(
    output_dir: Path,
    recorder: Recorder,
    start_phase: int,
    titles: list[str],
    artifacts: list[str],
    restored_usage: list[str],
) -> None:
    state = run(output_dir, start_phase)
    assert recorder.calls == titles
    assert state.output_dir == output_dir
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["start_phase"] == start_phase
    assert sorted(manifest["phase_artifacts"]) == artifacts
    # The stubbed phases make no API call; the manifest only reports the usage of the phases
    # skipped by -s, restored from the earlier run's artifacts and flagged as such.
    assert sorted(manifest["usage"]["phases"]) == restored_usage
    assert all(manifest["usage"]["phases"][phase]["restored"] for phase in restored_usage)
    assert manifest["usage"]["total"]["prompt_tokens"] == 20 * len(restored_usage)


def test_audit_only_runs_without_ssh_and_recover_downloaded_from_artifacts(
    output_dir: Path, recorder: Recorder
) -> None:
    state = run(output_dir, 4)
    assert recorder.calls == ["Audit"]
    assert state.audit_findings  # produced by the stubbed audit phase


def test_judge_only_recovers_findings_from_agent4(output_dir: Path, recorder: Recorder) -> None:
    state = run(output_dir, 5)
    assert recorder.calls == ["Judge"]
    # The saved phase-4 finding is loaded first; the stubbed judge phase then appends its own.
    assert state.audit_findings[0] == {"severity": "high", "file": "/opt/a.sh"}
    assert len(state.audit_findings) == 2


def test_missing_earlier_artifacts_raise_a_helpful_error(tmp_path: Path, recorder: Recorder) -> None:
    with pytest.raises(RuntimeError, match="-s 1"):
        run(tmp_path, 4)


def _context(tmp_path: Path, tools: object, prompts: dict[str, tuple[str, str]]) -> PipelineContext:
    return PipelineContext(
        ssh=None,
        config=AgentConfig(api_key="k"),
        state=CollectionState(output_dir=tmp_path),
        tools=tools,
        agent_semaphore=asyncio.Semaphore(1),
        prompts=prompts,
        start_phase=1,
    )


def test_require_ssh_fails_clearly_without_connection(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="needs an SSH connection"):
        _context(tmp_path, None, {}).require_ssh()


def test_agent_phase_renders_prompt_and_extracts_json(tmp_path: Path) -> None:
    class FakeAgent:
        def __init__(self) -> None:
            self.seen: dict[str, object] = {}

        async def run(self, **kwargs):
            self.seen = kwargs
            return 'here you go: [{"verdict": "confirmed"}, "junk"]'

    agent = FakeAgent()
    ctx = _context(tmp_path, None, {"judge": ("be strict", "judge {path} with {rules} / {metadata}")})
    phase = JudgePhase(ctx, agent)  # type: ignore[arg-type]
    assert isinstance(phase, AgentPhase)

    assert phase.script_context("/missing") == ("（未找到引用该文件的 sudoers 规则）", "（未采集到该文件的元数据）")
    ctx.script_rules["/opt/a.sh"] = ["alice ALL = /opt/a.sh"]
    ctx.script_metadata["/opt/a.sh"] = "Owner: root:root"
    rules, metadata = phase.script_context("/opt/a.sh")
    assert (rules, metadata) == ("- alice ALL = /opt/a.sh", "Owner: root:root")

    result = asyncio.run(
        phase.ask_agent(
            "judge", agent_name="j", allowed_tools={"namei"}, path="/opt/a.sh", rules=rules, metadata=metadata
        )
    )
    assert result == [{"verdict": "confirmed"}]
    assert agent.seen["system_prompt"] == "be strict"
    assert agent.seen["user_prompt"] == "judge /opt/a.sh with - alice ALL = /opt/a.sh / Owner: root:root"
    assert agent.seen["agent_name"] == "j"
    assert [tool["function"]["name"] for tool in agent.seen["allowed_tools"]] == ["namei"]  # type: ignore[index]


def test_script_context_prefers_the_phase2_escalation_items(tmp_path: Path) -> None:
    phase = JudgePhase(_context(tmp_path, None, {}), None)  # type: ignore[arg-type]
    ctx = phase.ctx
    ctx.script_rules["/opt/a.sh"] = ["alice ALL=(root) /opt/a.sh"]
    ctx.script_metadata["/opt/a.sh"] = "Owner: root:root"
    assert phase.script_context("/opt/a.sh") == ("- alice ALL=(root) /opt/a.sh", "Owner: root:root")

    ctx.script_escalations["/opt/a.sh"] = [
        {"rule": "alice ALL=(root) /opt/a.sh", "escalation_path": "alice -> root", "command": "sudo /opt/a.sh"},
        {"rule": "", "escalation_path": "", "command": ""},
    ]
    assert phase.script_context("/opt/a.sh") == (
        "- `alice ALL=(root) /opt/a.sh`\n  提权路径：alice -> root；执行命令：`sudo /opt/a.sh`\n"
        "- `（规则文本缺失）`\n  提权路径：?；执行命令：`?`",
        "Owner: root:root",
    )
