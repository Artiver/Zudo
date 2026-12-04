from __future__ import annotations

import json
from pathlib import Path

import pytest

from zudo.config import AgentConfig
from zudo.pipeline.context import CollectionState
from zudo.pipeline.phases.download import recover_downloaded
from zudo.reporting import (
    load_phase_result,
    phase_json_path,
    render_analyze,
    render_audit,
    render_discovery,
    render_download,
    render_judge,
    save_manifest,
    save_phase_result,
    save_report,
)


def test_save_and_load_phase_result_round_trip(tmp_path: Path) -> None:
    md_path = save_phase_result(tmp_path, 4, "Audit", {"findings": [], "files_audited": ["/a.sh"]}, "body text\n", "m1")
    assert md_path == tmp_path / "agent4.md"
    assert phase_json_path(tmp_path, 4) == tmp_path / "agent4.json"

    data = load_phase_result(tmp_path, 4)
    assert data is not None
    assert data["phase"] == 4 and data["title"] == "Audit" and data["model"] == "m1"
    assert data["findings"] == [] and data["files_audited"] == ["/a.sh"]
    assert "generated_at" in data

    md = md_path.read_text(encoding="utf-8")
    assert md.startswith("# Agent 4 · Audit")
    assert "- 模型：m1" in md
    assert "Token 用量" not in md  # the header only shows the usage of the LLM-driven phases
    assert md.rstrip().endswith("body text")

    assert load_phase_result(tmp_path, 5) is None


def test_phase_result_header_shows_the_token_usage_of_llm_phases(tmp_path: Path) -> None:
    usage = {
        "api_calls": 3,
        "api_calls_without_usage": 1,
        "prompt_tokens": 12345,
        "completion_tokens": 678,
        "total_tokens": 13023,
        "cached_tokens": 4096,
        "reasoning_tokens": 0,
        "agents": {"audit[/a.sh]": {}, "audit[/b.sh]": {}},
    }
    md_path = save_phase_result(tmp_path, 4, "Audit", {"findings": [], "usage": usage}, "body text\n", "m")

    md = md_path.read_text(encoding="utf-8")
    header = (
        "- Token 用量：prompt=12,345，completion=678，total=13,023"
        "（3 次请求，2 个 Agent；缓存命中 4,096；1 次请求未返回用量）"
    )
    assert header in md
    assert md.index("- 模型：m") < md.index("- Token 用量") < md.index("body text")  # a header line, after the model


def test_load_phase_result_rejects_corrupted_file(tmp_path: Path) -> None:
    phase_json_path(tmp_path, 1).write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="corrupted phase result file"):
        load_phase_result(tmp_path, 1)


def test_save_report_and_manifest(tmp_path: Path) -> None:
    report = save_report(tmp_path, "audit_report.json", "m", {"files_audited": ["/a"]}, ["boom"], "1/1 done")
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["model"] == "m" and data["files_audited"] == ["/a"]
    assert data["errors"] == ["boom"] and data["progress"] == "1/1 done" and "generated_at" in data

    state = CollectionState(output_dir=tmp_path, errors=["e"])
    local_copy = tmp_path / "f"
    local_copy.write_bytes(b"sudoers")
    state.add_file("/etc/sudoers", local_copy)
    state.audit_findings.append({"severity": "high"})
    manifest = save_manifest(state, AgentConfig(api_key="x").model, {"start_phase": 1})
    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert data["output_dir"] == str(tmp_path)
    assert data["files"][0]["remote_path"] == "/etc/sudoers" and len(data["files"][0]["sha256"]) == 64
    assert data["errors"] == ["e"] and data["audit_findings"] == [{"severity": "high"}]
    assert data["start_phase"] == 1


def test_recover_downloaded_prefers_agent3_json_then_scans_staging_dir(tmp_path: Path) -> None:
    # Nothing there yet.
    assert recover_downloaded(tmp_path) == {}

    # Fallback: scan the local mirror of the staging dir.
    mirror = tmp_path / "zudo" / "etc" / "sudoers.d"
    mirror.mkdir(parents=True)
    (mirror / "ops").write_text("x", encoding="utf-8")
    (tmp_path / "zudo" / "opt" / "tool.sh").parent.mkdir()
    (tmp_path / "zudo" / "opt" / "tool.sh").write_text("y", encoding="utf-8")
    scanned = recover_downloaded(tmp_path)
    assert set(scanned) == {"/etc/sudoers.d/ops", "/opt/tool.sh"}
    assert scanned["/opt/tool.sh"] == tmp_path / "zudo" / "opt" / "tool.sh"

    # Preferred: the mapping saved in agent3.json (entries whose local file is gone are skipped).
    save_phase_result(
        tmp_path, 3, "Download", {"downloaded": {"/etc/sudoers": str(mirror / "ops"), "/gone": "/nowhere"}}, "x"
    )
    assert recover_downloaded(tmp_path) == {"/etc/sudoers": mirror / "ops"}


def test_renders(tmp_path: Path) -> None:
    discovery = render_discovery(["/etc/sudoers"], ["oops"], {"/etc/sudoers": "4 rule(s)"})
    assert "/etc/sudoers" in discovery and "4 rule(s)" in discovery and "oops" in discovery

    item = {
        "config": "/etc/sudoers",
        "rule": "user ALL=(root) NOPASSWD: /bin/bash /opt/a/b.sh *",
        "escalation_path": "user -> root",
        "script_path": "/opt/a/b.sh",
        "command": "sudo /bin/bash /opt/a/b.sh",
    }
    analyze = render_analyze(
        [item, {**item, "rule": "user ALL=(root) ALL", "script_path": "", "command": "sudo -i"}],
        ["/etc/sudoers"],
        ["/opt/a/b.sh"],
        {"/opt/a/b.sh": "Owner: root:root"},
        {"/opt/dir/": "sudoers directory specification"},
        progress="1/1 文件已分析（全部完成）",
    )
    assert "> 分析进度：1/1 文件已分析（全部完成）" in analyze
    assert "提权路径：user -> root" in analyze and "执行命令：`sudo /bin/bash /opt/a/b.sh`" in analyze
    assert "脚本路径：`/opt/a/b.sh`" in analyze and "Owner: root:root" in analyze
    assert "脚本路径：（无，命令不是单个具体文件）" in analyze
    assert "sudoers directory specification" in analyze

    download = render_download({"/a": tmp_path / "a", "/b": tmp_path / "b"})
    assert download.index("| `/a` |") < download.index("| `/b` |")

    findings = [
        {"severity": "low", "title": "L", "file": "/l.sh", "poc": "run l", "code_snippet": "1: l"},
        {"severity": "high", "title": "H", "file": "/h.sh", "poc": "run h"},
    ]
    audit = render_audit(findings, ["/h.sh", "/l.sh"], "2/2 文件已审计（全部完成）").replace(
        "\r\n", "\n"
    )  # templates may carry CRLF
    assert "**high**: 1, **low**: 1" in audit  # ordered by severity, high first
    assert audit.index("[HIGH] H") < audit.index("[LOW] L")
    assert "```bash\nrun h\n```\n" in audit and "1: l" in audit
    assert "> 审计进度：2/2 文件已审计（全部完成）" in audit

    judged = [
        {
            "severity": "high",
            "title": "H",
            "file": "/h.sh",
            "poc": "run h\nls -la /opt",
            "judge": {"verdict": "confirmed", "reasoning": "yes", "severity_adjusted": "medium"},
        },
        {"severity": "low", "title": "L", "file": "/h.sh"},
    ]
    judge_md = render_judge(judged, ["/h.sh"], "1/2 项发现在 1 个文件上完成判定（存在失败 Agent）").replace(
        "\r\n", "\n"
    )
    assert "**可触发**: 1, **未判定**: 1" in judge_md
    assert "原级别：high → 判定后级别：medium" in judge_md
    assert "**[可触发]** H" in judge_md and "**[未判定]** L" in judge_md
    # The PoC is a code block indented into the finding's list item, so every line of it gets the indent.
    assert "  - **POC**：\n    ```bash\n    run h\n    ls -la /opt\n    ```\n" in judge_md
    assert judge_md.count("**POC**") == 1  # a finding without a PoC gets no block


def test_render_judge_draws_the_call_chain_as_a_tree() -> None:
    def chain(call_chain: str) -> str:
        finding = {
            "severity": "high",
            "title": "H",
            "file": "/h.sh",
            "judge": {"verdict": "confirmed", "call_chain": call_chain},
        }
        return render_judge([finding], ["/h.sh"]).replace("\r\n", "\n")

    # Each level sits 4 spaces deeper than the previous one; an ASCII arrow inside a level is kept.
    # The tree is the last block of the document, which ends without a trailing newline.
    tree = chain("sudo /h.sh → main()（第 12 行） -> write_log() → 漏洞行 132")
    assert "  - **调用链**：\n    ```\n    sudo /h.sh\n" in tree
    assert tree.endswith("        └── main()（第 12 行） -> write_log()\n            └── 漏洞行 132\n    ```")
    # Without a "→", the ASCII arrow is what splits the levels.
    ascii_tree = chain("sudo /h.sh -> main() -> write_log()")
    assert ascii_tree.endswith("        └── main()\n            └── write_log()\n    ```")
    # A free-form description of where the chain breaks has no levels to split and stays inline.
    plain = chain("fn() 定义于第 80 行，但全脚本无任何调用点")
    assert plain.endswith("  - **调用链**：fn() 定义于第 80 行，但全脚本无任何调用点")
    # A verdict without a call chain, or a finding without any verdict, shows no call chain line at all.
    bare = [
        {"severity": "low", "title": "L", "file": "/h.sh", "judge": {"verdict": "refuted"}},
        {"severity": "low", "title": "M", "file": "/h.sh"},
    ]
    assert "调用链" not in render_judge(bare, ["/h.sh"])
