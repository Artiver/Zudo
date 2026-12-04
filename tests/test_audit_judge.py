from __future__ import annotations

from pathlib import Path

from zudo.pipeline.phase import read_truncated
from zudo.pipeline.phases.audit import clamp_snippet, is_script
from zudo.pipeline.phases.judge import group_findings_by_file, normalize_verdict


def test_is_script() -> None:
    assert is_script("/opt/deploy.sh")
    assert is_script("/opt/tool.py")
    assert not is_script("/etc/sudoers")
    assert not is_script("/opt/README.md")


def test_clamp_snippet_caps_lines_but_keeps_short_ones() -> None:
    long = {"code_snippet": "\n".join(f"{n}: line" for n in range(1, 21))}
    clamp_snippet(long)
    assert long["code_snippet"].splitlines() == [f"{n}: line" for n in range(1, 11)] + ["...[截断]"]

    short = {"code_snippet": "1: ok"}
    clamp_snippet(short)
    assert short == {"code_snippet": "1: ok"}

    for empty in ({}, {"code_snippet": ""}, {"code_snippet": None}, {"code_snippet": 5}):
        clamp_snippet(empty)
        assert empty.get("code_snippet") in (None, "", 5)


def test_read_truncated(tmp_path: Path) -> None:
    script = tmp_path / "a.sh"
    script.write_text("x" * 50, encoding="utf-8")
    assert read_truncated(script, limit=100) == "x" * 50
    assert read_truncated(script, limit=10) == "x" * 10 + "\n...[truncated 40 chars]"


def test_group_findings_by_file() -> None:
    findings = [{"file": "/a"}, {"file": "/b"}, {"file": "/a"}, {}, {"file": "  "}]
    assert group_findings_by_file(findings) == {"/a": [0, 2], "/b": [1]}


def test_normalize_verdict_keeps_contract_and_defaults() -> None:
    verdict = normalize_verdict(
        {
            "verdict": " Confirmed ",
            "severity_adjusted": "Medium",
            "preconditions": ["dir writable", 3],
            "call_chain": "main() -> f() -> 42",
            "evidence": ["namei /opt", "ls -la"],
            "reasoning": "all preconditions hold",
            "extra": "dropped",
        },
        "high",
    )
    assert verdict == {
        "verdict": "confirmed",
        "severity_adjusted": "medium",
        "preconditions": ["dir writable", "3"],
        "call_chain": "main() -> f() -> 42",
        "evidence": ["namei /opt", "ls -la"],
        "reasoning": "all preconditions hold",
    }


def test_normalize_verdict_falls_back_on_garbage() -> None:
    assert normalize_verdict(None, "high")["verdict"] == "uncertain"
    assert normalize_verdict({"verdict": "maybe"}, "high")["verdict"] == "uncertain"
    fallback = normalize_verdict({"verdict": "refuted", "severity_adjusted": "critical"}, "low")
    assert fallback["severity_adjusted"] == "low"  # unknown level -> original severity
    assert fallback["preconditions"] == [] and fallback["evidence"] == []
