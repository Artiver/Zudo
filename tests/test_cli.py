from __future__ import annotations

from pathlib import Path

import pytest
from loguru import logger

from zudo.cli import create_parser, log_summary, main, validate_args
from zudo.pipeline.context import CollectionState
from zudo.pipeline.phase import AUDIT_ONLY_PHASE


@pytest.fixture
def logs() -> list[str]:
    """Capture loguru output (including the levels the CLI configures) into a list."""
    records: list[str] = []
    handler_id = logger.add(lambda message: records.append(str(message)), level="INFO", format="{level} {message}")
    yield records
    logger.remove(handler_id)


def parse(argv: list[str]):
    return create_parser().parse_args(argv)


def test_defaults() -> None:
    args = parse(["-d", "out"])
    assert args.start_phase == 1 and args.port == 22 and args.verbose is False
    assert args.proxy_port is None  # typed int, applied only together with --proxy-ip


def test_proxy_port_is_an_int() -> None:
    assert parse(["-d", "out", "--proxy-ip", "10.0.0.1", "--proxy-port", "8181"]).proxy_port == 8181


@pytest.mark.parametrize(
    "argv",
    [
        ["-d", "out", "-s", "0"],
        ["-d", "out", "-s", "6"],
        ["-d", "out", "--proxy-ip", "10.0.0.1"],
        ["-d", "out", "--proxy-port", "8181"],
        ["-d", "out"],
    ],
)
def test_validate_args_rejects_inconsistent_arguments(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        validate_args(create_parser(), parse(argv))
    assert excinfo.value.code == 2


@pytest.mark.parametrize(
    "argv",
    [
        ["-d", "out", "-i", "h", "-u", "u", "-p", "p"],
        ["-d", "out", "-i", "h", "-u", "u", "-p", "p", "--proxy-ip", "10.0.0.1", "--proxy-port", "8181", "-s", "5"],
        ["-d", "out", "-s", str(AUDIT_ONLY_PHASE)],
    ],
)
def test_validate_args_accepts_consistent_arguments(argv: list[str]) -> None:
    validate_args(create_parser(), parse(argv))


def test_main_exits_with_usage_error_before_running_anything(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    monkeypatch.setattr("sys.argv", ["zudo", "-d", "out", "-s", "9"])
    with pytest.raises(SystemExit) as excinfo:
        main()
    assert excinfo.value.code == 2
    assert "--start-phase must be between 1 and 5" in capsys.readouterr().err


def test_log_summary_reports_high_findings_verdicts_and_errors(logs: list[str]) -> None:
    state = CollectionState(
        output_dir=Path("/out"),
        files=[{"remote_path": "/etc/sudoers"}],
        errors=["download staging did not produce a local copy of /x"],
        audit_findings=[
            {"severity": "high", "file": "/a.sh", "title": "Shell escape", "judge": {"verdict": "confirmed"}},
            {"severity": "high", "file": "/b.sh", "title": "Writable path", "judge": {"verdict": "refuted"}},
            {"severity": "low", "file": "/c.sh", "title": "Info leak", "judge": {"verdict": "uncertain"}},
        ],
    )
    log_summary(state)
    text = "\n".join(logs)
    assert "Collected 1 file(s)" in text
    assert "3 privilege-escalation finding(s), 2 high; judge: confirmed=1, refuted=1, uncertain=1" in text
    assert "agent5.md / judge_report.json" in text
    assert "[high] /a.sh: Shell escape" in text and "[high] /b.sh: Writable path" in text
    assert "None" not in text  # regression: the old code logged finding["issue"], a field the schema does not have
    assert "Errors (1)" in text and "download staging" in text
    assert "Tokens:" not in text  # no phase made an API call


def test_log_summary_reports_the_token_usage_of_every_phase(logs: list[str], usage_block) -> None:
    state = CollectionState(output_dir=Path("/out"))
    state.usage.record(2, "analyze[/etc/sudoers]", usage_block(100, 10))
    state.usage.record(4, "audit[/a.sh]", usage_block(200, 20))
    state.usage.record(4, "audit[/a.sh]", None)
    state.usage.restore(5, {"api_calls": 1, "prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6})

    log_summary(state)

    text = "\n".join(logs)
    assert "Tokens: analyze=110, audit=220, judge=6 [restored]; total=336 (4 API call(s))" in text


def test_log_summary_without_findings_still_logs_errors(logs: list[str]) -> None:
    state = CollectionState(output_dir=Path("/out"), errors=["boom"])
    log_summary(state)
    text = "\n".join(logs)
    assert "no privilege-escalation findings" in text
    assert "Errors (1)" in text and "boom" in text
