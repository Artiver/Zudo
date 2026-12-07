from __future__ import annotations

import asyncio
import signal
from collections.abc import Callable, Coroutine
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx2
import pytest
from loguru import logger
from openai import AuthenticationError

from zudo.cli import (
    EXIT_INTERRUPTED,
    check_main,
    create_check_parser,
    create_parser,
    log_summary,
    main,
    run_async,
    run_check,
    validate_args,
)
from zudo.llm.health import ECHO_PROMPT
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


class _ResponseStream:
    """An async context manager yielding one chunk that carries a whole fake response."""

    def __init__(self, response: object):
        self.response = response
        self.done = False

    async def __aenter__(self) -> _ResponseStream:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    def __aiter__(self) -> _ResponseStream:
        return self

    async def __anext__(self) -> SimpleNamespace:
        if self.done:
            raise StopAsyncIteration
        self.done = True
        return SimpleNamespace(
            id="chatcmpl-test",
            created=0,
            model="my-model",
            service_tier=None,
            system_fingerprint=None,
            choices=[
                SimpleNamespace(
                    index=0,
                    delta=SimpleNamespace(
                        role="assistant",
                        content=self.response.choices[0].message.content,
                        refusal=None,
                        tool_calls=None,
                    ),
                    finish_reason="stop",
                )
            ],
            usage=self.response.usage,
        )


class _CheckClient:
    """Stands in for the AsyncOpenAI client the API check builds: an async context manager with one fixed answer."""

    def __init__(self, outcome: object) -> None:
        self.outcome = outcome
        self.closed = False
        self.request: dict | None = None  # the keyword arguments of the last chat-completions request
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **request: object) -> object:
        self.request = request
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return _ResponseStream(self.outcome)

    async def __aenter__(self) -> _CheckClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        self.closed = True


def _reply(content: str, usage: object | None = None) -> SimpleNamespace:
    """One fake chat-completion response."""
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))], usage=usage)


def _patch_check(monkeypatch: pytest.MonkeyPatch, outcome: object) -> tuple[_CheckClient, list[dict]]:
    """Point the API check at a fake client answering with ``outcome``; the environment names a fixed endpoint.

    Returns the client and the keyword options every ``create_client`` call received.
    """
    client = _CheckClient(outcome)
    options: list[dict] = []

    def factory(config: object, **kwargs: object) -> _CheckClient:
        options.append(kwargs)
        return client

    monkeypatch.setattr("zudo.cli.create_client", factory)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("OPENAI_MODEL", "my-model")
    return client, options


def test_check_parser_defaults() -> None:
    args = create_check_parser().parse_args([])
    assert args.timeout == 60 and args.verbose is False and args.prompt is None


@pytest.mark.parametrize("flag", ["-p", "--prompt"])
def test_check_parser_accepts_a_custom_prompt(flag: str) -> None:
    assert create_check_parser().parse_args([flag, " Which model are you? "]).prompt == " Which model are you? "


@pytest.mark.parametrize("value", ["", "   "])
def test_check_rejects_an_empty_prompt(value: str) -> None:
    with pytest.raises(SystemExit) as excinfo:
        create_check_parser().parse_args(["-p", value])
    assert excinfo.value.code == 2


@pytest.mark.parametrize("value", ["0", "-5", "soon"])
def test_check_rejects_a_timeout_that_is_not_positive(value: str) -> None:
    with pytest.raises(SystemExit) as excinfo:
        create_check_parser().parse_args(["--timeout", value])
    assert excinfo.value.code == 2


def test_run_check_reports_the_reply_and_passes(monkeypatch: pytest.MonkeyPatch, logs: list[str], usage_block) -> None:
    client, options = _patch_check(monkeypatch, _reply("OK", usage_block(8, 1, cached=3)))
    args = create_check_parser().parse_args(["--timeout", "5"])

    assert asyncio.run(run_check(args)) == 0

    assert options == [{"timeout": 5.0, "max_retries": 0}]
    assert client.request == {
        "model": "my-model",
        "messages": [{"role": "user", "content": ECHO_PROMPT}],
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    assert client.closed
    text = "\n".join(logs)
    assert "INFO Checking model my-model at https://example.invalid/v1" in text
    assert "INFO Reply (" in text and "'OK'" in text
    assert "INFO Tokens: prompt=8, completion=1, total=9, cached=3" in text
    assert "INFO API check passed" in text


def test_run_check_sends_a_custom_prompt_and_shows_the_whole_reply(
    monkeypatch: pytest.MonkeyPatch, logs: list[str]
) -> None:
    reply = "Sure thing! " + "x" * 300
    client, _ = _patch_check(monkeypatch, _reply(reply))

    assert asyncio.run(run_check(create_check_parser().parse_args(["-p", "Which model are you?"]))) == 0

    assert client.request == {
        "model": "my-model",
        "messages": [{"role": "user", "content": "Which model are you?"}],
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    assert client.closed
    text = "\n".join(logs)
    assert "INFO Reply (" in text and repr(reply) in text  # the 200-character cutoff is for the default prompt
    assert "does not contain" not in text  # a custom prompt does not ask for the echo word
    assert "INFO API check passed" in text


def test_run_check_cuts_off_a_long_reply_and_tolerates_a_missing_usage_block(
    monkeypatch: pytest.MonkeyPatch, logs: list[str]
) -> None:
    _patch_check(monkeypatch, _reply("x" * 250))

    assert asyncio.run(run_check(create_check_parser().parse_args([]))) == 0

    text = "\n".join(logs)
    assert "'" + "x" * 200 + "...'" in text and "x" * 201 not in text
    assert "WARNING The response carried no token usage" in text
    assert "Tokens:" not in text


def test_run_check_passes_with_a_warning_when_the_reply_lacks_the_echo_word(
    monkeypatch: pytest.MonkeyPatch, logs: list[str]
) -> None:
    _patch_check(monkeypatch, _reply("Sure thing!"))

    assert asyncio.run(run_check(create_check_parser().parse_args([]))) == 0

    text = "\n".join(logs)
    assert "WARNING The reply does not contain 'OK'" in text
    assert "INFO API check passed" in text


def test_run_check_fails_with_the_cause_and_a_hint(monkeypatch: pytest.MonkeyPatch, logs: list[str]) -> None:
    request = httpx2.Request("POST", "https://example.invalid/v1/chat/completions")
    error = AuthenticationError(
        "Error code: 401 - invalid api key", response=httpx2.Response(401, request=request), body=None
    )
    client, _ = _patch_check(monkeypatch, error)

    assert asyncio.run(run_check(create_check_parser().parse_args([]))) == 1

    assert client.closed
    text = "\n".join(logs)
    assert "ERROR API check failed: AuthenticationError: Error code: 401 - invalid api key — OPENAI_API_KEY" in text
    assert "API check passed" not in text


def test_run_check_fails_without_an_api_key(monkeypatch: pytest.MonkeyPatch, logs: list[str]) -> None:
    _patch_check(monkeypatch, _reply("OK"))
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setattr("zudo.cli.create_client", lambda *_, **__: pytest.fail("no client must be built"))

    assert asyncio.run(run_check(create_check_parser().parse_args([]))) == 1

    assert "ERROR API check failed: OPENAI_API_KEY is not set" in "\n".join(logs)


def test_run_async_ends_an_interrupted_run_cleanly(logs: list[str]) -> None:
    """Ctrl+C while the run waits: asyncio.run() cancels the task, whose cleanup still runs, and the outcome is
    one warning line and EXIT_INTERRUPTED instead of the chained CancelledError traceback."""
    cleaned_up = False

    async def interrupted() -> int:
        nonlocal cleaned_up
        handler = signal.getsignal(signal.SIGINT)
        assert "Runner._on_sigint" in repr(handler), "asyncio.run() must have installed its Ctrl+C handler"
        # Deliver Ctrl+C through that handler while the request is pending, as the console does.
        asyncio.get_running_loop().call_later(0.1, handler, signal.SIGINT, None)
        try:
            await asyncio.sleep(30)
        finally:
            cleaned_up = True
        return 0

    assert run_async(interrupted(), "API check") == EXIT_INTERRUPTED

    assert cleaned_up
    assert "WARNING API check interrupted (Ctrl+C)" in "\n".join(logs)


def test_run_async_returns_the_exit_code_of_the_run() -> None:
    async def finished() -> int:
        return 7

    assert run_async(finished(), "API check") == 7


def test_run_async_does_not_hide_other_errors() -> None:
    async def broken() -> int:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        run_async(broken(), "API check")


@pytest.mark.parametrize(
    "entry, argv",
    [(main, ["zudo", "-d", "out", "-s", str(AUDIT_ONLY_PHASE)]), (check_main, ["check"])],
)
def test_entry_points_exit_with_the_interrupted_code(
    monkeypatch: pytest.MonkeyPatch, entry: Callable[[], None], argv: list[str]
) -> None:
    """Both commands end a Ctrl+C with EXIT_INTERRUPTED; the logger is left alone so the other tests keep theirs."""

    def interrupted_run(coro: Coroutine[Any, Any, int]) -> int:
        coro.close()  # never awaited, like the run asyncio.run() cancelled
        raise KeyboardInterrupt

    monkeypatch.setattr(asyncio, "run", interrupted_run)
    monkeypatch.setattr("sys.argv", argv)
    monkeypatch.setattr("zudo.cli.configure_logger", lambda verbose: None)

    with pytest.raises(SystemExit) as excinfo:
        entry()

    assert excinfo.value.code == EXIT_INTERRUPTED
