"""Command-line interface: argument parsing, the SSH connection, the final console summary and the API check."""

from __future__ import annotations

import argparse
import asyncio
import sys
from typing import TYPE_CHECKING, Any

from loguru import logger

from .config import AgentConfig
from .llm import ECHO_PROMPT, ECHO_WORD, create_client, describe_failure, probe_model
from .llm.usage import TokenUsage
from .pipeline import AUDIT_ONLY_PHASE, LLM_PHASES, PHASE_COUNT, CollectionState, SudoCollectionPipeline
from .reporting.summary import VERDICT_LABELS, ordered_counts, severity_of, verdict_counts
from .ssh import AsyncSSH

if TYPE_CHECKING:
    from collections.abc import Coroutine

    from openai.types.completion_usage import CompletionUsage

# Exit code of a run ended by Ctrl+C: 128 + SIGINT, the Unix convention (an uncaught KeyboardInterrupt makes
# Windows exit with 0xC000013A instead).
EXIT_INTERRUPTED = 130
# Seconds the API check waits for the reply; the SDK default is 600.
CHECK_TIMEOUT = 60.0
# Longest reply the default echo probe logs; the rest of a longer one is cut off. A custom -p prompt shows it all.
MAX_REPLY_CHARS = 200


def create_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the zudo command."""
    parser = argparse.ArgumentParser(
        prog="zudo",
        description="Collect the sudoers configuration over SSH, audit the scripts it references for "
        "privilege-escalation risks with OpenAI agents, and verify the findings on the host",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Reads OPENAI_API_KEY / OPENAI_MODEL / MAX_API_CONCURRENCY / AGENT_CONCURRENCY from .env
  uv run zudo -i 192.168.1.100 -u admin -p password \\
      --root-name root --root-pass root -d ./sudo_backup

  # Via SOCKS5 proxy
  uv run zudo -i 192.168.1.100 -u admin -p password \\
      --proxy-ip 10.1.1.1 --proxy-port 8181 -d ./sudo_backup

  # Resume: audit the already-downloaded scripts only (no SSH needed)
  uv run zudo -d ./sudo_backup -s 4
        """,
    )
    parser.add_argument("-i", "--ip", help="SSH server IP address (required unless -s 4)")
    parser.add_argument("-u", "--username", help="SSH username (required unless -s 4)")
    parser.add_argument("-p", "--password", help="SSH password (required unless -s 4)")
    parser.add_argument("-P", "--port", type=int, default=22, help="SSH port (default: 22)")
    parser.add_argument("--proxy-ip", help="SOCKS5 proxy IP address (optional)")
    parser.add_argument("--proxy-port", type=int, help="SOCKS5 proxy port (optional)")
    parser.add_argument("--proxy-user", help="SOCKS5 proxy username (optional)")
    parser.add_argument("--proxy-pass", help="SOCKS5 proxy password (optional)")
    parser.add_argument("--root-name", help="Root username for sudo commands (optional)")
    parser.add_argument("--root-pass", help="Root password for sudo commands (optional)")
    parser.add_argument("-d", "--dest", required=True, help="Local output directory for collected files")
    parser.add_argument(
        "-s",
        "--start-phase",
        type=int,
        default=1,
        help=f"Phase to start from: 1=discovery, 2=analyze, 3=download, {AUDIT_ONLY_PHASE}=audit only, "
        f"{PHASE_COUNT}=judge only (default: 1). Earlier phase results are loaded from agent{{n}}.json "
        "in the -d directory. Phase 4 runs fully locally without an SSH connection; "
        "phase 5 needs SSH again to verify findings on the live host.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable DEBUG logging")
    return parser


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Exit with a usage error when the argument combination is inconsistent."""
    if not 1 <= args.start_phase <= PHASE_COUNT:
        parser.error(f"--start-phase must be between 1 and {PHASE_COUNT}")
    if bool(args.proxy_ip) != bool(args.proxy_port):
        parser.error("Both --proxy-ip and --proxy-port must be provided together")
    if args.start_phase != AUDIT_ONLY_PHASE and not (args.ip and args.username and args.password):
        parser.error(f"--ip, --username and --password are required unless resuming with -s {AUDIT_ONLY_PHASE}")


def configure_logger(verbose: bool) -> None:
    """Configure loguru output level."""
    logger.remove()
    logger.add(
        sys.stderr,
        level="DEBUG" if verbose else "INFO",
        format="{time:YYYY-MM-DD HH:mm:ss} - {level} - <level>{message}</level>",
    )


def open_ssh(args: argparse.Namespace) -> AsyncSSH:
    """Build the SSH session described by the command line (not connected yet)."""
    ssh = AsyncSSH(
        ip=args.ip,
        port=args.port,
        username=args.username,
        password=args.password,
        root_name=args.root_name or "",
        root_pass=args.root_pass or "",
    )
    if args.proxy_ip:
        ssh.set_proxy(args.proxy_ip, args.proxy_port, args.proxy_user or "", args.proxy_pass or "")
    return ssh


def log_summary(state: CollectionState) -> None:
    """Log the audit outcome: finding counts, judge verdicts, the token usage and the errors hit."""
    logger.info(f"Collected {len(state.files)} file(s) into {state.output_dir}")
    log_token_usage(state.usage.summary())
    findings = state.audit_findings
    if not findings:
        logger.info("Audit: no privilege-escalation findings")
    else:
        high = [finding for finding in findings if severity_of(finding) == "high"]
        verdicts = ordered_counts(verdict_counts(findings), VERDICT_LABELS)
        judged = [item for item in verdicts if item[0] != "unjudged"]
        verdict_summary = ("; judge: " + ", ".join(f"{verdict}={count}" for verdict, count in judged)) if judged else ""
        logger.error(
            f"Audit: {len(findings)} privilege-escalation finding(s), {len(high)} high{verdict_summary} — "
            f"see agent4.md / audit_report.json" + (" and agent5.md / judge_report.json" if judged else "")
        )
        for finding in high:
            logger.error(f"  [high] {finding.get('file')}: {finding.get('title') or finding.get('vulnerability')}")
    if state.errors:
        logger.error(f"Errors ({len(state.errors)}):")
        for error in state.errors:
            logger.error(f"  {error}")


def log_token_usage(usage: dict[str, Any]) -> None:
    """Log the token total of every LLM-driven phase and the run total (nothing when no phase made an API call).

    A phase skipped by ``-s`` shows the numbers of the earlier run that produced its agent{n}.json.
    """
    if not usage["phases"]:
        return
    per_phase = ", ".join(
        f"{LLM_PHASES.get(int(phase), phase).lower()}={entry['total_tokens']}"
        + (" [restored]" if entry["restored"] else "")
        for phase, entry in usage["phases"].items()
    )
    total = usage["total"]
    logger.info(f"Tokens: {per_phase}; total={total['total_tokens']} ({total['api_calls']} API call(s))")


async def run(args: argparse.Namespace) -> int:
    """Run the pipeline against the target host (fully local with -s 4); returns the exit code."""
    ssh: AsyncSSH | None = None
    try:
        if args.start_phase != AUDIT_ONLY_PHASE:
            ssh = open_ssh(args)
            await ssh.login()
        state = await SudoCollectionPipeline(ssh, args.dest, AgentConfig.from_env(), args.start_phase).run()
        log_summary(state)
        return 0
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        logger.error(f"Collect failed: {exc}")
        return 1
    finally:
        if ssh:
            ssh.close()


def run_async(coro: Coroutine[Any, Any, int], interrupted: str) -> int:
    """Run ``coro`` to completion and return its exit code; a run ended by Ctrl+C returns ``EXIT_INTERRUPTED``.

    On Ctrl+C, ``asyncio.run()`` cancels its main task, so every ``finally`` and ``async with`` on the way out
    still runs, and then raises ``KeyboardInterrupt`` with that cancellation chained to it as context. Printed,
    the chain shows dozens of library frames for what is a deliberate abort, so it is replaced by one log line.
    """
    try:
        return asyncio.run(coro)
    except KeyboardInterrupt:
        logger.warning(f"{interrupted} interrupted (Ctrl+C)")
        return EXIT_INTERRUPTED


def main() -> None:
    """Entry point for the zudo command."""
    parser = create_parser()
    args = parser.parse_args()
    validate_args(parser, args)
    configure_logger(args.verbose)
    sys.exit(run_async(run(args), "Collection"))


def _positive_seconds(text: str) -> float:
    value = float(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be greater than 0")
    return value


def _non_empty(text: str) -> str:
    if not text.strip():
        raise argparse.ArgumentTypeError("must not be empty")
    return text


def create_check_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the check command."""
    parser = argparse.ArgumentParser(
        prog="check",
        description="Check that the OpenAI-compatible endpoint and model configured for zudo answer a "
        f"chat-completions request (exit code 0 = OK, 1 = failed, {EXIT_INTERRUPTED} = interrupted with Ctrl+C)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Reads OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL from .env
  uv run check

  # Send a custom prompt instead and show the whole reply
  uv run check -p "Which model are you?"
        """,
    )
    parser.add_argument(
        "--timeout",
        type=_positive_seconds,
        default=CHECK_TIMEOUT,
        help=f"Seconds to wait for the reply (default: {CHECK_TIMEOUT:g})",
    )
    parser.add_argument(
        "-p",
        "--prompt",
        type=_non_empty,
        help=f"Prompt to send instead of the default one, which asks the model to reply with {ECHO_WORD!r}. "
        f"The whole reply is shown and it is not checked for {ECHO_WORD!r}",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable DEBUG logging")
    return parser


def log_probe_usage(usage: CompletionUsage | None) -> None:
    """Log the token usage of the API check's response."""
    if usage is None:
        logger.warning("The response carried no token usage")
        return
    tokens = TokenUsage()
    tokens.add(usage)
    parts = [f"prompt={tokens.prompt_tokens}", f"completion={tokens.completion_tokens}", f"total={tokens.total_tokens}"]
    if tokens.cached_tokens:
        parts.append(f"cached={tokens.cached_tokens}")
    if tokens.reasoning_tokens:
        parts.append(f"reasoning={tokens.reasoning_tokens}")
    logger.info(f"Tokens: {', '.join(parts)}")


async def run_check(args: argparse.Namespace) -> int:
    """Probe the model configured in the environment and log the outcome (no SSH); returns the exit code."""
    config = AgentConfig.from_env()
    if not config.api_key:
        logger.error("API check failed: OPENAI_API_KEY is not set (export it or put it in .env)")
        return 1
    logger.info(f"Checking model {config.model} at {config.base_url or 'the OpenAI default endpoint'}")
    try:
        # No retries, so the first failure is the answer; the client is closed afterwards.
        async with create_client(config, timeout=args.timeout, max_retries=0) as client:
            reply = await probe_model(client, config.model, args.prompt or ECHO_PROMPT)
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        logger.error(f"API check failed: {describe_failure(exc)}")
        return 1
    # The cutoff and the echo-word check belong to the default prompt; a custom prompt gets whatever was asked for.
    custom = args.prompt is not None
    shown = reply.content if custom else reply.content[:MAX_REPLY_CHARS]
    shown += "..." if not custom and len(reply.content) > MAX_REPLY_CHARS else ""
    logger.info(f"Reply ({reply.seconds:.2f} s): {shown!r}")
    log_probe_usage(reply.usage)
    if not custom and ECHO_WORD.lower() not in reply.content.lower():
        logger.warning(
            f"The reply does not contain {ECHO_WORD!r}: the endpoint answers, but the model ignored the instruction"
        )
    logger.info("API check passed")
    return 0


def check_main() -> None:
    """Entry point for the check command."""
    args = create_check_parser().parse_args()
    configure_logger(args.verbose)
    sys.exit(run_async(run_check(args), "API check"))


if __name__ == "__main__":
    main()
