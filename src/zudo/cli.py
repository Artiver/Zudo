"""Command-line interface: argument parsing, the SSH connection and the final console summary."""

from __future__ import annotations

import argparse
import asyncio
import sys
from typing import Any

from loguru import logger

from .config import AgentConfig
from .pipeline import AUDIT_ONLY_PHASE, LLM_PHASES, PHASE_COUNT, CollectionState, run_sudo_collection
from .reporting.summary import VERDICT_LABELS, ordered_counts, severity_of, verdict_counts
from .ssh import AsyncSSH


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
        state = await run_sudo_collection(ssh, args.dest, AgentConfig.from_env(), start_phase=args.start_phase)
        log_summary(state)
        return 0
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        logger.error(f"Collect failed: {exc}")
        return 1
    finally:
        if ssh:
            ssh.close()


def main() -> None:
    """Entry point for the zudo command."""
    parser = create_parser()
    args = parser.parse_args()
    validate_args(parser, args)
    configure_logger(args.verbose)
    sys.exit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
