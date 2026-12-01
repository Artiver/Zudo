"""Command-line interface for the sudoers collection agent.

This module reuses ``AsyncSSH`` from ``ssh_tunnel.py`` for the SSH transport
and delegates the collection work to the OpenAI agents in the ``agent`` package.
"""

import argparse
import asyncio
import sys

from loguru import logger

from .agent import AgentConfig, run_sudo_collection
from .ssh_tunnel import AsyncSSH


def create_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the zudo command."""
    parser = argparse.ArgumentParser(
        prog="zudo",
        description="Collect /etc/sudoers.d and referenced files using an OpenAI agent, then audit them",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Reads OPENAI_API_KEY / OPENAI_MODEL / MAX_API_CONCURRENCY / AGENT_CONCURRENCY from .env
  uv run zudo -i 192.168.1.100 -u admin -p password \\
      --root-name root --root-pass root -d ./sudo_backup

  # Via SOCKS5 proxy
  uv run zudo -i 192.168.1.100 -u admin -p password \\
      --proxy-ip 10.1.1.1 --proxy-port 8181 -d ./sudo_backup

  # Resume: audit the already-downloaded sudoers files only (no SSH needed)
  uv run zudo -d ./sudo_backup -s 4
        """,
    )
    parser.add_argument("-i", "--ip", help="SSH server IP address (required unless -s 4)")
    parser.add_argument("-u", "--username", help="SSH username (required unless -s 4)")
    parser.add_argument("-p", "--password", help="SSH password (required unless -s 4)")
    parser.add_argument("-P", "--port", type=int, default=22, help="SSH port (default: 22)")
    parser.add_argument("--proxy-ip", help="SOCKS5 proxy IP address (optional)")
    parser.add_argument("--proxy-port", help="SOCKS5 proxy IP address port (optional)")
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
        help="Phase to start from: 1=discovery, 2=analyze, 3=download, 4=audit only, "
        "5=judge only (default: 1). Earlier phase results are loaded from agent{n}.json "
        "in the -d directory; phase 4 runs fully locally without an SSH connection, "
        "phase 5 needs SSH again to verify findings on the live host.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable DEBUG logging")
    return parser


def configure_logger(verbose: bool) -> None:
    """Configure loguru output level."""
    level = "DEBUG" if verbose else "INFO"
    logger.remove()
    logger.add(sys.stderr, level=level, format="{time:YYYY-MM-DD HH:mm:ss} - {level} - <level>{message}</level>")


async def run(args: argparse.Namespace) -> int:
    """Run the collection pipeline against the target host (fully local with -s 4)."""
    ssh: AsyncSSH | None = None
    if args.start_phase != 4:
        ssh = AsyncSSH(
            ip=args.ip,
            port=args.port,
            username=args.username,
            password=args.password,
            root_name=args.root_name,
            root_pass=args.root_pass,
        )
        if args.proxy_ip and args.proxy_port:
            await ssh.set_proxy_info(args.proxy_ip, args.proxy_port, args.proxy_user, args.proxy_pass)
        await ssh.login_ssh()

    try:
        state = await run_sudo_collection(ssh, args.dest, AgentConfig.from_env(), start_phase=args.start_phase)

        logger.info(f"Collected {len(state.files)} file(s) into {state.output_dir}")
        if state.audit_findings:
            high = [f for f in state.audit_findings if str(f.get("severity", "")).lower() == "high"]
            judged = {}
            for finding in state.audit_findings:
                judge = finding.get("judge")
                if isinstance(judge, dict):
                    verdict = str(judge.get("verdict", "")).lower()
                    judged[verdict] = judged.get(verdict, 0) + 1
            judge_summary = (
                "; judge: " + ", ".join(f"{verdict}={count}" for verdict, count in sorted(judged.items()))
                if judged
                else ""
            )
            logger.error(
                f"Audit: {len(state.audit_findings)} privilege-escalation finding(s), "
                f"{len(high)} high{judge_summary} — see agent4.md / audit_report.json"
                + (f" and agent5.md / judge_report.json" if judged else "")
            )
            for finding in high:
                logger.error(f"  [high] {finding.get('file')}: {finding.get('issue')}")
        else:
            logger.info("Audit: no privilege-escalation findings")
        if state.errors:
            logger.error(f"Errors ({len(state.errors)}):")
            for error in state.errors:
                logger.error(f"  {error}")
        return 0
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        logger.error(f"Collect failed: {exc}")
        return 1
    finally:
        if ssh:
            await ssh.exit()


def main() -> None:
    """Entry point for the zudo command."""
    parser = create_parser()
    args = parser.parse_args()

    if not 1 <= args.start_phase <= 5:
        logger.error("--start-phase must be between 1 and 5")
        sys.exit(1)
    if (args.proxy_ip and not args.proxy_port) or (args.proxy_port and not args.proxy_ip):
        logger.error("Both --proxy-ip and --proxy-port must be provided together")
        sys.exit(1)
    if args.start_phase != 4 and not (args.ip and args.username and args.password):
        logger.error("--ip, --username and --password are required unless resuming with -s 4")
        sys.exit(1)

    configure_logger(args.verbose)
    sys.exit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
