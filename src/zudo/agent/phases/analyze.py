"""Phase 2: deterministic sudoers analysis — parse with pysudoers, verify referenced scripts.

No OpenAI agent is involved. Every sudoers file downloaded in phase 1 is parsed
with pysudoers; the commands referenced by its rules are inspected and those
given as absolute paths (custom sudo scripts, typically ``*.sh``) are verified
on the remote host with the read_file_metadata tool. Only scripts confirmed to
exist are passed on to phase 3, which downloads them.
"""

from __future__ import annotations

import asyncio
import shlex
from pathlib import Path
from typing import Any

from loguru import logger
from pysudoers import Sudoers

from ..reporting import load_phase_result, phase_json_path, render_analyze
from .base import Phase, PipelineContext
from .download import batch_download


def _command_script_paths(
    parsed: Sudoers, command: str, scripts: dict[str, None], dir_specs: dict[str, None]
) -> None:
    """Collect the absolute-path command(s) behind one rule command string.

    The first whitespace-separated token is the command (any remainder is
    fixed arguments); Cmnd_Alias references are expanded through
    ``resolve_command`` so alias members are inspected as well. Absolute
    paths are kept as scripts; a path ending in "/" is a sudoers directory
    specification (run anything inside it) and is recorded separately since
    there is no single file to verify or download.
    """
    text = command.strip()
    if not text:
        return
    token = text.split()[0]
    for member in parsed.resolve_command(token):
        member_text = member.strip()
        if not member_text:
            continue
        first = member_text.split()[0]
        if not first.startswith("/"):
            continue
        if first.endswith("/"):
            dir_specs.setdefault(first, None)
        else:
            scripts.setdefault(first, None)


def parse_sudoers_file(local_path: Path) -> tuple[list[dict[str, Any]], set[str], set[str]]:
    """Parse one downloaded sudoers file with pysudoers.

    Returns (rule entries, referenced script paths, directory specifications).
    A rule entry is ``{"rule": reconstructed rule text, "paths": [scripts]}``.
    Raises when pysudoers cannot parse the file (non-ascii content, bad syntax).
    """
    parsed = Sudoers(local_path)
    entries: list[dict[str, Any]] = []
    scripts: dict[str, None] = {}
    dir_specs: dict[str, None] = {}
    for rule in parsed.rules:
        if not rule:  # pysudoers appends {} for include lines it ignores
            continue
        commands = rule.get("commands", [])
        users = ",".join(rule.get("users", []))
        hosts = ",".join(rule.get("hosts", []))
        cmd_parts: list[str] = []
        rule_scripts: dict[str, None] = {}
        for cmd in commands:
            command = str(cmd.get("command", "")).strip()
            runas = ",".join(cmd.get("run_as", []))
            cmd_parts.append(f"({runas}) {command}" if runas else command)
            _command_script_paths(parsed, command, rule_scripts, dir_specs)
        entries.append(
            {
                "rule": f"{users} {hosts} = " + " , ".join(cmd_parts),
                "paths": list(rule_scripts),
            }
        )
        scripts.update(rule_scripts)
    return entries, set(scripts), set(dir_specs)


def _is_directory_metadata(info: str) -> bool:
    """Tell from a read_file_metadata report whether the path is a directory."""
    for line in info.splitlines():
        if line.startswith("Type:"):
            return line[len("Type:"):].strip() == "directory"
    return False


def _mode_from_metadata(info: str) -> str:
    """Extract the mode string (e.g. ``-rwxr-xr-x``) from a read_file_metadata report."""
    for line in info.splitlines():
        if line.startswith("Mode:"):
            return line[len("Mode:"):].strip()
    return ""


async def _resolve_symlink(ctx: PipelineContext, path: str, info: str) -> str:
    """Return the actual path when ``path`` is a symbolic link on the remote host.

    A link is detected from the metadata mode string (``l`` prefix) or, as a
    fallback when stat already followed the link, with a remote ``[ -L ]``
    probe. It is then resolved with ``readlink -f``; when resolution fails the
    original path is kept.
    """
    quoted = shlex.quote(path)
    mode = _mode_from_metadata(info)
    try:
        if mode.startswith("l"):
            real = (await ctx.tools.exec_command(f"readlink -f {quoted} || true", as_root=True)).strip()
        else:
            real = (
                await ctx.tools.exec_command(f"[ -L {quoted} ] && readlink -f {quoted} || true", as_root=True)
            ).strip()
    except Exception as exc:  # noqa: BLE001 - probing must not kill the phase
        logger.error(f"[AGENT] symlink resolution failed for {path}: {exc}")
        return path
    return real or path


async def collect_script_metadata(
    ctx: PipelineContext, paths: set[str]
) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Verify script paths via the read_file_metadata tool and gather their metadata.

    A path is kept when read_file_metadata reports it as an existing regular
    file; directories (reported by the tool since it also probes them) are
    dropped with an explicit reason instead of flowing into the download
    phase. When a script is a symbolic link, it is replaced by the actual path
    it points to (resolved via ``readlink -f``) and the metadata of that actual
    path is collected instead. Returns the kept paths as a mapping of path ->
    metadata text, a mapping of dropped path -> human-readable reason (resolved
    symlinks are recorded there with the path they were replaced by), and a
    mapping of original path -> actual path for every resolved symbolic link.
    """
    if not paths:
        return {}, {}

    async def one(path: str) -> tuple[str, str, str | None]:
        """Probe one path; the second element is the key to store metadata under
        (the actual path for a symlink), the third is that actual path when the
        original path was a symlink, else None. Directories are reported as
        dropped via the metadata text so phase 3 never sees them."""
        async with ctx.agent_semaphore:
            try:
                info = await ctx.tools.read_file_metadata(path)
            except Exception as exc:  # noqa: BLE001 - a single failed probe must not kill the phase
                logger.error(f"[AGENT] read_file_metadata failed for {path}: {exc}")
                return path, "", None
            if "File:" not in info:
                return path, "", None
            if _is_directory_metadata(info):
                return path, "is a directory on the remote host — no single script file to verify or download", None
            real_path = await _resolve_symlink(ctx, path, info)
            if real_path == path:
                return path, info, None
            try:
                real_info = await ctx.tools.read_file_metadata(real_path)
            except Exception as exc:  # noqa: BLE001 - a single failed probe must not kill the phase
                logger.error(f"[AGENT] read_file_metadata failed for {real_path}: {exc}")
                return path, "", None
            if "File:" not in real_info:
                return path, "", None
            if _is_directory_metadata(real_info):
                return path, "is a symbolic link to a directory — no single script file to verify or download", None
            return path, real_info, real_path

    results = await asyncio.gather(*(one(path) for path in sorted(paths)))

    metadata: dict[str, str] = {}
    dropped: dict[str, str] = {}
    resolved: dict[str, str] = {}
    for path, output, real in results:
        if output == "" or output.startswith("is a"):
            dropped[path] = (
                output
                if output
                else "does not exist on remote host (read_file_metadata returned nothing)"
            )
        elif real is None:
            metadata[path] = output
        else:
            metadata[real] = output
            dropped[path] = f"symbolic link — replaced by actual path {real}"
            resolved[path] = real
            logger.info(f"[AGENT] {path} is a symbolic link, using actual path {real}")
    for path, reason in dropped.items():
        logger.warning(f"{path} ({reason})")
    return metadata, dropped, resolved


def build_script_rules(
    per_file: dict[str, list[dict[str, Any]]],
    resolved: dict[str, str] | None = None,
) -> dict[str, list[str]]:
    """Map each referenced script path -> the sudoers rules that mention it.

    ``resolved`` maps symlink paths to their actual paths, so rules about a
    link are also visible under the actual path that later phases download.
    """
    rules: dict[str, list[str]] = {}
    for entries in per_file.values():
        for entry in entries:
            for script in entry.get("paths", []):
                key = (resolved or {}).get(script, script)
                rules.setdefault(key, []).append(entry["rule"])
    return rules


class AnalyzePhase(Phase):
    phase_id = 2
    title = "Analyze"

    async def execute(self) -> tuple[dict[str, Any], str]:
        ctx = self.ctx
        sudoers_files = ctx.sudoers_files

        # Sudoers files are usually downloaded during phase 1; only the ones
        # still missing are fetched now, so the analysis works on local copies.
        missing = [path for path in sudoers_files if path not in ctx.downloaded]
        if missing:
            logger.info(
                f"[AGENT] [{self.title}] phase 2/4: downloading {len(missing)} missing sudoers file(s) before analysis"
            )
            try:
                ctx.downloaded.update(await batch_download(ctx.ssh, missing, ctx.state))
            except Exception as exc:  # noqa: BLE001 - record and continue with empty analysis
                ctx.state.add_error(f"sudoers download failed: {exc}")
        to_analyze = {path: ctx.downloaded[path] for path in sudoers_files if path in ctx.downloaded}
        for path in sudoers_files:
            if path not in ctx.downloaded:
                ctx.state.add_error(f"analyze skipped for {path}: no downloaded local copy")

        logger.info(
            f"[AGENT] [{self.title}] phase 2/4: analyzing {len(to_analyze)} downloaded sudoers file(s) "
            "locally with pysudoers (no LLM)"
        )

        # Parse each downloaded sudoers copy deterministically.
        per_file: dict[str, list[dict[str, Any]]] = {path: [] for path in sudoers_files}
        script_paths: set[str] = set()
        dropped: dict[str, str] = {}
        for path, local_path in sorted(to_analyze.items()):
            try:
                entries, found_scripts, dir_specs = parse_sudoers_file(local_path)
            except Exception as exc:  # noqa: BLE001 - one unparsable file must not kill the phase
                ctx.state.add_error(f"pysudoers failed to parse {path}: {exc}")
                continue
            per_file[path] = entries
            script_paths.update(found_scripts)
            for spec in dir_specs:
                dropped[spec] = "sudoers directory specification — no single file to verify or download"
        script_paths.difference_update(sudoers_files)

        # No download here: only probe referenced scripts via read_file_metadata;
        # the ones confirmed to exist on the remote host go to phase 3.
        metadata, missing_on_remote, resolved = await collect_script_metadata(ctx, script_paths)
        dropped.update(missing_on_remote)
        ctx.script_paths = set(metadata)
        ctx.script_rules = build_script_rules(per_file, resolved)
        ctx.script_metadata = dict(metadata)
        logger.info(
            f"[AGENT] [{self.title}] phase 2/4: found {len(script_paths)} referenced script path(s), "
            f"{len(ctx.script_paths)} confirmed present via read_file_metadata and passed to phase 3"
        )
        return (
            {
                "per_file": per_file,
                "script_paths": sorted(ctx.script_paths),
                "script_rules": ctx.script_rules,
                "metadata": metadata,
                "dropped": dropped,
            },
            render_analyze(per_file, sorted(ctx.script_paths), metadata, dropped),
        )

    def load_saved(self, tolerant: bool = False) -> None:
        """Restore the phase-2 result from agent2.json (used when resuming at phase 3+).

        With ``tolerant`` (audit-only resume at phase 4) a missing or empty
        result only logs a warning and leaves the script rules/metadata empty
        instead of raising.
        """
        ctx = self.ctx
        result = load_phase_result(ctx.state.output_dir, 2)
        if not result or not result.get("script_paths"):
            if tolerant:
                logger.warning(
                    f"[AGENT] [{self.title}] no agent2.json (or empty) in {ctx.state.output_dir}; "
                    "audit will run without sudoers rules / file metadata"
                )
                return
            raise RuntimeError(
                f"{phase_json_path(ctx.state.output_dir, 2).name} not found (or empty) in {ctx.state.output_dir}; "
                "run the pipeline with -s 2 first"
            )
        ctx.script_paths = set(result["script_paths"])
        script_rules = result.get("script_rules")
        ctx.script_rules = script_rules if script_rules else build_script_rules(result.get("per_file", {}))
        ctx.script_metadata = dict(result.get("metadata", {}))
        logger.info(
            f"[AGENT] [{self.title}] skipping phase 2/4: loaded {len(ctx.script_paths)} script path(s), "
            f"{len(ctx.script_rules)} rule mapping(s), {len(ctx.script_metadata)} metadata entrie(s) from agent2.json"
        )
