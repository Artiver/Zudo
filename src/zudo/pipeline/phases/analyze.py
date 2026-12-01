"""Phase 2: deterministic sudoers analysis — parse with pysudoers, verify referenced scripts.

No LLM agent is involved. Every sudoers file downloaded in phase 1 is parsed
with pysudoers; the commands referenced by its rules are inspected and those
given as absolute paths (custom sudo scripts, typically ``*.sh``) are verified
on the remote host with the read_file_metadata tool. Only scripts confirmed to
exist are passed on to phase 3, which downloads them.
"""

from __future__ import annotations

import asyncio
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loguru import logger
from pysudoers import Sudoers

from ...reporting import load_phase_result, phase_json_path, render_analyze
from ..context import PipelineContext
from ..phase import Phase
from .download import batch_download

MISSING_ON_REMOTE = "does not exist on remote host (read_file_metadata returned nothing)"


def _command_script_paths(parsed: Sudoers, command: str, scripts: dict[str, None], dir_specs: dict[str, None]) -> None:
    """Collect the absolute-path command(s) behind one rule command string.

    The first whitespace-separated token is the command (any remainder is fixed
    arguments); Cmnd_Alias references are expanded through ``resolve_command``
    so alias members are inspected as well. Absolute paths are kept as scripts;
    a path ending in ``/`` is a sudoers directory specification (run anything
    inside it) and is recorded separately since there is no single file to
    verify or download.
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

    Returns ``(rule entries, referenced script paths, directory specifications)``.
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
        users = ",".join(rule.get("users", []))
        hosts = ",".join(rule.get("hosts", []))
        cmd_parts: list[str] = []
        rule_scripts: dict[str, None] = {}
        for cmd in rule.get("commands", []):
            command = str(cmd.get("command", "")).strip()
            runas = ",".join(cmd.get("run_as", []))
            cmd_parts.append(f"({runas}) {command}" if runas else command)
            _command_script_paths(parsed, command, rule_scripts, dir_specs)
        entries.append({"rule": f"{users} {hosts} = " + " , ".join(cmd_parts), "paths": list(rule_scripts)})
        scripts.update(rule_scripts)
    return entries, set(scripts), set(dir_specs)


def build_script_rules(
    per_file: dict[str, list[dict[str, Any]]], resolved: dict[str, str] | None = None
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


# --- remote script verification --------------------------------------------------------------


def _metadata_field(info: str, name: str) -> str:
    """The value of ``name:`` in a read_file_metadata report, or ``""`` when absent."""
    for line in info.splitlines():
        if line.startswith(f"{name}:"):
            return line[len(name) + 1 :].strip()
    return ""


async def _read_metadata(ctx: PipelineContext, path: str) -> str:
    """``read_file_metadata`` output for ``path``; ``""`` when the probe fails or the path is missing."""
    try:
        info = await ctx.tools.read_file_metadata(path)
    except Exception as exc:  # noqa: BLE001 - a single failed probe must not kill the phase
        logger.error(f"[AGENT] read_file_metadata failed for {path}: {exc}")
        return ""
    return info if "File:" in info else ""


async def _resolve_symlink(ctx: PipelineContext, path: str, info: str) -> str:
    """The actual path when ``path`` is a symbolic link on the remote host, else ``path``.

    A link is detected from the metadata mode string (``l`` prefix) or, as a
    fallback when stat already followed the link, with a remote ``[ -L ]``
    probe; it is then resolved with ``readlink -f``.
    """
    quoted = shlex.quote(path)
    if _metadata_field(info, "Mode").startswith("l"):
        command = f"readlink -f {quoted} || true"
    else:
        command = f"[ -L {quoted} ] && readlink -f {quoted} || true"
    try:
        real = (await ctx.tools.exec_command(command, as_root=True)).strip()
    except Exception as exc:  # noqa: BLE001 - probing must not kill the phase
        logger.error(f"[AGENT] symlink resolution failed for {path}: {exc}")
        return path
    return real or path


@dataclass(frozen=True)
class ScriptProbe:
    path: str  # the path as referenced by sudoers
    metadata: str = ""  # read_file_metadata output of the kept path; empty when dropped
    reason: str = ""  # why the path was dropped (empty when kept)
    real_path: str | None = None  # the actual path, when ``path`` is a resolved symlink


async def collect_script_metadata(
    ctx: PipelineContext, paths: set[str]
) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Verify referenced script paths on the remote host and gather their metadata.

    A path is kept when the remote ``read_file_metadata`` reports an existing
    regular file; directories are dropped with an explicit reason instead of
    flowing into the download phase. When a script is a symbolic link, the
    metadata of the actual path it points to is collected instead.

    Returns ``(metadata, dropped, resolved)``: kept path -> metadata text,
    dropped path -> reason, and original -> actual path for every resolved link.
    """

    async def probe(path: str) -> ScriptProbe:
        async with ctx.agent_semaphore:
            info = await _read_metadata(ctx, path)
            if not info:
                return ScriptProbe(path, reason=MISSING_ON_REMOTE)
            if _metadata_field(info, "Type") == "directory":
                return ScriptProbe(
                    path, reason="is a directory on the remote host — no single script file to verify or download"
                )
            real_path = await _resolve_symlink(ctx, path, info)
            if real_path == path:
                return ScriptProbe(path, metadata=info)
            real_info = await _read_metadata(ctx, real_path)
            if not real_info:
                return ScriptProbe(path, reason=MISSING_ON_REMOTE)
            if _metadata_field(real_info, "Type") == "directory":
                return ScriptProbe(
                    path, reason="is a symbolic link to a directory — no single script file to verify or download"
                )
            return ScriptProbe(path, metadata=real_info, real_path=real_path)

    # Probing the host is bounded by the same fan-out limit as the agents.
    probes = await asyncio.gather(*(probe(path) for path in sorted(paths)))

    metadata: dict[str, str] = {}
    dropped: dict[str, str] = {}
    resolved: dict[str, str] = {}
    for result in probes:
        if not result.metadata:
            dropped[result.path] = result.reason
            continue
        metadata[result.real_path or result.path] = result.metadata
        if result.real_path is not None:
            resolved[result.path] = result.real_path
            dropped[result.path] = f"symbolic link — replaced by actual path {result.real_path}"
            logger.info(f"[AGENT] {result.path} is a symbolic link, using actual path {result.real_path}")
    for path, reason in dropped.items():
        logger.warning(f"{path} ({reason})")
    return metadata, dropped, resolved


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
            logger.info(f"{self.tag} downloading {len(missing)} missing sudoers file(s) before analysis")
            try:
                ctx.downloaded.update(await batch_download(ctx.require_ssh(), missing, ctx.state))
            except Exception as exc:  # noqa: BLE001 - record and continue with what is there
                ctx.state.add_error(f"sudoers download failed: {exc}")
        to_analyze = {path: ctx.downloaded[path] for path in sudoers_files if path in ctx.downloaded}
        for path in sudoers_files:
            if path not in ctx.downloaded:
                ctx.state.add_error(f"analyze skipped for {path}: no downloaded local copy")

        logger.info(f"{self.tag} analyzing {len(to_analyze)} sudoers file(s) locally with pysudoers (no LLM)")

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

        # Only probe referenced scripts here; the ones confirmed to exist on the remote host go to phase 3.
        metadata, missing_on_remote, resolved = await collect_script_metadata(ctx, script_paths)
        dropped.update(missing_on_remote)
        ctx.script_paths = set(metadata)
        ctx.script_rules = build_script_rules(per_file, resolved)
        ctx.script_metadata = dict(metadata)
        logger.info(
            f"{self.tag} found {len(script_paths)} referenced script path(s), "
            f"{len(ctx.script_paths)} confirmed present and passed to phase 3"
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

        With ``tolerant`` (audit/judge resume) a missing or empty result only
        logs a warning and leaves the script rules/metadata empty.
        """
        ctx = self.ctx
        result = load_phase_result(self.output_dir, 2)
        if not result or not result.get("script_paths"):
            if tolerant:
                logger.warning(
                    f"{self.tag} no agent2.json (or empty) in {self.output_dir}; "
                    "running without sudoers rules / file metadata"
                )
                return
            raise RuntimeError(
                f"{phase_json_path(self.output_dir, 2).name} not found (or empty) in {self.output_dir}; "
                "run the pipeline with -s 2 first"
            )
        ctx.script_paths = set(result["script_paths"])
        ctx.script_rules = result.get("script_rules") or build_script_rules(result.get("per_file", {}))
        ctx.script_metadata = dict(result.get("metadata", {}))
        logger.info(
            f"{self.tag} skipping phase 2: loaded {len(ctx.script_paths)} script path(s), "
            f"{len(ctx.script_rules)} rule mapping(s), {len(ctx.script_metadata)} metadata entrie(s) from agent2.json"
        )
