"""Phase 2: LLM sudoers analysis — one agent per sudoers file extracts every escalation.

Every sudoers file downloaded in phase 1 gets its own agent (no tools) that
reads the file and extracts, for each command a rule grants, the escalation
path (``user -> root``), the script the command ultimately runs and the sudo
command that runs it. The extraction is then verified deterministically: the
referenced scripts are probed on the remote host with the read_file_metadata
tool and only those confirmed to exist are passed on to phase 3, which
downloads them.
"""

from __future__ import annotations

import asyncio
import shlex
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loguru import logger

from ...reporting import load_phase_result, phase_json_path, render_analyze, save_phase_result
from ..context import PipelineContext
from ..phase import AgentPhase, completion_status, run_batched
from .audit import read_truncated
from .download import batch_download

ANALYZE_PROMPT = "analyze_sudoers"
# Pure text extraction: the agent gets no tools at all.
ANALYZE_TOOLS: frozenset[str] = frozenset()
# The fields the agent extracts, and the full contract every item is reduced to
# (plus ``config``, attached by the phase).
EXTRACTED_FIELDS = ("escalation_path", "script_path", "command")
ESCALATION_FIELDS = ("rule", *EXTRACTED_FIELDS)
MISSING_ON_REMOTE = "does not exist on remote host (read_file_metadata returned nothing)"
NON_ABSOLUTE_SCRIPT = "is not an absolute path — cannot be verified or downloaded"
SUDOERS_ITSELF = "sudoers configuration file itself — already downloaded in phase 1"

Target = tuple[str, Path]  # (remote sudoers path, local copy)


def normalize_escalations(items: Sequence[Any], config: str) -> list[dict[str, str]]:
    """Keep the contract fields of the LLM-extracted escalation items of one sudoers file.

    Non-objects, items whose extracted fields are all empty and exact
    duplicates are dropped; ``config`` (the sudoers file the items come from)
    is attached to every item kept.
    """
    result: list[dict[str, str]] = []
    seen: set[tuple[str, ...]] = set()
    for item in items:
        source = item if isinstance(item, dict) else {}
        entry = {field: str(source.get(field) or "").strip() for field in ESCALATION_FIELDS}
        key = tuple(entry.values())
        if not any(entry[field] for field in EXTRACTED_FIELDS) or key in seen:
            continue
        seen.add(key)
        result.append({"config": config, **entry})
    return result


def index_escalations(
    escalations: Sequence[dict[str, Any]], resolved: dict[str, str] | None = None
) -> dict[str, list[dict[str, Any]]]:
    """Group escalation items by the script they run: download path -> items.

    ``resolved`` maps symlink paths to their actual paths, so items about a
    link are also visible under the actual path that later phases download.
    Items without a script path are not indexed.
    """
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in escalations:
        script = str(item.get("script_path") or "")
        if script:
            grouped.setdefault((resolved or {}).get(script, script), []).append(item)
    return grouped


# --- remote script verification ----------------------------------------------------------------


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


# --- the phase ----------------------------------------------------------------------------------


class AnalyzePhase(AgentPhase):
    phase_id = 2
    title = "Analyze"

    async def execute(self) -> tuple[dict[str, Any], str]:
        ctx = self.ctx
        sudoers_files = ctx.sudoers_files
        ctx.state.escalations = []

        # Sudoers files are usually downloaded during phase 1; only the ones
        # still missing are fetched now, so the agents work on local copies.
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

        targets = sorted(to_analyze.items())
        failed = 0
        if targets:
            try:
                failed = await self._run_analysis(targets)
            except Exception as exc:  # noqa: BLE001 - the items extracted so far are still worth reporting
                ctx.state.add_error(f"analyze phase failed: {exc}")
                failed += 1

        # Verify every referenced script on the remote host; only the ones confirmed to exist go to phase 3.
        escalations = ctx.state.escalations
        script_paths = {item["script_path"] for item in escalations if item["script_path"].startswith("/")}
        script_paths.difference_update(sudoers_files)
        metadata, missing_on_remote, resolved = await collect_script_metadata(ctx, script_paths)
        dropped = dict(missing_on_remote)
        for item in escalations:
            script = item["script_path"]
            if script in sudoers_files:
                dropped.setdefault(script, SUDOERS_ITSELF)
            elif script and not script.startswith("/"):
                dropped.setdefault(script, NON_ABSOLUTE_SCRIPT)
        ctx.script_paths = set(metadata)
        ctx.script_escalations = index_escalations(escalations, resolved)
        ctx.script_rules = {path: [item["rule"] for item in items] for path, items in ctx.script_escalations.items()}
        ctx.script_metadata = dict(metadata)
        logger.info(
            f"{self.tag} extracted {len(escalations)} escalation item(s) from {len(targets)} sudoers file(s); "
            f"{len(ctx.script_escalations)} referenced script(s), "
            f"{len(ctx.script_paths)} confirmed present and passed to phase 3"
        )

        files_analyzed = [remote for remote, _ in targets]
        data = self._result(files_analyzed, sorted(ctx.script_paths), metadata, dropped, resolved)
        return data, self._render(data, self._progress(files_analyzed, len(targets), failed, final=True))

    async def _run_analysis(self, targets: list[Target]) -> int:
        """Run one analysis agent per sudoers file, saving after every batch; returns the number of failures."""
        ctx = self.ctx
        files_analyzed: list[str] = []
        logger.info(
            f"{self.tag} analyzing {len(targets)} sudoers file(s) with one agent each "
            f"(up to {ctx.config.agent_concurrency} concurrent)"
        )

        async def analyze_one(target: Target) -> None:
            remote_path, local_path = target
            items = await self.ask_agent(
                ANALYZE_PROMPT,
                agent_name=f"analyze[{remote_path}]",
                allowed_tools=ANALYZE_TOOLS,
                path=remote_path,
                local_path=str(local_path),
                content=read_truncated(local_path),
            )
            if not items:
                logger.warning(f"{self.tag} {remote_path}: no escalation item extracted")
            ctx.state.escalations.extend(normalize_escalations(items, remote_path))

        def after_batch(batch: Sequence[Target], is_final: bool, failed: int) -> None:
            files_analyzed.extend(remote for remote, _ in batch)
            self._persist(self._result(files_analyzed, [], {}, {}, {}), len(targets), failed)

        return await run_batched(
            targets,
            analyze_one,
            batch_size=ctx.config.agent_concurrency,
            on_failure=lambda target, exc: ctx.state.add_error(f"analyze agent failed for {target[0]}: {exc}"),
            after_batch=after_batch,
        )

    def _result(
        self,
        files_analyzed: Sequence[str],
        script_paths: list[str],
        metadata: dict[str, str],
        dropped: dict[str, str],
        resolved: dict[str, str],
    ) -> dict[str, Any]:
        """The agent2.json payload for the escalation items extracted so far."""
        escalations = self.ctx.state.escalations
        grouped = index_escalations(escalations, resolved)
        return {
            "escalations": escalations,
            "files_analyzed": sorted(files_analyzed),
            "script_paths": script_paths,
            "script_rules": {path: [item["rule"] for item in items] for path, items in grouped.items()},
            "metadata": metadata,
            "dropped": dropped,
            "resolved": resolved,
        }

    def _progress(self, files_analyzed: Sequence[str], total: int, failed: int, *, final: bool) -> str:
        return f"{len(files_analyzed)}/{total} 文件已分析{completion_status(final=final, failed=failed)}"

    def _render(self, data: dict[str, Any], progress: str) -> str:
        return render_analyze(
            data["escalations"],
            data["files_analyzed"],
            data["script_paths"],
            data["metadata"],
            data["dropped"],
            data["resolved"],
            progress,
        )

    def _persist(self, data: dict[str, Any], total: int, failed: int) -> None:
        """Write agent2.json / agent2.md for the items extracted so far.

        A partial save never claims completion: the phase is only done once
        every referenced script has been verified, and that final result is
        written by :meth:`Phase.run`.
        """
        progress = self._progress(data["files_analyzed"], total, failed, final=False)
        save_phase_result(
            self.output_dir,
            self.phase_id,
            self.title,
            {**data, **self.extra_fields()},
            self._render(data, progress),
            self.ctx.config.model,
        )
        logger.info(f"{self.tag} progress flushed — {progress}")

    def load_saved(self, tolerant: bool = False) -> None:
        """Restore the phase-2 result from agent2.json (used when resuming at phase 3+).

        With ``tolerant`` (audit/judge resume) a missing or empty result only
        logs a warning and leaves the escalation data empty.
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
        ctx.state.usage.restore(2, result.get("usage"))
        escalations = [item for item in result.get("escalations") or [] if isinstance(item, dict)]
        resolved = {str(link): str(real) for link, real in (result.get("resolved") or {}).items()}
        rules = result.get("script_rules")
        ctx.state.escalations = escalations
        ctx.script_paths = set(result["script_paths"])
        ctx.script_escalations = index_escalations(escalations, resolved)
        # Older agent2.json files carry no escalation items: keep their plain rule list.
        ctx.script_rules = (
            {str(path): [str(rule) for rule in items] for path, items in rules.items()}
            if isinstance(rules, dict)
            else {path: [item.get("rule", "") for item in items] for path, items in ctx.script_escalations.items()}
        )
        ctx.script_metadata = dict(result.get("metadata", {}))
        logger.info(
            f"{self.tag} skipping phase 2: loaded {len(escalations)} escalation item(s), "
            f"{len(ctx.script_paths)} script path(s), {len(ctx.script_rules)} rule mapping(s), "
            f"{len(ctx.script_metadata)} metadata entry(s) from agent2.json"
        )
