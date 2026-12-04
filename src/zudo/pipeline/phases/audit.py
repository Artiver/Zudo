"""Phase 4: one audit agent per downloaded script, flagging privilege-escalation risks.

Every downloaded shell/python script (``*.sh`` / ``*.py``) gets its own audit
agent that analyzes it for privilege escalation risks when executed under
sudo, with the sudoers rules referencing it and its file metadata as context.
Files a script sources are fetched on demand with ``download_file`` (mirrored
under ``zudo/<remote path>``, so every agent reads the same local copy) and
registered like the phase-3 downloads. Agents run in batches bounded by
``agent_concurrency``; findings are flushed to agent4.json / agent4.md /
audit_report.json after every batch.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from loguru import logger

from ...reporting import SEVERITY_ORDER, ordered_counts, render_audit, severity_counts
from ..phase import AgentPhase, completion_status, run_batched

MAX_EMBEDDED_CONTENT = 60_000
MAX_SNIPPET_LINES = 10
AUDIT_REPORT = "audit_report.json"
AUDIT_PROMPT = "audit_script"
SCRIPT_SUFFIXES = (".sh", ".py")
# Remote tools are only exposed when a connection is open (``-s 4`` runs locally).
LOCAL_TOOLS = frozenset({"read_local_file"})
REMOTE_TOOLS = frozenset({"read_file", "read_file_metadata", "namei", "download_file"})

Target = tuple[str, Path]  # (remote path, local copy)


def is_script(remote_path: str) -> bool:
    """Whether a downloaded file is a script that gets its own audit agent."""
    return remote_path.endswith(SCRIPT_SUFFIXES)


def clamp_snippet(finding: dict[str, Any]) -> None:
    """Hard-cap the finding's ``code_snippet`` at MAX_SNIPPET_LINES (the prompt asks for <=10 lines)."""
    snippet = finding.get("code_snippet")
    if isinstance(snippet, str) and snippet:
        lines = snippet.splitlines()
        if len(lines) > MAX_SNIPPET_LINES:
            finding["code_snippet"] = "\n".join(lines[:MAX_SNIPPET_LINES]) + "\n...[截断]"


def read_truncated(local_path: Path, limit: int = MAX_EMBEDDED_CONTENT) -> str:
    """The script text to embed in the prompt, truncated to ``limit`` characters."""
    content = local_path.read_text(encoding="utf-8", errors="replace")
    if len(content) > limit:
        content = content[:limit] + f"\n...[truncated {len(content) - limit} chars]"
    return content


class AuditPhase(AgentPhase):
    phase_id = 4
    title = "Audit"

    async def execute(self) -> tuple[dict[str, Any], str]:
        ctx = self.ctx
        targets: list[Target] = [
            (remote, local) for remote, local in sorted(ctx.downloaded.items()) if is_script(remote)
        ]
        files_audited = [remote for remote, _ in targets]
        failed = 0
        if not targets:
            ctx.state.add_error("no downloaded shell/python script available for the audit phase")
        else:
            try:
                failed = await self._run_audit(targets)
            except Exception as exc:  # noqa: BLE001 - the findings collected so far are still worth reporting
                ctx.state.add_error(f"audit phase failed: {exc}")
                failed += 1
        progress = self._progress(files_audited, len(targets), failed, final=True)
        data = {"findings": ctx.state.audit_findings, "files_audited": files_audited}
        return data, render_audit(data["findings"], files_audited, progress)

    def _progress(self, files_audited: Sequence[str], total: int, failed: int, *, final: bool) -> str:
        return f"{len(files_audited)}/{total} 文件已审计{completion_status(final=final, failed=failed)}"

    def _flush(self, files_audited: list[str], total: int, failed: int, *, final: bool) -> None:
        progress = self._progress(files_audited, total, failed, final=final)
        data = {"findings": self.ctx.state.audit_findings, "files_audited": sorted(files_audited)}
        self.flush_progress(
            AUDIT_REPORT, data, render_audit(data["findings"], data["files_audited"], progress), progress
        )

    async def _run_audit(self, targets: list[Target]) -> int:
        """Run one audit agent per target, flushing after every batch; returns the number of failures."""
        ctx = self.ctx
        files_audited: list[str] = []
        allowed_tools = LOCAL_TOOLS | (REMOTE_TOOLS if ctx.ssh else frozenset())
        logger.info(
            f"{self.tag} auditing {len(targets)} script(s) "
            f"with up to {ctx.config.agent_concurrency} concurrent agent(s)"
        )

        async def audit_one(target: Target) -> None:
            remote_path, local_path = target
            rules, metadata = self.script_context(remote_path)
            for finding in await self.ask_agent(
                AUDIT_PROMPT,
                agent_name=f"audit[{remote_path}]",
                allowed_tools=allowed_tools,
                path=remote_path,
                local_path=str(local_path),
                content=read_truncated(local_path),
                rules=rules,
                metadata=metadata,
            ):
                finding.setdefault("file", remote_path)
                clamp_snippet(finding)
                ctx.state.audit_findings.append(finding)

        def after_batch(batch: Sequence[Target], is_final: bool, failed: int) -> None:
            files_audited.extend(remote for remote, _ in batch)
            self.collect_downloads()
            self._flush(files_audited, len(targets), failed, final=is_final)

        failed = await run_batched(
            targets,
            audit_one,
            batch_size=ctx.config.agent_concurrency,
            on_failure=lambda target, exc: ctx.state.add_error(f"audit agent failed for {target[0]}: {exc}"),
            after_batch=after_batch,
        )
        findings = ctx.state.audit_findings
        summary = (
            ", ".join(
                f"{severity}={count}" for severity, count in ordered_counts(severity_counts(findings), SEVERITY_ORDER)
            )
            or "none"
        )
        logger.info(
            f"{self.tag} audit finished with {len(findings)} finding(s) ({summary}); "
            f"report written to {self.output_dir / AUDIT_REPORT}"
        )
        return failed
