"""Phase 4: audit agents over every file downloaded in phase 3.

The full ``downloaded`` mapping produced by the download phase (sudoers
configs plus every referenced script) is classified per file: sudoers files
are audited with the sudoers prompt, and each shell/python script
(``*.sh`` / ``*.py``) gets its own audit agent that analyzes the script for
privilege escalation risks when executed under sudo. One agent runs per
file, bounded by the shared agent semaphore; findings are aggregated into
audit_report.json.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from loguru import logger

from ..core import extract_findings, tools_by_name
from ..reporting import render_audit, save_phase_result
from .base import Phase

MAX_EMBEDDED_CONTENT = 60_000
MAX_SNIPPET_LINES = 10
AUDIT_REPORT_NAME = "audit_report.json"

# kind of file -> prompt name loaded from the prompt YAML
PROMPT_BY_KIND = {"sudoers": "audit", "script": "audit_script"}


def classify_downloaded(remote_path: str) -> str | None:
    """Classify one downloaded file: "script" (``*.sh``), or None to skip."""
    if remote_path.endswith((".sh", ".py")):
        return "script"
    return None


def clamp_snippet(finding: dict[str, Any]) -> None:
    """Hard-cap the finding's ``code_snippet`` at MAX_SNIPPET_LINES (prompt asks
    the model for <=10 lines, this guarantees it even when the model overruns)."""
    snippet = finding.get("code_snippet")
    if isinstance(snippet, str) and snippet:
        lines = snippet.splitlines()
        if len(lines) > MAX_SNIPPET_LINES:
            finding["code_snippet"] = "\n".join(lines[:MAX_SNIPPET_LINES]) + "\n...[截断]"


class AuditPhase(Phase):
    phase_id = 4
    title = "Audit"

    def _select_targets(self) -> list[tuple[str, Path, str]]:
        """Pick the audit targets from the phase-3 ``downloaded`` mapping.

        Returns (remote_path, local_path, prompt name) triples for every
        downloaded sudoers file and shell script.
        """
        ctx = self.ctx
        targets: list[tuple[str, Path, str]] = []
        for remote_path, local_path in sorted(ctx.downloaded.items()):
            kind = classify_downloaded(remote_path)
            if kind is not None:
                targets.append((remote_path, local_path, PROMPT_BY_KIND[kind]))
        return targets

    async def execute(self) -> tuple[dict[str, Any], str]:
        ctx = self.ctx
        targets = self._select_targets()
        files_audited = [remote_path for remote_path, _, _ in targets]
        if not targets:
            ctx.state.add_error("no downloaded sudoers or shell script files available for the audit phase")
        else:
            try:
                await self._run_audit(targets)
            except Exception as exc:  # noqa: BLE001 - collection result is still valid without the audit
                ctx.state.add_error(f"audit phase failed: {exc}")
        audit_failed = any(
            "audit agent failed" in error or "audit phase failed" in error for error in ctx.state.errors
        )
        final_progress = (
            f"{len(files_audited)}/{len(files_audited)} 文件已审计（全部完成）"
            if files_audited and not audit_failed
            else "审计未全部完成（存在失败或异常）"
        )
        return (
            {"findings": ctx.state.audit_findings, "files_audited": files_audited},
            render_audit(ctx.state.audit_findings, files_audited, progress=final_progress),
        )

    def _split_batches(self, targets: list[tuple[str, Path, str]]) -> list[list[tuple[str, Path, str]]]:
        """Split the audit targets into fixed-size, flushable file batches.

        All targets (sudoers configs first so the highest-value files are
        audited earliest, then shell/python scripts) are chunked into batches
        of ``agent_concurrency`` files each, so every finished batch of files
        is persisted to disk before the next one starts.
        """
        sudoers = [target for target in targets if target[2] == "audit"]
        scripts = [target for target in targets if target[2] == "audit_script"]
        ordered = sudoers + scripts
        chunk = max(1, self.ctx.config.agent_concurrency)
        return [ordered[index : index + chunk] for index in range(0, len(ordered), chunk)]

    def _flush(self, files_audited: list[str], total: int, final: bool, failed: int = 0) -> None:
        """Persist the findings accumulated so far: agent4.json / agent4.md / audit_report.json.

        Called after every audit batch so the on-disk report always reflects
        all completed agents, even if a later batch crashes the phase.
        """
        ctx = self.ctx
        findings = ctx.state.audit_findings
        if final:
            status = "（存在失败 Agent）" if failed else "（全部完成）"
        else:
            status = "（未全部完成）"
        progress = f"{len(files_audited)}/{total} 文件已审计{status}"
        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "model": ctx.config.model,
            "files_audited": files_audited,
            "findings": findings,
            "errors": ctx.state.errors,
            "progress": progress,
        }
        (ctx.state.output_dir / AUDIT_REPORT_NAME).write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        save_phase_result(
            ctx.state.output_dir,
            self.phase_id,
            {"findings": findings, "files_audited": files_audited},
            render_audit(findings, files_audited, progress=progress),
            ctx.config.model,
        )
        logger.info(f"[AGENT] [{self.title}] phase 4/4: progress flushed — {progress}")

    async def _run_audit(self, targets: list[tuple[str, Path, str]]) -> None:
        """Run one audit agent per target file, flushing the report after every batch."""
        ctx = self.ctx
        config = ctx.config
        batches = self._split_batches(targets)
        sudoers_count = sum(1 for _, _, prompt in targets if prompt == "audit")
        logger.info(
            f"[AGENT] [{self.title}] phase 4/4: auditing {len(targets)} downloaded file(s) "
            f"({sudoers_count} sudoers, {len(targets) - sudoers_count} shell script(s)) "
            f"in {len(batches)} batch(es) with up to {config.agent_concurrency} concurrent agent(s)"
        )

        async def audit_one(remote_path: str, local_path: Path, prompt_name: str) -> list[dict[str, Any]]:
            content = local_path.read_text(encoding="utf-8", errors="replace")
            if len(content) > MAX_EMBEDDED_CONTENT:
                content = content[:MAX_EMBEDDED_CONTENT] + f"\n...[truncated {len(content) - MAX_EMBEDDED_CONTENT} chars]"
            system_prompt, user_template = ctx.prompts[prompt_name]
            # Phase-2 context for script targets: sudoers rules referencing this
            # script and its file metadata (owner / permission / attrs).
            rules = ctx.script_rules.get(remote_path, [])
            user_prompt = user_template.format(
                path=remote_path,
                local_path=str(local_path),
                content=content,
                rules="\n".join(f"- {rule}" for rule in rules) or "（未找到引用该脚本的 sudoers 规则）",
                metadata=ctx.script_metadata.get(remote_path, "（未采集到该文件的元数据）"),
            )
            async with ctx.agent_semaphore:
                reply = await self.agent.run(
                    agent_name=f"audit[{remote_path}]",
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    allowed_tools=tools_by_name({"read_local_file", "read_file_metadata", "read_file", "namei"}),
                )
            return extract_findings(reply)

        files_audited: list[str] = []
        total = len(targets)
        failed = 0
        for batch_index, batch in enumerate(batches):
            results = await asyncio.gather(
                *(audit_one(remote, local, prompt) for remote, local, prompt in batch),
                return_exceptions=True,
            )
            for (remote_path, _, _), result in zip(batch, results):
                files_audited.append(remote_path)
                if isinstance(result, BaseException):
                    failed += 1
                    ctx.state.add_error(f"audit agent failed for {remote_path}: {result}")
                    continue
                for finding in result:
                    finding.setdefault("file", remote_path)
                    clamp_snippet(finding)
                    ctx.state.audit_findings.append(finding)

            final = batch_index == len(batches) - 1
            self._flush(sorted(files_audited), total, final, failed)
            if final:
                counts: dict[str, int] = {}
                for finding in ctx.state.audit_findings:
                    severity = str(finding.get("severity", "unknown")).lower()
                    counts[severity] = counts.get(severity, 0) + 1
                summary = ", ".join(f"{severity}={count}" for severity, count in sorted(counts.items())) or "none"
                logger.info(
                    f"[AGENT] [{self.title}] phase 4/4: audit finished with {len(ctx.state.audit_findings)} finding(s) ({summary}); "
                    f"report written to {ctx.state.output_dir / AUDIT_REPORT_NAME}"
                )
