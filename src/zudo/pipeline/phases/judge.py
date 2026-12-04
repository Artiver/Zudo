"""Phase 5: one judge agent per audited file, validating its findings on the live host.

For every file that produced audit findings, one judge agent receives the
file's findings (each with its PoC) and verifies on the remote host whether
the trigger preconditions actually hold — e.g. a PoC that requires the sudo
user to create a file in a directory is only exploitable when that directory
is user-writable, which the agent confirms with the read-only remote tools.
Scripts (and the files they source) that have no local copy yet are fetched
on demand with ``download_file``. Every finding gets a ``judge`` verdict
attached: ``confirmed`` (触发条件在真实环境成立) /
``refuted`` (不成立) / ``uncertain`` (无法验证). Judge agents need the SSH
connection; results are flushed to agent5.json / agent5.md / judge_report.json
after every batch.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from loguru import logger

from ...reporting import (
    VERDICT_LABELS,
    load_phase_result,
    ordered_counts,
    phase_json_path,
    render_judge,
    verdict_counts,
    verdict_of,
)
from ..phase import AgentPhase, completion_status, run_batched

JUDGE_REPORT = "judge_report.json"
JUDGE_PROMPT = "judge"
JUDGE_TOOLS = frozenset({"read_local_file", "read_file_metadata", "read_file", "list_dir", "namei", "download_file"})
VERDICTS = ("confirmed", "refuted", "uncertain")
SEVERITIES = ("high", "medium", "low")
JUDGE_FIELDS = ("verdict", "severity_adjusted", "preconditions", "call_chain", "evidence", "reasoning")
# Finding fields handed to the judge agent.
PAYLOAD_FIELDS = ("title", "severity", "vulnerability", "poc", "code_snippet")


def normalize_verdict(verdict: dict[str, Any] | None, original_severity: Any) -> dict[str, Any]:
    """Keep only the judge contract fields, defaulting missing or invalid values."""
    verdict = verdict if isinstance(verdict, dict) else {}
    result = {field: verdict.get(field) for field in JUDGE_FIELDS}
    result["verdict"] = str(result["verdict"] or "").strip().lower()
    if result["verdict"] not in VERDICTS:
        result["verdict"] = "uncertain"
    result["severity_adjusted"] = str(result["severity_adjusted"] or "").strip().lower()
    if result["severity_adjusted"] not in SEVERITIES:
        result["severity_adjusted"] = original_severity
    preconditions = result["preconditions"]
    result["preconditions"] = [str(item) for item in preconditions] if isinstance(preconditions, list) else []
    result["call_chain"] = str(result["call_chain"] or "")
    evidence = result["evidence"]
    result["evidence"] = [str(item) for item in evidence] if isinstance(evidence, list) else []
    result["reasoning"] = str(result["reasoning"] or "")
    return result


def group_findings_by_file(findings: Sequence[dict[str, Any]]) -> dict[str, list[int]]:
    """Group findings by their ``file`` field: file path -> indexes into ``findings``."""
    by_file: dict[str, list[int]] = {}
    for index, finding in enumerate(findings):
        path = str(finding.get("file", "")).strip()
        if path:
            by_file.setdefault(path, []).append(index)
    return by_file


class JudgePhase(AgentPhase):
    phase_id = 5
    title = "Judge"

    def load_saved(self) -> None:
        """Recover the phase-4 findings from agent4.json (resume with -s 5), together with the phase's token usage."""
        data = load_phase_result(self.output_dir, 4)
        findings = data.get("findings") if data else None
        if not findings:
            raise RuntimeError(
                f"no phase-4 findings found in {phase_json_path(self.output_dir, 4).name}; run the audit phase first"
            )
        self.ctx.state.audit_findings = findings
        self.ctx.state.usage.restore(4, data.get("usage"))
        logger.info(f"{self.tag} recovered {len(findings)} finding(s) from agent4.json")

    async def execute(self) -> tuple[dict[str, Any], str] | None:
        ctx = self.ctx
        findings = ctx.state.audit_findings
        by_file = group_findings_by_file(findings)
        if not by_file:
            logger.info(f"{self.tag} no audit findings to judge, skipping")
            return None
        items = sorted(by_file.items())
        files_judged = [path for path, _ in items]
        total = sum(len(indexes) for _, indexes in items)
        failed = 0
        try:
            failed = await self._run_judge(items, total)
        except Exception as exc:  # noqa: BLE001 - the findings stay valid without judge verdicts
            ctx.state.add_error(f"judge phase failed: {exc}")
            failed += 1
        progress = self._progress(self._judged(), total, files_judged, failed, final=True)
        return {"files_judged": files_judged, "findings": findings}, render_judge(findings, files_judged, progress)

    def _judged(self) -> int:
        return sum(1 for finding in self.ctx.state.audit_findings if verdict_of(finding) != "unjudged")

    def _progress(self, judged: int, total: int, files_judged: Sequence[str], failed: int, *, final: bool) -> str:
        status = completion_status(final=final, failed=failed)
        return f"{judged}/{total} 项发现在 {len(files_judged)} 个文件上完成判定{status}"

    def _flush(self, files_judged: list[str], total: int, failed: int, *, final: bool) -> None:
        progress = self._progress(self._judged(), total, files_judged, failed, final=final)
        data = {"files_judged": sorted(files_judged), "findings": self.ctx.state.audit_findings}
        self.flush_progress(
            JUDGE_REPORT, data, render_judge(data["findings"], data["files_judged"], progress), progress
        )

    async def _run_judge(self, items: list[tuple[str, list[int]]], total: int) -> int:
        """Run one judge agent per audited file, flushing after every batch; returns the number of failures."""
        ctx = self.ctx
        findings = ctx.state.audit_findings
        files_judged: list[str] = []  # the files finished so far, for the progress line of a flush
        logger.info(
            f"{self.tag} judging {total} finding(s) over {len(items)} file(s) "
            f"with up to {ctx.config.agent_concurrency} concurrent agent(s)"
        )

        async def judge_one(item: tuple[str, list[int]]) -> None:
            path, indexes = item
            payloads = [{field: findings[index].get(field, "") for field in PAYLOAD_FIELDS} for index in indexes]
            rules, metadata = self.script_context(path)
            local_path = ctx.downloaded.get(path)
            verdicts = await self.ask_agent(
                JUDGE_PROMPT,
                agent_name=f"judge[{path}]",
                allowed_tools=JUDGE_TOOLS,
                path=path,
                local_path=str(local_path) if local_path else "（本地无副本，可用 read_file 读取远程文件）",
                rules=rules,
                metadata=metadata,
                findings=json.dumps(payloads, ensure_ascii=False, indent=2),
            )
            for index, verdict in zip(indexes, verdicts, strict=False):
                findings[index]["judge"] = normalize_verdict(verdict, findings[index].get("severity"))

        def after_batch(batch: Sequence[tuple[str, list[int]]], is_final: bool, failed: int) -> None:
            files_judged.extend(path for path, _ in batch)
            self.collect_downloads()
            self._flush(files_judged, total, failed, final=is_final)

        failed = await run_batched(
            items,
            judge_one,
            batch_size=ctx.config.agent_concurrency,
            on_failure=lambda item, exc: ctx.state.add_error(f"judge agent failed for {item[0]}: {exc}"),
            after_batch=after_batch,
        )
        summary = (
            ", ".join(
                f"{verdict}={count}" for verdict, count in ordered_counts(verdict_counts(findings), VERDICT_LABELS)
            )
            or "none"
        )
        logger.info(f"{self.tag} judge finished ({summary}); report written to {self.output_dir / JUDGE_REPORT}")
        return failed
