"""Phase 5: judge agents validating audit findings against the live host.

For every file that produced audit findings, one judge agent receives the
file's findings (each with its PoC) and verifies on the real remote host
whether the trigger preconditions actually hold — e.g. a PoC that requires
the sudo user to create a file in a directory is only exploitable when that
directory is user-writable, which the agent confirms via read_file_metadata /
list_dir / namei. Every finding gets a ``judge`` verdict attached:
"confirmed" (触发条件在真实环境成立) / "refuted" (不成立) / "uncertain"
(无法验证). Only strictly read-only remote tools are exposed to judge agents.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from typing import Any

from loguru import logger

from ..core import extract_json_objects, tools_by_name
from ..reporting import load_phase_result, render_judge, save_phase_result
from .base import Phase

JUDGE_REPORT_NAME = "judge_report.json"
JUDGE_TOOLS = {"read_local_file", "read_file_metadata", "read_file", "list_dir", "namei"}
VERDICTS = ("confirmed", "refuted", "uncertain")
JUDGE_FIELDS = ("verdict", "severity_adjusted", "preconditions", "call_chain", "evidence", "reasoning")


def normalize_verdict(verdict: dict[str, Any] | None, original_severity: Any) -> dict[str, Any]:
    """Keep only the judge contract fields, defaulting missing values."""
    verdict = verdict if isinstance(verdict, dict) else {}
    result = {field: verdict.get(field) for field in JUDGE_FIELDS}
    if not isinstance(result["verdict"], str):
        result["verdict"] = ""
    result["verdict"] = result["verdict"].strip().lower()
    if result["verdict"] not in VERDICTS:
        result["verdict"] = "uncertain"
    result["severity_adjusted"] = str(result["severity_adjusted"] or "").strip().lower()
    if result["severity_adjusted"] not in ("high", "medium", "low"):
        result["severity_adjusted"] = original_severity
    preconditions = result["preconditions"]
    result["preconditions"] = [str(item) for item in preconditions] if isinstance(preconditions, list) else []
    result["call_chain"] = str(result["call_chain"] or "")
    evidence = result["evidence"]
    result["evidence"] = [str(item) for item in evidence] if isinstance(evidence, list) else []
    result["reasoning"] = str(result["reasoning"] or "")
    return result


class JudgePhase(Phase):
    phase_id = 5
    title = "Judge"

    def load_saved(self) -> None:
        """Recover the phase-4 findings from agent4.json (resume with -s 5)."""
        data = load_phase_result(self.ctx.state.output_dir, 4)
        findings = data.get("findings") if data else None
        if not findings:
            raise RuntimeError(
                f"no phase-4 findings found in {self.ctx.state.output_dir / 'agent4.json'}; "
                "run the audit phase first"
            )
        self.ctx.state.audit_findings = findings
        logger.info(f"[AGENT] [{self.title}] phase 5/5: recovered {len(findings)} finding(s) from agent4.json")

    async def execute(self) -> tuple[dict[str, Any], str] | None:
        ctx = self.ctx
        findings = ctx.state.audit_findings
        by_file = self._group_findings(findings)
        if not by_file:
            logger.info(f"[AGENT] [{self.title}] phase 5/5: no audit findings to judge, skipping")
            return None
        failed = 0
        try:
            failed = await self._run_judge(by_file)
        except Exception as exc:  # noqa: BLE001 - findings stay valid without judge verdicts
            ctx.state.add_error(f"judge phase failed: {exc}")
        files_judged = sorted(by_file)
        judged = sum(1 for finding in findings if finding.get("judge"))
        total = sum(len(indexes) for indexes in by_file.values())
        progress = (
            f"{judged}/{total} 项发现在 {len(files_judged)} 个文件上完成判定（全部完成）"
            if not failed
            else f"{judged}/{total} 项发现在 {len(files_judged)} 个文件上完成判定（存在失败）"
        )
        return (
            {"files_judged": files_judged, "findings": findings},
            render_judge(findings, files_judged, progress=progress),
        )

    def _group_findings(self, findings: list[dict[str, Any]]) -> dict[str, list[int]]:
        """Group the findings by their ``file`` field: file path -> finding indexes."""
        by_file: dict[str, list[int]] = {}
        for index, finding in enumerate(findings):
            path = str(finding.get("file", "")).strip()
            if path:
                by_file.setdefault(path, []).append(index)
        return by_file

    def _flush(
        self,
        files_judged: list[str],
        judged: int,
        total: int,
        final: bool,
        failed: int,
    ) -> None:
        """Persist the verdicts accumulated so far: agent5.json / agent5.md / judge_report.json.

        Called after every judged batch so the on-disk report always reflects
        all completed judge agents, even if a later batch crashes the phase.
        """
        ctx = self.ctx
        findings = ctx.state.audit_findings
        if final:
            status = "（存在失败 Agent）" if failed else "（全部完成）"
        else:
            status = "（未全部完成）"
        progress = f"{judged}/{total} 项发现在 {len(files_judged)} 个文件上完成判定{status}"
        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "model": ctx.config.model,
            "files_judged": sorted(files_judged),
            "findings": findings,
            "errors": ctx.state.errors,
            "progress": progress,
        }
        (ctx.state.output_dir / JUDGE_REPORT_NAME).write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        save_phase_result(
            ctx.state.output_dir,
            self.phase_id,
            {"files_judged": sorted(files_judged), "findings": findings},
            render_judge(findings, sorted(files_judged), progress=progress),
            ctx.config.model,
        )
        logger.info(f"[AGENT] [{self.title}] phase 5/5: progress flushed — {progress}")

    async def _run_judge(self, by_file: dict[str, list[int]]) -> int:
        """Run one judge agent per audited file, flushing after every batch."""
        ctx = self.ctx
        config = ctx.config
        findings = ctx.state.audit_findings
        items = sorted(by_file.items())
        chunk = max(1, config.agent_concurrency)
        batches = [items[index : index + chunk] for index in range(0, len(items), chunk)]
        logger.info(
            f"[AGENT] [{self.title}] phase 5/5: judging {len(findings)} finding(s) over {len(items)} file(s) "
            f"in {len(batches)} batch(es) with up to {config.agent_concurrency} concurrent agent(s)"
        )

        async def judge_one(path: str, indexes: list[int]) -> dict[int, dict[str, Any]]:
            target_findings = [findings[index] for index in indexes]
            payloads = [
                {
                    "title": finding.get("title", ""),
                    "severity": finding.get("severity", ""),
                    "vulnerability": finding.get("vulnerability", ""),
                    "poc": finding.get("poc", ""),
                    "code_snippet": finding.get("code_snippet", ""),
                }
                for finding in target_findings
            ]
            system_prompt, user_template = ctx.prompts["judge"]
            local_path = ctx.downloaded.get(path)
            rules = ctx.script_rules.get(path, [])
            user_prompt = user_template.format(
                path=path,
                local_path=str(local_path) if local_path else "（本地无副本，可用 read_file 读取远程文件）",
                rules="\n".join(f"- {rule}" for rule in rules) or "（未找到引用该文件的 sudoers 规则）",
                metadata=ctx.script_metadata.get(path, "（未采集到该文件的元数据）"),
                findings=json.dumps(payloads, ensure_ascii=False, indent=2),
            )
            async with ctx.agent_semaphore:
                reply = await self.agent.run(
                    agent_name=f"judge[{path}]",
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    allowed_tools=tools_by_name(JUDGE_TOOLS),
                )
            verdicts = extract_json_objects(reply)
            return {
                index: normalize_verdict(verdict, findings[index].get("severity"))
                for index, verdict in zip(indexes, verdicts)
            }

        files_judged: list[str] = []
        judged = 0
        total = len(findings)
        failed = 0
        for batch_index, batch in enumerate(batches):
            results = await asyncio.gather(
                *(judge_one(path, indexes) for path, indexes in batch),
                return_exceptions=True,
            )
            for (path, indexes), result in zip(batch, results):
                files_judged.append(path)
                if isinstance(result, BaseException):
                    failed += 1
                    ctx.state.add_error(f"judge agent failed for {path}: {result}")
                    continue
                for index, verdict in result.items():
                    findings[index]["judge"] = verdict
                judged += len(result)

            final = batch_index == len(batches) - 1
            self._flush(files_judged, judged, total, final, failed)
            if final:
                counts: dict[str, int] = {}
                for finding in findings:
                    verdict = str((finding.get("judge") or {}).get("verdict", "unjudged")).lower()
                    counts[verdict] = counts.get(verdict, 0) + 1
                summary = ", ".join(f"{verdict}={count}" for verdict, count in sorted(counts.items())) or "none"
                logger.info(
                    f"[AGENT] [{self.title}] phase 5/5: judge finished ({summary}); "
                    f"report written to {ctx.state.output_dir / JUDGE_REPORT_NAME}"
                )
        return failed
