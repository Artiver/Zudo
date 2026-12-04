"""The five-phase pipeline orchestrator and its resume logic.

Phases:
  1. discovery  — deterministic (no LLM): parse include directives and download every sudoers config
  2. analyze    — one LLM agent per sudoers file: escalation path, script and sudo command of every rule;
                  the referenced scripts are then verified on the host (deterministic)
  3. download   — stage and download every confirmed script via one scp call
  4. audit      — one LLM agent per downloaded script, flag privilege escalation risks
  5. judge      — one LLM agent per audited file, verify each finding's PoC preconditions on the live host
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from loguru import logger

from ..config import AgentConfig, load_prompts
from ..llm import AgentRunner, AgentTools, create_client
from ..reporting import save_manifest
from ..ssh import AsyncSSH
from .context import CollectionState, PipelineContext
from .phase import AUDIT_ONLY_PHASE, PHASE_COUNT, Phase
from .phases import AnalyzePhase, AuditPhase, DiscoveryPhase, DownloadPhase, JudgePhase, recover_downloaded


class SudoCollectionPipeline:
    """Orchestrates the phases over one pipeline context."""

    def __init__(self, ssh: AsyncSSH | None, output_dir: str | Path, config: AgentConfig, start_phase: int = 1):
        output_dir = Path(output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        self.ctx = PipelineContext(
            ssh=ssh,
            config=config,
            state=CollectionState(output_dir=output_dir),
            tools=AgentTools(
                ssh,
                output_dir,
                asyncio.Semaphore(config.max_api_concurrency),
                max_tool_output=config.max_tool_output,
                max_download_bytes=config.max_download_bytes,
            ),
            agent_semaphore=asyncio.Semaphore(config.agent_concurrency),
            prompts=load_prompts(),
            start_phase=start_phase,
        )
        self.agent = AgentRunner(create_client(config), config, self.ctx.tools)

    async def run(self) -> CollectionState:
        """Run (or resume) the pipeline and return the collected state.

        ``start_phase`` (1-5) skips the earlier phases, loading their results
        from the agent{n}.json artifacts in the output directory. Phases 1-3
        never run without an SSH connection.
        """
        ctx, agent, start = self.ctx, self.agent, self.ctx.start_phase
        logger.info(
            f"[AGENT] start phase={start}/{PHASE_COUNT} model={ctx.config.model} "
            f"max_api_concurrency={ctx.config.max_api_concurrency} agent_concurrency={ctx.config.agent_concurrency} "
            f"max_tool_output={ctx.config.max_tool_output} max_download_bytes={ctx.config.max_download_bytes} "
            f"output={ctx.output_dir}"
        )
        completed: dict[int, Path] = {}  # phase -> agent{n}.md path

        if start <= 1:
            await self._run_phase(completed, DiscoveryPhase(ctx))
        elif start <= 3:
            DiscoveryPhase(ctx).load_saved()

        analyze = AnalyzePhase(ctx, agent)
        if start <= 2 and ctx.sudoers_files:
            await self._run_phase(completed, analyze)
        elif start == 3:
            analyze.load_saved()
        else:  # audit / judge only: phase-2 data is optional prompt context
            analyze.load_saved(tolerant=True)

        if start <= 3:
            await self._run_phase(completed, DownloadPhase(ctx))
        else:
            ctx.downloaded = recover_downloaded(ctx.output_dir)
            if not ctx.downloaded:
                raise RuntimeError(
                    f"no downloaded files found in {ctx.output_dir}; run the pipeline with -s 1 (or -s 3) first"
                )

        if start <= AUDIT_ONLY_PHASE:
            await self._run_phase(completed, AuditPhase(ctx, agent))
        if start != AUDIT_ONLY_PHASE:  # judge needs the live host, which "-s 4" deliberately does not connect to
            judge = JudgePhase(ctx, agent)
            if start > AUDIT_ONLY_PHASE:
                judge.load_saved()
            await self._run_phase(completed, judge)

        save_manifest(
            ctx.state,
            ctx.config.model,
            extra={
                "start_phase": start,
                "phase_artifacts": {str(phase): str(md_path) for phase, md_path in sorted(completed.items())},
                "audit_findings_count": len(ctx.state.audit_findings),
                "usage": ctx.state.usage.summary(),
            },
        )
        return ctx.state

    @staticmethod
    async def _run_phase(completed: dict[int, Path], phase: Phase) -> None:
        """Run ``phase`` and remember its agent{n}.md path when it produced one."""
        md_path = await phase.run()
        if md_path is not None:
            completed[phase.phase_id] = md_path


async def run_sudo_collection(
    ssh: AsyncSSH | None,
    output_dir: str | Path,
    config: AgentConfig,
    start_phase: int = 1,
) -> CollectionState:
    """Run (or resume) the pipeline; see :class:`SudoCollectionPipeline`."""
    return await SudoCollectionPipeline(ssh, output_dir, config, start_phase).run()
