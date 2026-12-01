"""Five-phase multi-agent pipeline for sudoers collection and auditing.

Phases:
  1. discovery         — deterministic (no LLM): parse include directives with
                         pysudoers/raw text and download every sudoers config
  2. analyze          — deterministic (no LLM): parse downloaded copies with
                        pysudoers, verify referenced scripts exist via
                        read_file_metadata; only present ones move on
  3. download         — stage and download every still-missing target via one scp call
  4. audit agents     — one per downloaded file (sudoers configs and shell
                        scripts), flag privilege escalation risks
  5. judge agents     — one per audited file: verify on the live host whether
                        each finding's PoC preconditions actually hold
                        (confirmed / refuted / uncertain)
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from loguru import logger

from ..config import AgentConfig, load_prompts
from ..ssh_tunnel import AsyncSSH
from .core import BaseAgent, CollectionState, SudoCollectionTools, create_client, write_manifest
from .phases import (
    AnalyzePhase,
    AuditPhase,
    DiscoveryPhase,
    DownloadPhase,
    JudgePhase,
    PipelineContext,
    recover_downloaded,
)


class SudoCollectionPipeline:
    """Orchestrates the collection phases over one pipeline context."""

    def __init__(self, ssh: AsyncSSH, output_dir: str | Path, config: AgentConfig, start_phase: int = 1):
        state = CollectionState(output_dir=Path(output_dir).expanduser().resolve())
        state.output_dir.mkdir(parents=True, exist_ok=True)
        client = create_client(config)
        self.ctx = PipelineContext(
            ssh=ssh,
            config=config,
            state=state,
            client=client,
            tools=SudoCollectionTools(ssh, state, asyncio.Semaphore(config.max_api_concurrency)),
            agent_semaphore=asyncio.Semaphore(config.agent_concurrency),
            prompts=load_prompts(),
            start_phase=start_phase,
        )

    async def run(self) -> CollectionState:
        """Run (or resume) the multi-agent pipeline and return the collected state."""
        ctx = self.ctx
        start = ctx.start_phase
        config = ctx.config
        agent = BaseAgent(ctx.client, config, ctx.tools)

        logger.info(
            f"[AGENT] start phase={start}/5 model={config.model} max_api_concurrency={config.max_api_concurrency} "
            f"agent_concurrency={config.agent_concurrency} output={ctx.state.output_dir}"
        )
        completed: dict[int, Path] = {}  # phase -> agent{n}.md path

        if start <= 1:
            completed[1] = await DiscoveryPhase(ctx, agent).run()
        elif start <= 3:
            DiscoveryPhase(ctx, agent).load_saved()

        if start <= 2 and ctx.sudoers_files:
            completed[2] = await AnalyzePhase(ctx, agent).run()
        elif start == 3:
            AnalyzePhase(ctx, agent).load_saved()
        elif start == 4:
            # Optional context for the audit phase: sudoers rules and script metadata.
            AnalyzePhase(ctx, agent).load_saved(tolerant=True)

        if start <= 3:
            completed[3] = await DownloadPhase(ctx, agent).run()
        else:
            ctx.downloaded = recover_downloaded(ctx.state.output_dir)
            if not ctx.downloaded:
                raise RuntimeError(
                    f"no downloaded files found in {ctx.state.output_dir}; "
                    "run the pipeline with -s 1 (or -s 3) first"
                )

        if start <= 4:
            completed[4] = await AuditPhase(ctx, agent).run()
            completed[5] = await JudgePhase(ctx, agent).run()
        else:  # start == 5: resume the judge phase from the saved phase-4 results.
            ctx.downloaded = recover_downloaded(ctx.state.output_dir)
            judge = JudgePhase(ctx, agent)
            judge.load_saved()
            completed[5] = await judge.run()

        write_manifest(
            ctx.state,
            config,
            extra={
                "start_phase": start,
                "phase_artifacts": {
                    str(phase): str(md_path) for phase, md_path in sorted(completed.items())
                },
                "audit_findings_count": len(ctx.state.audit_findings),
            },
        )
        return ctx.state


async def run_sudo_collection(
    ssh: AsyncSSH,
    output_dir: str | Path,
    config: AgentConfig,
    start_phase: int = 1,
) -> CollectionState:
    """Run (or resume) the multi-agent pipeline and return the collected state.

    ``start_phase`` (1-5) skips earlier phases, loading their results from the
    agent{n}.json artifacts in ``output_dir``. Starting at phase 4 is fully
    local: no SSH connection is needed; phase 5 (judge) needs SSH again to
    verify PoC preconditions on the live host.
    """
    return await SudoCollectionPipeline(ssh, output_dir, config, start_phase).run()
