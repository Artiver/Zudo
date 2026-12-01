"""Shared pipeline context and the abstract Phase base class."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

from ...config import AgentConfig
from ...ssh_tunnel import AsyncSSH
from ..core import BaseAgent, CollectionState, SudoCollectionTools
from ..reporting import save_phase_result


@dataclass
class PipelineContext:
    """Shared state for one pipeline run: services, configuration and inter-phase data."""

    ssh: AsyncSSH | None
    config: AgentConfig
    state: CollectionState
    client: AsyncOpenAI
    tools: SudoCollectionTools
    agent_semaphore: asyncio.Semaphore
    prompts: dict[str, tuple[str, str]]
    start_phase: int

    # Inter-phase data, filled in (or recovered from disk) phase by phase.
    sudoers_files: list[str] = field(default_factory=list)
    script_paths: set[str] = field(default_factory=set)
    downloaded: dict[str, Path] = field(default_factory=dict)
    # Referencing sudoers rules and file metadata per script path (phase-2 data),
    # consumed by the audit phase to describe findings.
    script_rules: dict[str, list[str]] = field(default_factory=dict)
    script_metadata: dict[str, str] = field(default_factory=dict)


class Phase(ABC):
    """One pipeline phase: run its agents, produce (json data, markdown body)."""

    phase_id: int
    title: str

    def __init__(self, ctx: PipelineContext, agent: BaseAgent):
        self.ctx = ctx
        self.agent = agent

    @abstractmethod
    async def execute(self) -> tuple[dict[str, Any], str] | None:
        """Run the phase; return (agent{n}.json data, agent{n}.md body), or None to skip saving."""

    async def run(self) -> Path | None:
        """Execute the phase and persist its agent{n}.json / agent{n}.md artifacts."""
        result = await self.execute()
        if result is None:
            return None
        data, md_body = result
        return save_phase_result(self.ctx.state.output_dir, self.phase_id, data, md_body, self.ctx.config.model)
