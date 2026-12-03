"""Shared state for one pipeline run: the services, the configuration, inter-phase data and the collected results."""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

from ..config import AgentConfig
from ..llm import AgentTools, UsageLedger
from ..ssh import AsyncSSH


@dataclass
class CollectionState:
    """What a run collected: downloaded files, errors, escalation items, audit findings and the token usage."""

    output_dir: Path
    files: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    # Phase-2 escalation items: {config, rule, escalation_path, script_path, command} per granted command.
    escalations: list[dict[str, Any]] = field(default_factory=list)
    audit_findings: list[dict[str, Any]] = field(default_factory=list)
    # Token usage of the LLM-driven phases (2 / 4 / 5), recorded as the API responses arrive.
    usage: UsageLedger = field(default_factory=UsageLedger)

    def add_file(self, remote_path: str, local_path: Path) -> dict[str, Any]:
        """Register a downloaded file with its size and SHA-256."""
        data = local_path.read_bytes()
        entry = {
            "remote_path": remote_path,
            "local_path": str(local_path),
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        self.files.append(entry)
        return entry

    def add_error(self, message: str) -> None:
        self.errors.append(message)
        logger.warning(f"[AGENT] {message}")


@dataclass
class PipelineContext:
    """Services and configuration shared by every phase, plus the inter-phase data they hand over."""

    ssh: AsyncSSH | None
    config: AgentConfig
    state: CollectionState
    tools: AgentTools
    agent_semaphore: asyncio.Semaphore
    prompts: dict[str, tuple[str, str]]
    start_phase: int

    # Inter-phase data, filled in (or recovered from disk) phase by phase.
    sudoers_files: list[str] = field(default_factory=list)
    script_paths: set[str] = field(default_factory=set)
    downloaded: dict[str, Path] = field(default_factory=dict)
    # Sudoers rules / escalation items referencing each script and the script's
    # metadata (phase 2), consumed by the audit and judge phases as prompt context.
    # Both are keyed by the path phase 3 downloads (the actual path of a symlink).
    script_rules: dict[str, list[str]] = field(default_factory=dict)
    script_escalations: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    script_metadata: dict[str, str] = field(default_factory=dict)

    @property
    def output_dir(self) -> Path:
        return self.state.output_dir

    def require_ssh(self) -> AsyncSSH:
        """The SSH connection, for phases that talk to the host (they only run when one was opened)."""
        if self.ssh is None:
            raise RuntimeError("this phase needs an SSH connection to the remote host")
        return self.ssh
