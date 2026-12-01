"""Collection state tracking and manifest writing."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from loguru import logger

from ...config import AgentConfig


@dataclass
class CollectionState:
    output_dir: Path
    files: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    audit_findings: list[dict[str, Any]] = field(default_factory=list)

    def add_file(self, remote_path: str, local_path: Path) -> dict[str, Any]:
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


def write_manifest(state: CollectionState, config: AgentConfig, extra: dict[str, Any] | None = None) -> Path:
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": config.model,
        "output_dir": str(state.output_dir),
        "files": state.files,
        "audit_findings": state.audit_findings,
        "errors": state.errors,
    }
    if extra:
        manifest.update(extra)
    manifest_path = state.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"[AGENT] manifest written to {manifest_path} ({len(state.files)} file(s))")
    return manifest_path
