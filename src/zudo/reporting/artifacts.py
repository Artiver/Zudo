"""On-disk artifacts: agent{n}.json / agent{n}.md per phase, the audit/judge reports and the manifest."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from .render import render_phase_header

if TYPE_CHECKING:
    from ..pipeline.context import CollectionState


def phase_json_path(output_dir: Path, phase: int) -> Path:
    return output_dir / f"agent{phase}.json"


def phase_md_path(output_dir: Path, phase: int) -> Path:
    return output_dir / f"agent{phase}.md"


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def save_phase_result(
    output_dir: Path, phase: int, title: str, data: dict[str, Any], md_body: str, model: str = ""
) -> Path:
    """Write agent{n}.json (metadata + ``data``) and agent{n}.md (header + ``md_body``); returns the .md path.

    A ``usage`` key in ``data`` (the LLM-driven phases) is shown as a line of the Markdown header.
    """
    now = _utc_now()
    write_json(
        phase_json_path(output_dir, phase),
        {"phase": phase, "title": title, "generated_at": now, "model": model, **data},
    )
    md_path = phase_md_path(output_dir, phase)
    md_path.write_text(
        render_phase_header(phase, title, generated_at=now, model=model, body=md_body, usage=data.get("usage")),
        encoding="utf-8",
    )
    logger.info(f"[AGENT] phase {phase} result saved: agent{phase}.json / agent{phase}.md")
    return md_path


def load_phase_result(output_dir: Path, phase: int) -> dict[str, Any] | None:
    """Load a previously saved agent{n}.json, or ``None`` when it does not exist."""
    json_path = phase_json_path(output_dir, phase)
    if not json_path.is_file():
        return None
    try:
        return json.loads(json_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"corrupted phase result file {json_path}: {exc}") from exc


def save_report(
    output_dir: Path,
    name: str,
    model: str,
    fields: dict[str, Any],
    errors: list[str],
    progress: str,
) -> Path:
    """Write a phase report (``audit_report.json`` / ``judge_report.json``): run metadata plus ``fields``."""
    path = output_dir / name
    write_json(path, {"generated_at": _utc_now(), "model": model, **fields, "errors": errors, "progress": progress})
    return path


def save_manifest(state: CollectionState, model: str, extra: dict[str, Any] | None = None) -> Path:
    """Write ``manifest.json``: everything a run collected, plus optional ``extra`` metadata."""
    manifest = {
        "generated_at": _utc_now(),
        "model": model,
        "output_dir": str(state.output_dir),
        "files": state.files,
        "audit_findings": state.audit_findings,
        "errors": state.errors,
    }
    if extra:
        manifest.update(extra)
    path = state.output_dir / "manifest.json"
    write_json(path, manifest)
    logger.info(f"[AGENT] manifest written to {path} ({len(state.files)} file(s))")
    return path
