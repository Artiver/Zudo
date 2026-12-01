"""Per-phase result persistence: agent{n}.json (machine) + agent{n}.md (human-readable).

Markdown bodies are rendered from the Mako templates in ``zudo/templates/``.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from loguru import logger
from mako.lookup import TemplateLookup

TEMPLATES_DIR = Path(__file__).parent.parent / "templates"

_lookup = TemplateLookup(directories=[str(TEMPLATES_DIR)], input_encoding="utf-8")

PHASE_TITLES = {1: "Discovery", 2: "Analyze", 3: "Download", 4: "Audit", 5: "Judge"}
SEVERITY_ORDER = ["high", "medium", "low"]
VERDICT_LABELS = {
    "confirmed": "可触发",
    "refuted": "不可触发",
    "uncertain": "无法确认",
    "unjudged": "未判定",
}


def _render(template_name: str, **kwargs: Any) -> str:
    return _lookup.get_template(template_name).render(**kwargs)


def _render_body(template_name: str, **kwargs: Any) -> str:
    """Render a phase body; strip the trailing newline templates add at EOF.

    Bodies are inserted into agent{n}.md by save_phase_result, which appends
    its own final newline.
    """
    return _render(template_name, **kwargs).rstrip("\n")


def phase_json_path(output_dir: Path, phase: int) -> Path:
    return output_dir / f"agent{phase}.json"


def phase_md_path(output_dir: Path, phase: int) -> Path:
    return output_dir / f"agent{phase}.md"


def save_phase_result(
    output_dir: Path, phase: int, data: dict[str, Any], md_body: str, model: str = ""
) -> Path:
    """Write agent{n}.json (``data`` + metadata) and agent{n}.md (header + ``md_body``)."""
    now = datetime.now(timezone.utc).isoformat()
    json_path = phase_json_path(output_dir, phase)
    json_path.write_text(
        json.dumps(
            {"phase": phase, "title": PHASE_TITLES[phase], "generated_at": now, "model": model, **data},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    md_path = phase_md_path(output_dir, phase)
    md_path.write_text(
        _render(
            "phase_header.md.mako",
            phase=phase,
            title=PHASE_TITLES[phase],
            generated_at=now,
            model=model,
            body=md_body,
        ),
        encoding="utf-8",
    )
    logger.info(f"[AGENT] phase {phase} result saved: {json_path.name} / {md_path.name}")
    return md_path


def load_phase_result(output_dir: Path, phase: int) -> dict[str, Any] | None:
    """Load a previously saved agent{n}.json, or None when it does not exist."""
    json_path = phase_json_path(output_dir, phase)
    if not json_path.is_file():
        return None
    try:
        return json.loads(json_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"corrupted phase result file {json_path}: {exc}") from exc


# --- Markdown renderers (data assembly here, layout in templates/) -----------------


def render_discovery(
    sudoers_files: list[str], errors: list[str], pysudoers: dict[str, str] | None = None
) -> str:
    return _render_body(
        "discovery.md.mako",
        sudoers_files=sudoers_files,
        errors=errors,
        pysudoers=pysudoers or {},
    )


def render_analyze(
    per_file: dict[str, list[dict[str, Any]]],
    script_paths: list[str],
    metadata: dict[str, str],
    dropped: dict[str, str],
) -> str:
    return _render_body(
        "analyze.md.mako",
        per_file=per_file,
        script_paths=script_paths,
        metadata=metadata,
        dropped=dropped,
    )


def render_download(mapping: dict[str, Path]) -> str:
    return _render_body("download.md.mako", mapping=mapping)


def render_audit(findings: list[dict[str, Any]], files_audited: list[str], progress: str = "") -> str:
    counts: dict[str, int] = {}
    for finding in findings:
        severity = str(finding.get("severity", "unknown")).lower()
        counts[severity] = counts.get(severity, 0) + 1
    summary = ", ".join(f"**{sev}**: {counts[sev]}" for sev in SEVERITY_ORDER if sev in counts)
    others = {sev: count for sev, count in counts.items() if sev not in SEVERITY_ORDER}
    if others:
        summary += "".join(f", **{sev}**: {count}" for sev, count in sorted(others.items()))

    grouped: dict[str, list[dict[str, Any]]] = {}
    for finding in findings:
        grouped.setdefault(str(finding.get("severity", "unknown")).lower(), []).append(finding)
    groups: list[tuple[str, dict[str, Any]]] = [
        (severity, finding)
        for severity in SEVERITY_ORDER + sorted(others)
        for finding in grouped.get(severity, [])
    ]
    body = _render_body(
        "audit.md.mako",
        findings=findings,
        files_audited=files_audited,
        summary=summary,
        groups=groups,
        progress=progress,
    )
    # The original renderer ended each finding block with a blank line; restore
    # that single trailing newline when findings are present.
    return body + "\n" if findings else body


def render_judge(findings: list[dict[str, Any]], files_judged: list[str], progress: str = "") -> str:
    counts: dict[str, int] = {}
    for finding in findings:
        verdict = _verdict_of(finding)
        counts[verdict] = counts.get(verdict, 0) + 1
    summary = ", ".join(
        f"**{VERDICT_LABELS[verdict]}**: {counts[verdict]}"
        for verdict in VERDICT_LABELS
        if verdict in counts
    )

    grouped: dict[str, list[dict[str, Any]]] = {}
    for finding in findings:
        grouped.setdefault(str(finding.get("file", "?")), []).append(finding)
    groups = [(path, grouped[path]) for path in files_judged if path in grouped]

    def judge_of(finding: dict[str, Any]) -> dict[str, Any]:
        return finding.get("judge") if isinstance(finding.get("judge"), dict) else {}

    body = _render_body(
        "judge.md.mako",
        findings=findings,
        files_judged=files_judged,
        groups=groups,
        summary=summary,
        progress=progress,
        verdict_labels=VERDICT_LABELS,
        verdict_of=_verdict_of,
        severity_of=lambda finding: judge_of(finding).get("severity_adjusted") or finding.get("severity", "?"),
        judge_of=judge_of,
    )
    return body + "\n" if findings else body


def _verdict_of(finding: dict[str, Any]) -> str:
    judge = finding.get("judge")
    verdict = str(judge.get("verdict", "")).lower() if isinstance(judge, dict) else ""
    return verdict if verdict in VERDICT_LABELS else "unjudged"
