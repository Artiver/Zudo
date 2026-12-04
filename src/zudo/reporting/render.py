"""Markdown rendering of phase results from the Mako templates in ``templates/``.

Data assembly (what to show, in which order) happens here; layout lives in the templates.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from mako.lookup import TemplateLookup

from .summary import (
    SEVERITY_ORDER,
    VERDICT_LABELS,
    Finding,
    ordered_counts,
    severity_counts,
    severity_of,
    verdict_counts,
    verdict_of,
)

TEMPLATES_DIR = Path(__file__).parent / "templates"
_lookup = TemplateLookup(directories=[str(TEMPLATES_DIR)], input_encoding="utf-8")


def _render(template_name: str, **kwargs: Any) -> str:
    return _lookup.get_template(template_name).render(**kwargs)


def _render_body(template_name: str, **kwargs: Any) -> str:
    """Render a phase body, stripping the trailing newline templates add at EOF."""
    return _render(template_name, **kwargs).rstrip("\n")


def render_phase_header(
    phase: int, title: str, generated_at: str, model: str, body: str, usage: dict[str, Any] | None = None
) -> str:
    """The agent{n}.md document: a header followed by the phase ``body``.

    ``usage`` (the token usage of an LLM-driven phase) adds a usage line to the header.
    """
    return _render(
        "phase_header.md.mako",
        phase=phase,
        title=title,
        generated_at=generated_at,
        model=model,
        body=body,
        usage_line=_format_usage(usage),
    )


def _format_usage(usage: dict[str, Any] | None) -> str:
    """The token usage of an LLM-driven phase for the agent{n}.md header; ``""`` when there is nothing to show."""
    if not usage:
        return ""

    def count(name: str) -> int:
        return int(usage.get(name) or 0)

    notes = [f"{count('api_calls')} 次请求，{len(usage.get('agents') or {})} 个 Agent"]
    if count("cached_tokens"):
        notes.append(f"缓存命中 {count('cached_tokens'):,}")
    if count("reasoning_tokens"):
        notes.append(f"推理 {count('reasoning_tokens'):,}")
    if count("api_calls_without_usage"):
        notes.append(f"{count('api_calls_without_usage')} 次请求未返回用量")
    return (
        f"prompt={count('prompt_tokens'):,}，completion={count('completion_tokens'):,}，"
        f"total={count('total_tokens'):,}（{'；'.join(notes)}）"
    )


def render_discovery(sudoers_files: list[str], errors: list[str], pysudoers: dict[str, str] | None = None) -> str:
    return _render_body("discovery.md.mako", sudoers_files=sudoers_files, errors=errors, pysudoers=pysudoers or {})


def render_analyze(
    escalations: list[dict[str, Any]],
    files_analyzed: list[str],
    script_paths: list[str],
    metadata: dict[str, str],
    dropped: dict[str, str],
    resolved: dict[str, str] | None = None,
    progress: str = "",
) -> str:
    """The phase-2 body: the escalation items of every sudoers file, then the verified script paths.

    ``resolved`` (symlink -> actual path) lets an item show the metadata of
    the actual path phase 3 downloads; it is attached to each item as ``target``.
    """
    resolved = resolved or {}
    per_file: dict[str, list[dict[str, Any]]] = {}
    for item in escalations:
        script = str(item.get("script_path") or "")
        per_file.setdefault(str(item.get("config", "?")), []).append({**item, "target": resolved.get(script, script)})
    return _render_body(
        "analyze.md.mako",
        files_analyzed=files_analyzed,
        per_file=per_file,
        script_paths=script_paths,
        metadata=metadata,
        dropped=dropped,
        progress=progress,
    )


def render_download(mapping: dict[str, Path]) -> str:
    return _render_body("download.md.mako", mapping=mapping)


def render_audit(findings: list[Finding], files_audited: list[str], progress: str = "") -> str:
    counts = severity_counts(findings)
    summary = ", ".join(f"**{severity}**: {count}" for severity, count in ordered_counts(counts, SEVERITY_ORDER))

    grouped: dict[str, list[Finding]] = {}
    for finding in findings:
        grouped.setdefault(severity_of(finding), []).append(finding)
    groups = [
        (severity, finding) for severity, _ in ordered_counts(counts, SEVERITY_ORDER) for finding in grouped[severity]
    ]

    return _render_body(
        "audit.md.mako",
        findings=findings,
        files_audited=files_audited,
        summary=summary,
        groups=groups,
        progress=progress,
    )


def _judge_of(finding: Finding) -> dict[str, Any]:
    judge = finding.get("judge")
    return judge if isinstance(judge, dict) else {}


def _indent(text: Any, prefix: str = "    ") -> str:
    """Indent every line of a multi-line block (a PoC) so it stays inside the list item that holds it."""
    return "\n".join(f"{prefix}{line}" if line else "" for line in str(text).splitlines())


_TREE_ARROW = re.compile(r"\s*→\s*")
_TREE_ASCII_ARROW = re.compile(r"\s*(?:-->|->)\s*")


def _chain_tree(text: Any) -> str:
    """The judge's call chain (``入口 → 函数A(...) → 漏洞行``) as a tree with one node per line.

    Returns ``""`` when the text has no arrow separators (a free-form description of where the chain breaks).
    """
    text = str(text or "").strip()
    separators = _TREE_ARROW if "→" in text else _TREE_ASCII_ARROW
    nodes = [node.strip(" ；;") for node in separators.split(text)]
    nodes = [node for node in nodes if node]
    if len(nodes) < 2:
        return ""
    return "\n".join([nodes[0], *("    " * depth + f"└── {node}" for depth, node in enumerate(nodes[1:], start=1))])


def render_judge(findings: list[Finding], files_judged: list[str], progress: str = "") -> str:
    counts = verdict_counts(findings)
    summary = ", ".join(
        f"**{VERDICT_LABELS[verdict]}**: {count}" for verdict, count in ordered_counts(counts, VERDICT_LABELS)
    )

    grouped: dict[str, list[Finding]] = {}
    for finding in findings:
        grouped.setdefault(str(finding.get("file", "?")), []).append(finding)
    groups = [(path, grouped[path]) for path in files_judged if path in grouped]

    return _render_body(
        "judge.md.mako",
        findings=findings,
        files_judged=files_judged,
        groups=groups,
        summary=summary,
        progress=progress,
        verdict_labels=VERDICT_LABELS,
        verdict_of=verdict_of,
        judge_of=_judge_of,
        indent=_indent,
        chain_tree=_chain_tree,
        severity_of=lambda finding: _judge_of(finding).get("severity_adjusted") or finding.get("severity", "?"),
    )
