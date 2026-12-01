"""Reporting: on-disk artifacts (phase results, reports, manifest), finding statistics and Markdown rendering."""

from .artifacts import (
    load_phase_result,
    phase_json_path,
    phase_md_path,
    save_manifest,
    save_phase_result,
    save_report,
)
from .render import (
    render_analyze,
    render_audit,
    render_discovery,
    render_download,
    render_judge,
)
from .summary import (
    SEVERITY_ORDER,
    VERDICT_LABELS,
    count_by,
    ordered_counts,
    severity_counts,
    severity_of,
    verdict_counts,
    verdict_of,
)

__all__ = [
    "SEVERITY_ORDER",
    "VERDICT_LABELS",
    "count_by",
    "load_phase_result",
    "ordered_counts",
    "phase_json_path",
    "phase_md_path",
    "render_analyze",
    "render_audit",
    "render_discovery",
    "render_download",
    "render_judge",
    "save_manifest",
    "save_phase_result",
    "save_report",
    "severity_counts",
    "severity_of",
    "verdict_counts",
    "verdict_of",
]
