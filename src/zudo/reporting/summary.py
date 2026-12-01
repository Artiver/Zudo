"""Counting and classification helpers for audit findings."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable
from typing import Any

Finding = dict[str, Any]

SEVERITY_ORDER = ("high", "medium", "low")
VERDICT_LABELS = {
    "confirmed": "可触发",
    "refuted": "不可触发",
    "uncertain": "无法确认",
    "unjudged": "未判定",
}


def severity_of(finding: Finding) -> str:
    """The finding's severity (lower-case), ``"unknown"`` when absent."""
    return str(finding.get("severity", "unknown")).lower()


def verdict_of(finding: Finding) -> str:
    """The finding's judge verdict, or ``"unjudged"`` when there is none or it is not a known verdict."""
    judge = finding.get("judge")
    verdict = str(judge.get("verdict", "")).lower() if isinstance(judge, dict) else ""
    return verdict if verdict in VERDICT_LABELS else "unjudged"


def count_by(items: Iterable[Any], key: Callable[[Any], str]) -> dict[str, int]:
    """Count items per key."""
    counts: dict[str, int] = {}
    for item in items:
        counts[key(item)] = counts.get(key(item), 0) + 1
    return counts


def severity_counts(findings: Iterable[Finding]) -> dict[str, int]:
    return count_by(findings, severity_of)


def verdict_counts(findings: Iterable[Finding]) -> dict[str, int]:
    return count_by(findings, verdict_of)


def ordered_counts(counts: dict[str, int], order: Collection[str] = ()) -> list[tuple[str, int]]:
    """``counts`` as ``(key, count)`` pairs: keys in ``order`` first, the rest alphabetically."""
    known = [(key, counts[key]) for key in order if key in counts]
    return known + sorted((key, count) for key, count in counts.items() if key not in order)
