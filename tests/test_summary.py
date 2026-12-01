from __future__ import annotations

from zudo.reporting.summary import (
    VERDICT_LABELS,
    count_by,
    ordered_counts,
    severity_counts,
    severity_of,
    verdict_counts,
    verdict_of,
)


def test_severity_and_verdict_of() -> None:
    assert severity_of({"severity": "High"}) == "high"
    assert severity_of({}) == "unknown"
    assert verdict_of({"judge": {"verdict": "Confirmed"}}) == "confirmed"
    assert verdict_of({"judge": {"verdict": "maybe"}}) == "unjudged"
    assert verdict_of({"judge": "not a dict"}) == "unjudged"
    assert verdict_of({}) == "unjudged"


def test_count_by_and_specialisations() -> None:
    findings = [
        {"severity": "high"},
        {"severity": "low"},
        {"severity": "high", "judge": {"verdict": "refuted"}},
        {"judge": {"verdict": "confirmed"}},
    ]
    assert count_by([1, 2, 4, 7], key=lambda n: str(n % 2)) == {"1": 2, "0": 2}
    assert severity_counts(findings) == {"high": 2, "low": 1, "unknown": 1}
    assert verdict_counts(findings) == {"refuted": 1, "confirmed": 1, "unjudged": 2}


def test_ordered_counts_puts_known_keys_first_then_sorts_the_rest() -> None:
    counts = {"zebra": 1, "low": 3, "high": 2, "alpha": 4, "medium": 1}
    assert ordered_counts(counts, ("high", "medium", "low")) == [
        ("high", 2),
        ("medium", 1),
        ("low", 3),
        ("alpha", 4),
        ("zebra", 1),
    ]
    assert ordered_counts({"refuted": 1}, VERDICT_LABELS) == [("refuted", 1)]
    assert ordered_counts({}) == []
