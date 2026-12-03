from __future__ import annotations

from collections.abc import Callable

from zudo.llm.usage import TokenUsage, UsageLedger

UsageBlock = Callable[..., object]


def test_token_usage_sums_every_response_and_treats_unreported_details_as_zero(usage_block: UsageBlock) -> None:
    total = TokenUsage()
    total.add(usage_block(100, 20, cached=40, reasoning=5))
    total.add(usage_block(10, 1))
    assert total == TokenUsage(
        api_calls=2, prompt_tokens=110, completion_tokens=21, total_tokens=131, cached_tokens=40, reasoning_tokens=5
    )


def test_token_usage_counts_a_response_without_a_usage_block() -> None:
    total = TokenUsage()
    total.add(None)
    total.add(None)
    assert total == TokenUsage(api_calls=2, api_calls_without_usage=2)


def test_token_usage_dict_round_trip_skips_unknown_keys_and_defaults_missing_fields() -> None:
    usage = TokenUsage(api_calls=3, prompt_tokens=7, completion_tokens=2, total_tokens=9)
    assert TokenUsage.from_dict({**usage.as_dict(), "agents": {}, "restored": True}) == usage
    assert TokenUsage.from_dict({}) == TokenUsage()


def test_usage_ledger_totals_per_phase_and_per_agent(usage_block: UsageBlock) -> None:
    ledger = UsageLedger()
    ledger.record(4, "audit[/b.sh]", usage_block(200, 20))
    ledger.record(2, "analyze[/etc/sudoers]", usage_block(50, 5))
    ledger.record(4, "audit[/a.sh]", usage_block(100, 10))
    ledger.record(4, "audit[/a.sh]", None)

    totals = TokenUsage(
        api_calls=3, api_calls_without_usage=1, prompt_tokens=300, completion_tokens=30, total_tokens=330
    ).as_dict()
    first = TokenUsage(
        api_calls=2, api_calls_without_usage=1, prompt_tokens=100, completion_tokens=10, total_tokens=110
    ).as_dict()
    second = TokenUsage(api_calls=1, prompt_tokens=200, completion_tokens=20, total_tokens=220).as_dict()
    assert ledger.phase_dict(4) == {**totals, "agents": {"audit[/a.sh]": first, "audit[/b.sh]": second}}
    assert ledger.phase_dict(5) == {**TokenUsage().as_dict(), "agents": {}}  # no API call in this phase yet


def test_usage_ledger_summary_totals_the_phases_without_agent_detail(usage_block: UsageBlock) -> None:
    ledger = UsageLedger()
    ledger.record(2, "analyze[/etc/sudoers]", usage_block(50, 5))
    ledger.record(4, "audit[/a.sh]", usage_block(100, 10))
    ledger.record(5, "judge[/a.sh]", None)

    def phase(usage: TokenUsage) -> dict:
        return {**usage.as_dict(), "restored": False}

    assert ledger.summary() == {
        "phases": {
            "2": phase(TokenUsage(api_calls=1, prompt_tokens=50, completion_tokens=5, total_tokens=55)),
            "4": phase(TokenUsage(api_calls=1, prompt_tokens=100, completion_tokens=10, total_tokens=110)),
            "5": phase(TokenUsage(api_calls=1, api_calls_without_usage=1)),
        },
        "total": TokenUsage(
            api_calls=3, api_calls_without_usage=1, prompt_tokens=150, completion_tokens=15, total_tokens=165
        ).as_dict(),
    }


def test_usage_ledger_restore_loads_a_skipped_phase_exactly_once() -> None:
    saved = {
        "api_calls": 2,
        "api_calls_without_usage": 1,
        "prompt_tokens": 10,
        "completion_tokens": 2,
        "total_tokens": 12,
        "cached_tokens": 4,
        "agents": {"audit[/a.sh]": {"api_calls": 2, "api_calls_without_usage": 1, "prompt_tokens": 10}},
    }
    ledger = UsageLedger()
    assert ledger.restore(4, saved) is True
    assert ledger.restore(4, saved) is False  # a phase is never counted twice
    assert ledger.restore(2, None) is False  # an artifact from before token accounting
    assert ledger.restore(2, {}) is False

    totals = TokenUsage.from_dict(saved).as_dict()
    agent = TokenUsage(api_calls=2, api_calls_without_usage=1, prompt_tokens=10).as_dict()
    assert ledger.phase_dict(4) == {**totals, "agents": {"audit[/a.sh]": agent}}
    assert ledger.summary() == {"phases": {"4": {**totals, "restored": True}}, "total": totals}
