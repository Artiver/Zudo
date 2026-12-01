from __future__ import annotations

import asyncio
from collections.abc import Sequence

import pytest

from zudo.pipeline.phase import AUDIT_ONLY_PHASE, PHASE_COUNT, completion_status, run_batched


def test_phase_constants() -> None:
    assert PHASE_COUNT == 5
    assert AUDIT_ONLY_PHASE == 4


def test_completion_status() -> None:
    assert completion_status(final=False, failed=0) == "（未全部完成）"
    assert completion_status(final=True, failed=0) == "（全部完成）"
    assert completion_status(final=True, failed=2) == "（存在失败 Agent）"


def test_run_batched_batches_reports_failures_and_flushes_after_each_batch() -> None:
    calls: list[int] = []
    failures: list[tuple[int, str]] = []
    flushes: list[tuple[list[int], bool, int]] = []

    async def run_one(item: int) -> None:
        calls.append(item)
        if item == 3:
            raise RuntimeError("boom")

    async def scenario() -> int:
        return await run_batched(
            [1, 2, 3, 4, 5],
            run_one,
            batch_size=2,
            on_failure=lambda item, exc: failures.append((item, str(exc))),
            after_batch=lambda batch, is_final, failed: flushes.append((list(batch), is_final, failed)),
        )

    assert asyncio.run(scenario()) == 1
    assert calls == [1, 2, 3, 4, 5]
    assert failures == [(3, "boom")]
    # Batches of two, the last one short; the failed count is cumulative and only the last batch is final.
    assert flushes == [([1, 2], False, 0), ([3, 4], False, 1), ([5], True, 1)]


def test_run_batched_limits_concurrency_to_batch_size() -> None:
    running = 0
    peak = 0

    async def run_one(_: int) -> None:
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0)
        running -= 1

    flushes: list[Sequence[int]] = []
    asyncio.run(
        run_batched(
            list(range(7)),
            run_one,
            batch_size=3,
            on_failure=lambda *_: None,
            after_batch=lambda batch, *_: flushes.append(list(batch)),
        )
    )
    assert peak == 3
    assert [len(batch) for batch in flushes] == [3, 3, 1]


def test_run_batched_with_no_items_flushes_nothing() -> None:
    flushes: list[int] = []
    result = asyncio.run(
        run_batched(
            [], lambda _: None, batch_size=4, on_failure=lambda *_: None, after_batch=lambda *_: flushes.append(1)
        )
    )
    assert result == 0
    assert flushes == []


@pytest.mark.parametrize("batch_size", [0, -1])
def test_run_batched_treats_non_positive_batch_size_as_one(batch_size: int) -> None:
    sizes: list[int] = []
    asyncio.run(
        run_batched(
            [1, 2],
            lambda _: asyncio.sleep(0),
            batch_size=batch_size,
            on_failure=lambda *_: None,
            after_batch=lambda batch, *_: sizes.append(len(batch)),
        )
    )
    assert sizes == [1, 1]
