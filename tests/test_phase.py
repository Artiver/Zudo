from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from zudo.config import AgentConfig
from zudo.llm.usage import TokenUsage
from zudo.pipeline.context import CollectionState, PipelineContext
from zudo.pipeline.phase import (
    AUDIT_ONLY_PHASE,
    LLM_PHASES,
    PHASE_COUNT,
    completion_status,
    run_batched,
)
from zudo.pipeline.phases import AnalyzePhase, AuditPhase, DiscoveryPhase, JudgePhase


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


def _context(tmp_path: Path, start_phase: int) -> PipelineContext:
    return PipelineContext(
        ssh=None,
        config=AgentConfig(api_key="k"),
        state=CollectionState(output_dir=tmp_path),
        tools=None,  # type: ignore[arg-type]
        agent_semaphore=asyncio.Semaphore(1),
        prompts={},
        start_phase=start_phase,
    )


def test_llm_phases_cover_exactly_the_agent_phases() -> None:
    # The CLI names the phases of the token summary with it; an agent phase missing there would log as a bare number.
    assert sorted(LLM_PHASES) == sorted(phase.phase_id for phase in (AnalyzePhase, AuditPhase, JudgePhase))


def test_agent_phase_flush_progress_writes_the_token_usage_into_every_artifact(tmp_path: Path, usage_block) -> None:
    ctx = _context(tmp_path, start_phase=5)
    ctx.state.usage.record(5, "judge[/a.sh]", usage_block(10, 2))
    phase = JudgePhase(ctx, None)  # type: ignore[arg-type]

    phase.flush_progress("judge_report.json", {"files_judged": ["/a.sh"]}, "body", "1/1 done")

    totals = TokenUsage(api_calls=1, prompt_tokens=10, completion_tokens=2, total_tokens=12).as_dict()
    usage = {**totals, "agents": {"judge[/a.sh]": totals}}
    report = json.loads((tmp_path / "judge_report.json").read_text(encoding="utf-8"))
    assert report["usage"] == usage and report["progress"] == "1/1 done"
    assert json.loads((tmp_path / "agent5.json").read_text(encoding="utf-8"))["usage"] == usage


def test_agent_phase_flush_progress_without_a_report_writes_only_the_phase_artifacts(tmp_path: Path) -> None:
    phase = AnalyzePhase(_context(tmp_path, start_phase=2), None)  # type: ignore[arg-type]

    phase.flush_progress(None, {"escalations": []}, "body", "0/1 文件已分析（未全部完成）")

    assert sorted(path.name for path in tmp_path.iterdir()) == ["agent2.json", "agent2.md"]


def test_deterministic_phases_add_no_fields_to_their_artifacts(tmp_path: Path) -> None:
    assert DiscoveryPhase(_context(tmp_path, start_phase=1)).extra_fields() == {}
