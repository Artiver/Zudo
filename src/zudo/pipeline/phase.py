"""The Phase base classes and the batched fan-out helper shared by the LLM-driven phases."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Iterable, Sequence
from itertools import batched
from pathlib import Path
from typing import Any

from loguru import logger

from ..llm import AgentRunner, extract_json_objects, tools_by_name
from ..llm.tools import truncate
from ..reporting import save_phase_result, save_report
from .context import PipelineContext

PHASE_COUNT = 5
# ``-s 4`` runs the audit phase only, fully locally (no SSH connection).
AUDIT_ONLY_PHASE = 4
# The LLM-driven phases by number; the deterministic phases 1 and 3 make no API calls.
LLM_PHASES = {2: "Analyze", 4: "Audit", 5: "Judge"}

# A file handed to an agent: its remote path and its local copy.
Target = tuple[str, Path]
# Longest script text embedded in a prompt; an agent reads the rest with read_local_file.
MAX_EMBEDDED_CONTENT = 60_000


class Phase(ABC):
    """One pipeline phase: run its work, produce (agent{n}.json data, agent{n}.md body)."""

    phase_id: int
    title: str

    def __init__(self, ctx: PipelineContext):
        self.ctx = ctx

    @property
    def tag(self) -> str:
        """Log prefix identifying the phase."""
        return f"[AGENT] [{self.title}]"

    @property
    def output_dir(self) -> Path:
        return self.ctx.output_dir

    def script_context(self, path: str) -> tuple[str, str]:
        """``(rules, metadata)`` prompt context for a sudoers-referenced file.

        The rules are the phase-2 escalation items referencing the file, each
        with its escalation path and sudo command.
        """
        ctx = self.ctx
        rules = "\n".join(
            f"- `{item.get('rule') or '（规则文本缺失）'}`\n"
            f"  提权路径：{item.get('escalation_path') or '?'}；执行命令：`{item.get('command') or '?'}`"
            for item in ctx.script_escalations.get(path, [])
        )
        metadata = ctx.script_metadata.get(path, "（未采集到该文件的元数据）")
        return rules or "（未找到引用该文件的 sudoers 规则）", metadata

    def collect_downloads(self) -> None:
        """Register the files agents fetched with ``download_file`` so far.

        Each new file joins ``ctx.downloaded`` and the manifest's file list,
        like the files of the phase-3 batch download.
        """
        ctx = self.ctx
        for remote, local in ctx.tools.downloaded.items():
            if remote not in ctx.downloaded:
                ctx.downloaded[remote] = local
                ctx.state.add_file(remote, local)

    @abstractmethod
    async def execute(self) -> tuple[dict[str, Any], str] | None:
        """Run the phase; return (agent{n}.json data, agent{n}.md body), or ``None`` to skip saving."""

    def extra_fields(self) -> dict[str, Any]:
        """Top-level fields this phase adds to every artifact it writes (none for the deterministic phases)."""
        return {}

    async def run(self) -> Path | None:
        """Execute the phase and persist its agent{n}.json / agent{n}.md artifacts."""
        result = await self.execute()
        if result is None:
            return None
        data, md_body = result
        data = {**data, **self.extra_fields()}
        return save_phase_result(self.output_dir, self.phase_id, self.title, data, md_body, self.ctx.config.model)

    def flush_progress(self, report_name: str | None, data: dict[str, Any], md_body: str, progress: str) -> None:
        """Persist partial results: agent{n}.json / agent{n}.md, plus the report JSON named ``report_name``.

        Called after every batch so the on-disk artifacts always reflect all
        completed agents, even if a later batch crashes the phase. A phase
        without a report file of its own passes ``None``.
        """
        data = {**data, **self.extra_fields()}
        if report_name is not None:
            save_report(self.output_dir, report_name, self.ctx.config.model, data, self.ctx.state.errors, progress)
        save_phase_result(self.output_dir, self.phase_id, self.title, data, md_body, self.ctx.config.model)
        logger.info(f"{self.tag} progress flushed — {progress}")


class AgentPhase(Phase):
    """A phase driven by LLM agents: adds prompt rendering and the shared agent-run step."""

    def __init__(self, ctx: PipelineContext, agent: AgentRunner):
        super().__init__(ctx)
        self.agent = agent

    def extra_fields(self) -> dict[str, Any]:
        """The phase's token usage so far, as recorded in the run's ledger."""
        return {"usage": self.ctx.state.usage.phase_dict(self.phase_id)}

    async def ask_agent(
        self,
        prompt_name: str,
        *,
        agent_name: str,
        allowed_tools: Iterable[str],
        **template_vars: Any,
    ) -> list[dict[str, Any]]:
        """Render the named prompt, run one agent on it and return the JSON objects from its reply."""
        system_prompt, user_template = self.ctx.prompts[prompt_name]
        usage = self.ctx.state.usage
        async with self.ctx.agent_semaphore:
            reply = await self.agent.run(
                agent_name=agent_name,
                system_prompt=system_prompt,
                user_prompt=user_template.format(**template_vars),
                allowed_tools=tools_by_name(allowed_tools),
                on_usage=lambda response_usage: usage.record(self.phase_id, agent_name, response_usage),
            )
        return extract_json_objects(reply)


def completion_status(*, final: bool, failed: int) -> str:
    if not final:
        return "（未全部完成）"
    return "（存在失败 Agent）" if failed else "（全部完成）"


def read_truncated(local_path: Path, limit: int = MAX_EMBEDDED_CONTENT) -> str:
    """The script text to embed in a prompt, truncated to ``limit`` characters."""
    return truncate(local_path.read_text(encoding="utf-8", errors="replace"), limit)


async def run_batched[T](
    items: Sequence[T],
    run_one: Callable[[T], Awaitable[None]],
    *,
    batch_size: int,
    on_failure: Callable[[T, BaseException], None],
    after_batch: Callable[[Sequence[T], bool, int], None],
) -> int:
    """Run ``run_one`` over ``items`` in batches of at most ``batch_size`` concurrent calls.

    A failing item is reported through ``on_failure`` and does not abort its
    batch. After every batch ``after_batch(batch, is_final, failed_so_far)`` is
    called so partial results can be persisted before the next batch starts.
    Returns the number of failed items.
    """
    batches = list(batched(items, max(1, batch_size), strict=False))
    failed = 0
    for index, batch in enumerate(batches):
        results = await asyncio.gather(*(run_one(item) for item in batch), return_exceptions=True)
        for item, result in zip(batch, results, strict=False):
            if isinstance(result, BaseException):
                failed += 1
                on_failure(item, result)
        after_batch(batch, index == len(batches) - 1, failed)
    return failed
