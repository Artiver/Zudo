"""Token accounting: the usage blocks of the API responses, summed per agent conversation, per phase and per run."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from openai.types.completion_usage import CompletionUsage


@dataclass
class TokenUsage:
    """Token totals of one agent conversation, one phase or the whole run.

    ``cached_tokens`` is the part of ``prompt_tokens`` served from the prompt
    cache and ``reasoning_tokens`` the part of ``completion_tokens`` spent on
    reasoning; both are 0 when the API does not report them. A response
    without a usage block is only counted in ``api_calls_without_usage``: its
    tokens are unknown, so the totals are then a lower bound.
    """

    api_calls: int = 0
    api_calls_without_usage: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0

    def add(self, usage: CompletionUsage | None) -> None:
        """Add the usage block of one API response (``None`` when the response carried none)."""
        self.api_calls += 1
        if usage is None:
            self.api_calls_without_usage += 1
            return
        self.prompt_tokens += usage.prompt_tokens
        self.completion_tokens += usage.completion_tokens
        self.total_tokens += usage.total_tokens
        self.cached_tokens += _detail(usage, "prompt_tokens_details", "cached_tokens")
        self.reasoning_tokens += _detail(usage, "completion_tokens_details", "reasoning_tokens")

    def __iadd__(self, other: TokenUsage) -> TokenUsage:
        for spec in fields(self):
            setattr(self, spec.name, getattr(self, spec.name) + getattr(other, spec.name))
        return self

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TokenUsage:
        """Build from the ``usage`` object of a saved agent{n}.json; missing fields count as 0."""
        return cls(**{spec.name: int(data.get(spec.name) or 0) for spec in fields(cls)})

    def as_dict(self) -> dict[str, int]:
        return {spec.name: getattr(self, spec.name) for spec in fields(self)}


def _detail(usage: Any, group: str, name: str) -> int:
    """A token count from one of the optional detail groups of a usage block (0 when the group is absent)."""
    return int(getattr(getattr(usage, group, None), name, 0) or 0)


class UsageLedger:
    """Token usage of one run, per LLM phase and per agent; kept in ``CollectionState``."""

    def __init__(self) -> None:
        self.phases: dict[int, TokenUsage] = {}
        self.agents: dict[tuple[int, str], TokenUsage] = {}
        self.restored: set[int] = set()  # phases whose numbers come from a previous run's agent{n}.json

    def record(self, phase: int, agent: str, usage: CompletionUsage | None) -> None:
        """Record the usage block of one API response made by ``agent`` in phase ``phase``."""
        self.phases.setdefault(phase, TokenUsage()).add(usage)
        self.agents.setdefault((phase, agent), TokenUsage()).add(usage)

    def restore(self, phase: int, saved: dict[str, Any] | None) -> bool:
        """Load the usage of a skipped phase from its saved agent{n}.json (resume with ``-s``).

        Returns ``False`` when ``saved`` carries no usage (an artifact from
        before token accounting) or the phase was already recorded in this
        run, so a phase is never counted twice.
        """
        if not saved or phase in self.phases:
            return False
        self.phases[phase] = TokenUsage.from_dict(saved)
        for agent, entry in (saved.get("agents") or {}).items():
            self.agents[(phase, str(agent))] = TokenUsage.from_dict(entry)
        self.restored.add(phase)
        return True

    def phase_dict(self, phase: int) -> dict[str, Any]:
        """The ``usage`` object of agent{n}.json and the phase reports: the phase totals plus the per-agent detail."""
        agents = {agent: usage.as_dict() for (owner, agent), usage in sorted(self.agents.items()) if owner == phase}
        return {**self.phases.get(phase, TokenUsage()).as_dict(), "agents": agents}

    def summary(self) -> dict[str, Any]:
        """The ``usage`` object written to manifest.json: per-phase totals and the run total."""
        phases = {
            str(p): {**usage.as_dict(), "restored": p in self.restored} for p, usage in sorted(self.phases.items())
        }
        total = TokenUsage()
        for usage in self.phases.values():
            total += usage
        return {"phases": phases, "total": total.as_dict()}
