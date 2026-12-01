"""Configuration package: settings from the environment and agent prompts from YAML."""

from __future__ import annotations

from pathlib import Path

import yaml

from .settings import AgentConfig

PROMPTS_FILE = Path(__file__).parent / "prompts" / "sudo_collection.yaml"

PHASE_PROMPTS = {
    "audit_script": ("audit_script_system", "audit_script_user"),
    "judge": ("judge_system", "judge_user"),
}

__all__ = ["AgentConfig", "load_prompts"]


def load_prompts() -> dict[str, tuple[str, str]]:
    """Load the (system, user) prompt pairs for each agent phase from the YAML prompt file."""
    data = yaml.safe_load(PROMPTS_FILE.read_text(encoding="utf-8"))
    return {
        name: (data[system_key].strip(), data[user_key].strip())
        for name, (system_key, user_key) in PHASE_PROMPTS.items()
    }
