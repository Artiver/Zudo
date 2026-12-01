"""Multi-agent sudoers collection package.

Phases:
  1. discovery         — deterministic (no LLM): parse include directives and
                         download every sudoers config
  2. analyze agents   — one per sudoers file, extract referenced script paths
  3. download         — stage and download every target via one scp call
  4. audit agents     — one per downloaded sudoers file, flag privilege escalation risks
"""

from ..config import AgentConfig
from .core import CollectionState
from .phases import PipelineContext
from .pipeline import SudoCollectionPipeline, run_sudo_collection

__all__ = [
    "AgentConfig",
    "CollectionState",
    "PipelineContext",
    "SudoCollectionPipeline",
    "run_sudo_collection",
]
