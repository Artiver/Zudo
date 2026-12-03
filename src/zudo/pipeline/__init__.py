"""The pipeline: deterministic discovery and download around the LLM-driven analyze, audit and judge phases."""

from .context import CollectionState, PipelineContext
from .orchestrator import SudoCollectionPipeline, run_sudo_collection
from .phase import AUDIT_ONLY_PHASE, LLM_PHASES, PHASE_COUNT

__all__ = [
    "AUDIT_ONLY_PHASE",
    "LLM_PHASES",
    "PHASE_COUNT",
    "CollectionState",
    "PipelineContext",
    "SudoCollectionPipeline",
    "run_sudo_collection",
]
