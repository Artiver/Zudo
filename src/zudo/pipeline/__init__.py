"""The pipeline: deterministic discovery, analysis and download followed by LLM-driven audit and judge."""

from .context import CollectionState, PipelineContext
from .orchestrator import SudoCollectionPipeline, run_sudo_collection
from .phase import AUDIT_ONLY_PHASE, PHASE_COUNT

__all__ = [
    "AUDIT_ONLY_PHASE",
    "PHASE_COUNT",
    "CollectionState",
    "PipelineContext",
    "SudoCollectionPipeline",
    "run_sudo_collection",
]
