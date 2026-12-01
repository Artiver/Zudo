"""Core building blocks shared by every pipeline phase."""

from .client import create_client
from .runner import BaseAgent
from .state import CollectionState, write_manifest
from .tools import SudoCollectionTools, parse_arguments, tools_by_name
from .utils import extract_findings, extract_json_array, extract_json_objects, extract_json_paths

__all__ = [
    "BaseAgent",
    "CollectionState",
    "SudoCollectionTools",
    "create_client",
    "extract_findings",
    "extract_json_array",
    "extract_json_objects",
    "extract_json_paths",
    "parse_arguments",
    "tools_by_name",
    "write_manifest",
]
