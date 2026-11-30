"""Hard-negative generation for contrastive training. See ``generate`` for the pipeline."""

from .generate import NEGATIVES_CONFIG, NEGATIVES_DIR, NegativesConfig, load_rows, run
from .openai_client import LabelResult, OpenAINegativesClient
from .prompt import (
    OUTPUT_SCHEMA,
    TAXONOMY_TREE,
    build_system_prompt,
    build_user_message,
    load_taxonomy_tree,
)
from .validate import TaxonomyLookup, validate_negatives

__all__ = [
    "NEGATIVES_CONFIG",
    "NEGATIVES_DIR",
    "OUTPUT_SCHEMA",
    "TAXONOMY_TREE",
    "LabelResult",
    "NegativesConfig",
    "OpenAINegativesClient",
    "TaxonomyLookup",
    "build_system_prompt",
    "build_user_message",
    "load_rows",
    "load_taxonomy_tree",
    "run",
    "validate_negatives",
]
