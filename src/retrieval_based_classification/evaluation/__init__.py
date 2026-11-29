"""Evaluation: the metrics engine (``metrics``) and a notebook-friendly API on top of it
(retrieval, reranking, alpha sweeps, comparisons; same result folders as all earlier runs).
``setup`` is re-exported from ``training.runtime`` for RunPod notebooks (GPU, volume, HF token and cache checks)."""

from ..training.runtime import setup
from .api import (
    Paths,
    RerankResult,
    RetrievalResult,
    alpha_sweep,
    compare_runs,
    embedder,
    ensure_index,
    prepare_data,
    reranking,
    retrieval,
    retrieval_run_table,
)

__all__ = [
    "Paths",
    "RerankResult",
    "RetrievalResult",
    "alpha_sweep",
    "compare_runs",
    "embedder",
    "ensure_index",
    "prepare_data",
    "reranking",
    "retrieval",
    "retrieval_run_table",
    "setup",
]
