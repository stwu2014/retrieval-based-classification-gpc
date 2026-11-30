"""Oracle top-level (L1) routing: the upper bound of a two-stage lookup.

Every title searches its **gold** L1 branch first: categories in that branch are ranked by
cosine similarity, then the rest follow (so lists stay ``k`` deep and recall@k stays
comparable with flat search). A perfect L1 classifier followed by a search inside its
branch can't beat this, so the gap to flat search is the most any L1 router can add.

No per-L1 index is needed: the whole taxonomy is ~5.6k vectors, loaded once from the
encoder's LanceDB table and scored with one matrix product per chunk of titles. Results are
written by ``evaluate`` like any retrieval run, to ``<table>[-en][-desc]-route-oracle-L1``,
with ``"routing": {"method": "oracle", "level": 1, "index_table": ...}`` in ``metrics.json``
(the same names as the retired ``eval-route`` runs, so old and new compare directly).

Ported from the retired ``src/trash/routing.py`` (whose router-steered and two-stage modes
stay retired: they didn't raise recall; see the README).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from ..index.tables import IndexConfig
from ..index.vectors import LazyEncoder, load_index_vectors
from ..paths import LANCEDB_DIR
from ..taxonomy import SEP

ROUTINGS = ("oracle",)
ORACLE_SUFFIX = "-route-oracle-L1"
CHUNK = 1024  # titles scored per matrix product

Search = Callable[[list[str], int, list[int], list[int]], list[list[dict]]]


def top_k(key: np.ndarray, k: int) -> np.ndarray:
    """Column indices of the ``k`` largest ``key`` values per row, best first."""
    k = min(k, key.shape[1])
    top = np.argpartition(-key, k - 1, axis=1)[:, :k]
    order = np.take_along_axis(key, top, axis=1).argsort(axis=1, kind="stable")[:, ::-1]
    return np.take_along_axis(top, order, axis=1)


def routed_order(sims: np.ndarray, allowed: np.ndarray, k: int) -> np.ndarray:
    """Column indices of the top ``k`` per row: allowed columns first, each part by
    similarity. ``sims`` and ``allowed`` are (titles, categories)."""
    return top_k(sims + 4.0 * allowed, k)  # cosines are in [-1, 1], so any allowed beats any other


def oracle_search(index: IndexConfig, db_dir: str | Path = LANCEDB_DIR, encoder=None) -> Search:
    """A ``search`` for ``evaluation.metrics.evaluate`` that ranks each title's gold L1 branch
    first. ``encoder``: a loaded encoder to reuse (else the model loads on first use)."""
    ids, paths, vectors = load_index_vectors(index, db_dir)
    col_l1 = np.array([p.split(SEP)[0] for p in paths])
    l1_of_id = dict(zip(ids.tolist(), col_l1.tolist()))
    encoder = encoder or LazyEncoder(index.encoder)

    def search(queries: list[str], k: int, gold_ids: list[int], row_ids: list[int] | None = None) -> list[list[dict]]:
        missing = [g for g in gold_ids if g not in l1_of_id]
        if missing:
            raise ValueError(f"{len(missing)} gold IDs not in table {index.table!r}, e.g. {missing[0]}")
        q = np.asarray(encoder.encode(list(queries), kind="query"), dtype=np.float32)
        out: list[list[dict]] = []
        for s in range(0, len(queries), CHUNK):
            sims = q[s : s + CHUNK] @ vectors.T
            gold_l1 = np.array([l1_of_id[g] for g in gold_ids[s : s + CHUNK]])
            cols = routed_order(sims, col_l1[None, :] == gold_l1[:, None], k)
            for r, row in enumerate(cols):
                out.append([{"id": int(ids[c]), "path": paths[c], "_distance": float(1 - sims[r, c])} for c in row])
        return out

    return search
