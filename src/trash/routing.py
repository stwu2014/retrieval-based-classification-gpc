"""Routed retrieval: steer leaf search toward chosen top-level (L1) branches.

Two sources of routing:

- ``oracle``: every title searches only its gold L1. The upper bound of a two-stage lookup
  (predict the L1, then search inside it).
- ``router``: the L1 probabilities saved by ``eval-router`` (``router_probs.npz``; several
  runs are averaged). Applied either

  - **hard** (``top_m``): categories in the router's top ``m`` L1s are ranked first, the
    rest follow; or
  - **soft** (``lam``): every category is scored ``cos + lam * log p(its L1)``, so an unsure
    router barely changes the ranking and a confident one pulls its L1 up. ``lam = 0`` is
    flat search; a large ``lam`` approaches a hard top-1 filter.

No per-L1 index is needed: the whole taxonomy is ~5.6k vectors, so they're loaded once
from the existing LanceDB table and scored in memory. Lists stay ``k`` deep, and the
saved scores are raw cosines (not the routing bonus).

Title vectors are cached like ``eval-parents`` (``artifacts/embeddings/<encoder>/``), so
re-runs don't re-embed. Results are written in ``eval-retrieval``'s format to
``artifacts/eval/<table>[-en]-route-<...>/<dataset>/`` for ``eval-compare``.

Tuning ``lam`` / ``m`` on the test set itself is optimistic; keep the grid small, or pick
on one ``--limit`` sample and confirm on another seed.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from .paths import EMBEDDINGS_DIR, LANCEDB_DIR
from .taxonomy import SEP
from .taxonomy_index import IndexConfig

ROUTINGS = ("oracle", "router", "two-stage")  # two-stage lives in twostage.py (LanceDB)
CHUNK = 1024  # titles scored per matrix product
EPS = 1e-4  # floor on router probabilities before the log (kNN gives many exact zeros)

Search = Callable[[list[str], int, list[int], list[int]], list[list[dict]]]


def routed_order(sims: np.ndarray, allowed: np.ndarray, k: int) -> np.ndarray:
    """Column indices of the top ``k`` per row: allowed columns first, each part by
    similarity. ``sims`` and ``allowed`` are (titles, categories)."""
    return top_k(sims + 4.0 * allowed, k)  # cosines are in [-1, 1], so any allowed beats any other


def top_k(key: np.ndarray, k: int) -> np.ndarray:
    """Column indices of the ``k`` largest ``key`` values per row, best first."""
    k = min(k, key.shape[1])
    top = np.argpartition(-key, k - 1, axis=1)[:, :k]
    order = np.take_along_axis(key, top, axis=1).argsort(axis=1, kind="stable")[:, ::-1]
    return np.take_along_axis(top, order, axis=1)


def soft_key(sims: np.ndarray, col_probs: np.ndarray, lam: float) -> np.ndarray:
    """``cos + lam * log p``; ``col_probs`` is each title's router probability for each
    category's L1, (titles, categories)."""
    return sims + lam * np.log(np.maximum(col_probs, EPS))


def _routed_search(
    index: IndexConfig,
    db_dir: str | Path,
    encoder,
    cache_dir: Path | None,
    cache_tag: str,
    route: Callable[[np.ndarray, np.ndarray, list[int], list[int], np.ndarray, int], np.ndarray],
) -> Search:
    """Shared loop: embed titles, score all categories in chunks, let ``route`` pick the
    columns. ``route(sims, col_l1, gold_ids, row_ids, chunk_slice_start, k)``."""
    from .parents import _LazyEncoder, embed_titles, load_index_vectors

    ids, paths, vectors = load_index_vectors(index, db_dir)
    col_l1 = np.array([p.split(SEP)[0] for p in paths])
    known = set(ids.tolist())
    encoder = encoder or _LazyEncoder(index.encoder)

    def search(queries: list[str], k: int, gold_ids: list[int], row_ids: list[int] | None = None) -> list[list[dict]]:
        missing = [g for g in gold_ids if g not in known]
        if missing:
            raise ValueError(f"{len(missing)} gold IDs not in table {index.table!r}, e.g. {missing[0]}")
        q = embed_titles(queries, index, encoder, cache_dir, tag=cache_tag)
        out: list[list[dict]] = []
        for s in range(0, len(queries), CHUNK):
            sims = q[s : s + CHUNK] @ vectors.T
            cols = route(sims, col_l1, gold_ids[s : s + CHUNK], (row_ids or [])[s : s + CHUNK], s, k)
            for r, row in enumerate(cols):
                out.append([{"id": int(ids[c]), "path": paths[c], "_distance": float(1 - sims[r, c])} for c in row])
        return out

    search.l1_of_id = dict(zip(ids.tolist(), col_l1.tolist()))  # for the oracle
    return search


def oracle_search(
    index: IndexConfig,
    db_dir: str | Path = LANCEDB_DIR,
    encoder=None,
    cache_dir: Path | None = EMBEDDINGS_DIR,
    cache_tag: str = "",
) -> Search:
    """A ``search`` for ``evaluate`` that only searches each title's gold L1."""
    l1_of_id: dict[int, str] = {}

    def route(sims, col_l1, gold_ids, row_ids, start, k):
        gold_l1 = np.array([l1_of_id[g] for g in gold_ids])
        return routed_order(sims, col_l1[None, :] == gold_l1[:, None], k)

    search = _routed_search(index, db_dir, encoder, cache_dir, cache_tag, route)
    l1_of_id.update(search.l1_of_id)
    return search


def router_search(
    index: IndexConfig,
    router_probs: Sequence[tuple[np.ndarray, list[str], np.ndarray]],
    lam: float | None = None,
    top_m: int | None = None,
    db_dir: str | Path = LANCEDB_DIR,
    encoder=None,
    cache_dir: Path | None = EMBEDDINGS_DIR,
    cache_tag: str = "",
) -> Search:
    """A ``search`` steered by saved router probabilities (``load_router_probs`` output;
    several are averaged). Give exactly one of ``lam`` (soft) or ``top_m`` (hard)."""
    if (lam is None) == (top_m is None):
        raise ValueError("give exactly one of lam (soft routing) or top_m (hard routing)")
    if (lam is not None and lam < 0) or (top_m is not None and top_m < 1):
        raise ValueError("lam must be >= 0 and top_m >= 1")
    if not router_probs:
        raise ValueError("no router probabilities given")
    l1s = router_probs[0][1]
    if any(r[1] != l1s for r in router_probs):
        raise ValueError("router runs disagree on the L1 list")
    row_pos = {int(r): i for i, r in enumerate(router_probs[0][0])}
    for ids_, _, _ in router_probs[1:]:
        if [int(r) for r in ids_] != list(row_pos):
            raise ValueError("router runs cover different rows; re-run them on the same dataset/limit")
    probs = np.mean([r[2] for r in router_probs], axis=0)
    l1_pos = {name: j for j, name in enumerate(l1s)}

    def route(sims, col_l1, gold_ids, row_ids, start, k):
        if not row_ids:
            raise ValueError("router routing needs row IDs (evaluate passes them)")
        absent = [r for r in row_ids if r not in row_pos]
        if absent:
            raise ValueError(f"{len(absent)} rows have no router probabilities (e.g. row {absent[0]}); "
                             "run eval-router on the full dataset (no --limit)")
        p = probs[[row_pos[r] for r in row_ids]]  # (titles, L1s)
        col_j = np.array([l1_pos.get(name, -1) for name in col_l1])
        if (col_j < 0).any():
            raise ValueError(f"index has L1s the router doesn't know, e.g. {col_l1[col_j < 0][0]!r}")
        if top_m is not None:
            allowed_j = np.argsort(-p, axis=1, kind="stable")[:, :top_m]
            allowed = (col_j[None, :, None] == allowed_j[:, None, :]).any(axis=2)
            return routed_order(sims, allowed, k)
        return top_k(soft_key(sims, p[:, col_j], lam), k)

    return _routed_search(index, db_dir, encoder, cache_dir, cache_tag, route)
