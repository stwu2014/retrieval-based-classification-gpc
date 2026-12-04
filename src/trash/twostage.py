"""Two-stage retrieval through LanceDB: route each title to a few top-level (L1) branches,
then search categories only inside them.

Setup (``rbc index-router``), per encoder config:

- the category table gets an ``l1`` column (added in place if missing; no re-embedding);
- a **router table** ``<table>[-en]-train-titles`` holds every Shopify-train title's query
  vector with its gold category and L1 (English titles with ``--translated``; vectors come
  from the eval cache, so titles already embedded by ``eval-router`` aren't re-embedded).

Search, per title, with the fine-tuned model's one query vector:

1. **Router**: the ``neighbors`` nearest train titles in the router table vote for their
   L1, weighted by ``softmax(cosine / temperature)``: a probability per L1.
2. **Pick L1s**: the most likely L1, plus the next ones with probability >= ``min_prob``,
   up to ``top_m``. If the top probability is below ``flat_below``, the title falls back
   to a flat (unfiltered) search.
3. **Leaf search**: one filtered search per picked L1 (``where l1 = ...``).
4. **Fill ``k`` slots**:

   - ``split``: each picked L1 gets ``min_slots`` plus a share of the rest proportional to
     its probability; slots an L1 can't fill (a small branch) go to the best leftovers.
     The list is then ordered by cosine.
   - ``merge``: all hits of the picked L1s ranked by ``cos + lam * log p(L1)`` (``lam = 0``:
     by cosine). With ``min_prob = 0`` and no fallback this is the same ranking as
     in-memory ``eval-route --routing router --top-m <top_m>`` with the knn router.

   If the picked L1s hold fewer than ``k`` categories, the list is padded from the other
   L1s so it stays ``k`` deep.

Queries are batched: one router call per chunk of titles and one filtered call per L1, so
the timings are throughput per title, not single-request latency.

The gold labels are used only for the diagnostics (how often the gold L1 was searched),
never for routing.
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa

from .evaluate import load_eval_set
from .paths import DATA_PROCESSED, EMBEDDINGS_DIR, LANCEDB_DIR
from .taxonomy import iter_tree, parse_taxonomy
from .taxonomy_index import (
    GPC_TAXONOMY,
    IndexConfig,
    ensure_l1_column,
    existing_tables,
    sql_in,
)

POLICIES = ("split", "merge")
CHUNK = 256  # titles per batched LanceDB query
EPS = 1e-4  # floor on router probabilities before the log (merge)


def router_table_name(index: IndexConfig, translated: bool) -> str:
    return f"{index.table}{'-en' if translated else ''}-train-titles"


# --- Setup ------------------------------------------------------------------------------


def build_router_table(
    index: IndexConfig,
    translations: dict[str, tuple[str, str]] | None = None,
    taxonomy: str | Path = GPC_TAXONOMY,
    db_dir: str | Path = LANCEDB_DIR,
    processed_dir: Path = DATA_PROCESSED,
    encoder=None,
    cache_dir: Path | None = EMBEDDINGS_DIR,
    overwrite: bool = False,
) -> dict:
    """Add ``l1`` to the category table if missing and write the router table (see the
    module docstring). Returns a summary."""
    import lancedb

    from .parents import _LazyEncoder, embed_titles

    added_l1 = ensure_l1_column(index, db_dir)
    name = router_table_name(index, translations is not None)
    db = lancedb.connect(str(db_dir))
    if not overwrite and name in existing_tables(db):
        raise FileExistsError(f"table {name!r} already exists in {db_dir}; pass --overwrite to rebuild")

    l1_of_id = {c.id: c.path[0] for c in iter_tree(parse_taxonomy(taxonomy))}
    df = load_eval_set("shopify_train", processed_dir)
    df = df.filter(df["gpc_id"].is_in(list(l1_of_id)))
    titles = df["title"].to_list()
    queries = [translations[t][1] if translations and t in translations else t for t in titles]
    uniq = sorted(set(queries))
    pos = {t: i for i, t in enumerate(uniq)}
    vectors = embed_titles(uniq, index, encoder or _LazyEncoder(index.encoder), cache_dir,
                           tag="-en" if translations is not None else "")[[pos[t] for t in queries]]
    ids = df["gpc_id"].to_list()
    data = pa.table({
        "row_id": pa.array(df["row_id"].to_list(), pa.int64()),
        "title": pa.array(titles, pa.string()),
        "query": pa.array(queries, pa.string()),
        "gpc_id": pa.array(ids, pa.int64()),
        "l1": pa.array([l1_of_id[g] for g in ids], pa.string()),
        "encoder": pa.array([index.encoder.name] * len(ids), pa.string()),
        "vector": pa.FixedSizeListArray.from_arrays(pa.array(vectors.astype(np.float32).ravel(), pa.float32()),
                                                    vectors.shape[1]),
    })
    Path(db_dir).mkdir(parents=True, exist_ok=True)
    db.create_table(name, data=data, mode="overwrite" if overwrite else "create")
    return {"router_table": name, "rows": len(ids), "unique_titles": len(uniq), "category_table": index.table,
            "l1_column_added": added_l1, "l1_counts": dict(Counter(data["l1"].to_pylist()).most_common())}


# --- Policy -----------------------------------------------------------------------------


@dataclass(frozen=True)
class TwoStagePolicy:
    top_m: int = 3
    min_prob: float = 0.05
    min_slots: int = 2
    flat_below: float = 0.0  # 0 = never fall back
    fill: str = "split"
    lam: float = 0.0  # merge only
    neighbors: int = 20
    temperature: float = 0.05

    def __post_init__(self):
        if self.fill not in POLICIES:
            raise ValueError(f"fill must be one of {POLICIES}")
        if self.top_m < 1 or self.neighbors < 1 or self.min_slots < 0:
            raise ValueError("top_m and neighbors must be >= 1, min_slots >= 0")
        if not 0 <= self.min_prob <= 1 or not 0 <= self.flat_below <= 1 or self.temperature <= 0 or self.lam < 0:
            raise ValueError("min_prob and flat_below must be in [0, 1], temperature > 0, lam >= 0")

    @property
    def name(self) -> str:
        fill = f"merge{self.lam:g}" if self.fill == "merge" else "split"
        name = f"2stage-{fill}-m{self.top_m}-p{self.min_prob:g}"
        name += f"-s{self.min_slots}" if self.fill == "split" else ""
        name += f"-f{self.flat_below:g}" if self.flat_below else ""
        if (self.neighbors, self.temperature) != (20, 0.05):
            name += f"-knn{self.neighbors}-t{self.temperature:g}"
        return name


def vote(l1_idx: np.ndarray, sims: np.ndarray, n_l1: int, temperature: float) -> np.ndarray:
    """L1 probabilities from one title's neighbours (their L1 indices and cosines)."""
    p = np.zeros(n_l1, dtype=np.float64)
    if len(sims):
        w = np.exp((sims - sims.max()) / temperature)
        np.add.at(p, l1_idx, w / w.sum())
    return p


def choose_l1s(p: np.ndarray, policy: TwoStagePolicy) -> list[int] | None:
    """L1 indices to search, most likely first; None = fall back to a flat search."""
    order = np.argsort(-p, kind="stable")
    if p[order[0]] < policy.flat_below:
        return None
    return [int(order[0])] + [int(j) for j in order[1 : policy.top_m] if p[j] >= policy.min_prob]


def allocate_slots(p: np.ndarray, k: int, min_slots: int) -> list[int]:
    """Split ``k`` slots over L1s with probabilities ``p``: ``min_slots`` each (as far as
    ``k`` allows), the rest in proportion to ``p`` (largest remainder)."""
    m = len(p)
    if m == 1:
        return [k]
    base = min(min_slots, k // m)
    rest = k - base * m
    w = p / p.sum() if p.sum() > 0 else np.full(m, 1 / m)
    raw = w * rest
    extra = np.floor(raw).astype(int)
    for j in np.argsort(-(raw - extra), kind="stable")[: rest - extra.sum()]:
        extra[j] += 1
    return [int(base + e) for e in extra]


def fill_split(per_l1: list[list[dict]], slots: list[int], k: int) -> list[dict]:
    """Take each L1's allotted best hits, top up with the best leftovers, order by cosine."""
    taken = [h for hits, n in zip(per_l1, slots) for h in hits[:n]]
    left = sorted((h for hits, n in zip(per_l1, slots) for h in hits[n:]), key=lambda h: h["_distance"])
    taken += left[: k - len(taken)]
    return sorted(taken, key=lambda h: h["_distance"])[:k]


def fill_merge(per_l1: list[list[dict]], probs: list[float], lam: float, k: int) -> list[dict]:
    """All hits ranked by ``cos + lam * log p(L1)``."""
    scored = [(1 - h["_distance"] + lam * np.log(max(p, EPS)), h) for hits, p in zip(per_l1, probs) for h in hits]
    scored.sort(key=lambda x: -x[0])
    return [h for _, h in scored[:k]]


# --- Search -----------------------------------------------------------------------------


def two_stage_search(
    index: IndexConfig,
    policy: TwoStagePolicy,
    translated: bool,
    taxonomy: str | Path = GPC_TAXONOMY,
    db_dir: str | Path = LANCEDB_DIR,
    encoder=None,
    cache_dir: Path | None = EMBEDDINGS_DIR,
):
    """A ``search(queries, k, gold_ids, row_ids)`` for ``evaluate`` (see the module
    docstring). Its ``stats`` dict holds routing diagnostics and timings after a run."""
    import lancedb

    from .parents import _LazyEncoder, embed_titles

    db = lancedb.connect(str(db_dir))
    rname = router_table_name(index, translated)
    tables = existing_tables(db)
    if index.table not in tables:
        raise FileNotFoundError(f"no table {index.table!r} in {db_dir}; run `rbc index-taxonomy` with this config")
    if rname not in tables:
        flag = " --translated" if translated else ""
        raise FileNotFoundError(f"no router table {rname!r}; run `rbc index-router --config <config>{flag}`")
    cat_t, router_t = db.open_table(index.table), db.open_table(rname)
    if "l1" not in cat_t.schema.names:
        raise ValueError(f"table {index.table!r} has no l1 column; run `rbc index-router` (adds it)")
    for t, name in ((cat_t, index.table), (router_t, rname)):
        head = t.head(1).select(["encoder"]).to_pylist()
        built = {head[0]["encoder"]} if head else set()
        if built != {index.encoder.name}:
            raise ValueError(f"table {name!r} was built with encoder {sorted(built)}, but the config gives "
                             f"{index.encoder.name!r}")
    roots = parse_taxonomy(taxonomy)
    l1s = [r.name for r in roots]
    l1_pos = {n: j for j, n in enumerate(l1s)}
    l1_of_id = {c.id: c.path[0] for c in iter_tree(roots)}
    encoder = encoder or _LazyEncoder(index.encoder)
    tag = "-en" if translated else ""
    stats: dict = {}

    def batched(table, vecs: np.ndarray, k: int, where: str | None, cols: list[str]) -> list[list[dict]]:
        """One LanceDB call for many query vectors; hits grouped per query, closest first."""
        out: list[list[dict]] = [[] for _ in range(len(vecs))]
        for s in range(0, len(vecs), CHUNK):
            q = table.search(vecs[s : s + CHUNK]).distance_type("cosine")
            if where is not None:
                q = q.where(where, prefilter=True)
            res = q.select(cols).limit(k).to_arrow().to_pylist()
            for h in res:
                out[s + h.pop("query_index", 0)].append(h)  # a one-vector batch has no query_index
        for hits in out:
            hits.sort(key=lambda h: h["_distance"])
        return out

    def search(queries: list[str], k: int, gold_ids: list[int], row_ids: list[int] | None = None) -> list[list[dict]]:
        n = len(queries)
        t0 = time.perf_counter()
        q = embed_titles(queries, index, encoder, cache_dir, tag=tag)
        t_embed = time.perf_counter() - t0

        # 1. router
        t0 = time.perf_counter()
        neigh = batched(router_t, q, policy.neighbors, None, ["l1", "_distance"])
        probs = np.stack([
            vote(np.array([l1_pos[h["l1"]] for h in hits], dtype=int),
                 np.array([1 - h["_distance"] for h in hits]), len(l1s), policy.temperature)
            for hits in neigh
        ])
        t_router = time.perf_counter() - t0

        # 2. pick L1s
        picks = [choose_l1s(p, policy) for p in probs]

        # 3. leaf search: flat for fallbacks, one filtered call per L1 for the rest
        t0 = time.perf_counter()
        cols = ["id", "path", "_distance"]
        hits_by: dict[tuple[int, int], list[dict]] = {}
        flat_rows = [i for i, pk in enumerate(picks) if pk is None]
        for i, hits in zip(flat_rows, batched(cat_t, q[flat_rows], k, None, cols) if flat_rows else []):
            hits_by[(i, -1)] = hits
        for j, l1 in enumerate(l1s):
            rows = [i for i, pk in enumerate(picks) if pk is not None and j in pk]
            if rows:
                for i, hits in zip(rows, batched(cat_t, q[rows], k, sql_in("l1", [l1]), cols)):
                    hits_by[(i, j)] = hits
        t_leaf = time.perf_counter() - t0

        # 4. fill k slots (pad short lists from the other L1s)
        t0 = time.perf_counter()
        out: list[list[dict]] = []
        short: list[int] = []
        for i, pk in enumerate(picks):
            if pk is None:
                out.append(hits_by[(i, -1)][:k])
                continue
            per_l1 = [hits_by[(i, j)] for j in pk]
            p = probs[i, pk]
            if policy.fill == "split":
                row = fill_split(per_l1, allocate_slots(p, k, policy.min_slots), k)
            else:
                row = fill_merge(per_l1, p.tolist(), policy.lam, k)
            out.append(row)
            if len(row) < k:
                short.append(i)
        for i in short:  # rare: the picked L1s hold fewer than k categories
            others = [l1s[j] for j in range(len(l1s)) if j not in picks[i]]
            extra = batched(cat_t, q[[i]], k - len(out[i]), sql_in("l1", others), cols)[0]
            out[i] = out[i] + extra
        t_fill = time.perf_counter() - t0

        gold_j = np.array([l1_pos[l1_of_id[g]] for g in gold_ids])
        routed = [i for i, pk in enumerate(picks) if pk is not None]
        searched = [pk is None or int(gold_j[i]) in pk for i, pk in enumerate(picks)]
        n_l1 = Counter(len(pk) for pk in picks if pk is not None)
        stats.clear()
        stats.update({
            "policy": policy.__dict__ | {"name": policy.name},
            "router_table": rname,
            "rows": n,
            "router_acc@1": float((probs.argmax(1) == gold_j).mean()) if n else 0.0,
            "fallback_flat": len(flat_rows),
            "l1s_searched": {str(m): c for m, c in sorted(n_l1.items())},
            "mean_l1s_searched": float(np.mean([len(pk) for pk in picks if pk is not None])) if routed else 0.0,
            "gold_l1_searched": float(np.mean(searched)) if n else 0.0,
            "gold_l1_searched_routed_only": float(np.mean([searched[i] for i in routed])) if routed else None,
            "padded_rows": len(short),
            "ms_per_title": {
                "embed": 1000 * t_embed / max(n, 1),
                "router": 1000 * t_router / max(n, 1),
                "leaf_search": 1000 * t_leaf / max(n, 1),
                "fill": 1000 * t_fill / max(n, 1),
                "search_total": 1000 * (t_router + t_leaf + t_fill) / max(n, 1),
                "note": "batched throughput; embed is ~0 when the title vectors are cached",
            },
        })
        return out

    search.stats = stats
    return search
