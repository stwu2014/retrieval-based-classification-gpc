"""Parent-category prediction: which top-level GPC branch (or level-L parent) a title is in.

A standalone task with its own scoring, and stage 1 of a possible two-stage search
(predict the parent, then search only inside its subtree). Level 1 is the GPC's
top-level categories: 21 exist, 20 occur in Shopify train and cover all of it.

Parents are scored from the existing taxonomy index, so no new passage embedding is
needed; titles are embedded as queries (with the instruction) and cached:

- ``text``: similarity to the parent's own path ("Electronics")
- ``max``:  best similarity anywhere in the parent's subtree (the parent itself included),
  i.e. the parent of the best-matching category; its acc@1 equals ``level1_acc@1`` of
  plain retrieval at level 1
- ``topm``: mean of the ``m`` best similarities in the subtree (a softer vote)
- ``enriched``: similarity to the parent's path followed by its children's names
  ("Electronics: Arcade Equipment; Audio; ..."; see ``taxonomy.enriched_text``). These
  passages aren't in the index, so they're embedded here (and cached); no index needed.

``query_prefix`` replaces the encoder's query instruction for the titles, e.g.
``L1_QUERY_PREFIX`` to ask for the top-level category instead of the most specific one.
Index passages carry no instruction, so the other methods can use it too. The run's name
gets ``-q<hash>`` and ``metrics.json`` records the prefix.

``top_parents`` restricts the candidates to the N parents most frequent in Shopify train;
titles whose gold parent is outside them are ``out_of_scope`` and count as misses.

Outputs in ``artifacts/eval/<table>[-en]-<task>/<dataset>/``: ``metrics.json`` and
``predictions.jsonl`` (ranked parents with scores per title, for error analysis and for
a later two-stage search).
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from .evaluate import EVAL_DIR, load_eval_set, sample
from .paths import DATA_PROCESSED, EMBEDDINGS_DIR, LANCEDB_DIR
from .taxonomy import SEP, enriched_text, iter_tree, parse_taxonomy
from .taxonomy_index import GPC_TAXONOMY, IndexConfig, existing_tables

METHODS = ("max", "text", "topm", "enriched")
KS = (1, 3, 5)
SAVE_TOP = 20  # ranked parents kept per title in predictions.jsonl

# Query instruction for top-level prediction (same wording as the leaf instruction in
# configs/encoder.yaml, but asking for the top-level category).
L1_QUERY_PREFIX = (
    "Instruct: Given an e-commerce product title or shopping search query, retrieve the top-level "
    "Google Product Taxonomy category the product belongs to\nQuery:"
)


@dataclass(frozen=True)
class ParentTask:
    level: int = 1
    method: str = "max"
    m: int = 5  # for topm
    top_parents: int | None = None
    query_prefix: str | None = None  # None = the encoder config's own instruction

    def __post_init__(self):
        if self.level < 1:
            raise ValueError("level must be >= 1")
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        if self.m < 1 or (self.top_parents is not None and self.top_parents < 1):
            raise ValueError("m and top_parents must be >= 1")

    @property
    def name(self) -> str:
        method = f"top{self.m}mean" if self.method == "topm" else self.method
        name = f"parents-L{self.level}-{method}" + (f"-top{self.top_parents}" if self.top_parents else "")
        if self.query_prefix is not None:
            name += "-q" + hashlib.sha1(self.query_prefix.encode()).hexdigest()[:6]
        return name


# --- Vectors ------------------------------------------------------------------------


def load_index_vectors(index: IndexConfig, db_dir: str | Path = LANCEDB_DIR) -> tuple[np.ndarray, list[str], np.ndarray]:
    """``(ids, paths, vectors)`` of every category in ``index.table`` (L2-normalised).
    Refuses a table built with a different encoder, like ``search_categories``."""
    import lancedb

    db = lancedb.connect(str(db_dir))
    if index.table not in existing_tables(db):
        raise FileNotFoundError(f"no table {index.table!r} in {db_dir}; run `rbc index-taxonomy` with this config")
    t = db.open_table(index.table).to_arrow().select(["id", "path", "vector", "encoder"])
    built_with = set(t["encoder"].to_pylist())
    if built_with != {index.encoder.name}:
        raise ValueError(f"table {index.table!r} was built with encoder {sorted(built_with)}, "
                         f"but the config gives {index.encoder.name!r}")
    vec = t["vector"].combine_chunks()
    dim = vec.type.list_size
    vectors = vec.flatten().to_numpy(zero_copy_only=False).astype(np.float32).reshape(-1, dim)
    return np.asarray(t["id"].to_pylist(), dtype=np.int64), t["path"].to_pylist(), vectors


class _LazyEncoder:
    """Loads the model on the first ``encode`` call, so fully cached runs never load it and
    titles and passages share one load."""

    def __init__(self, config):
        self.config = config
        self._enc = None

    def encode(self, *args, **kwargs):
        if self._enc is None:
            from .encoders import load_encoder

            self._enc = load_encoder(self.config)
        return self._enc.encode(*args, **kwargs)


def embed_titles(
    titles: Sequence[str], index: IndexConfig, encoder=None, cache_dir: Path | None = EMBEDDINGS_DIR, tag: str = ""
) -> np.ndarray:
    """Query vectors for ``titles`` (with the encoder's instruction), cached per encoder
    in ``cache_dir/<encoder>/titles<tag>.npz`` so re-scoring doesn't re-embed."""
    return _embed_cached(titles, index, encoder, cache_dir, f"titles{tag}.npz", "query")


def _embed_cached(
    texts: Sequence[str], index: IndexConfig, encoder, cache_dir: Path | None, filename: str, kind: str
) -> np.ndarray:
    """``encoder.encode(texts, kind)``, cached by text in ``cache_dir/<encoder>/<filename>``.
    The encoder's name covers its prefixes, so a different instruction gets its own cache."""
    titles = list(texts)
    cache, known = None, {}
    if cache_dir is not None:
        cache = cache_dir / index.encoder.name / filename
        if cache.exists():
            z = np.load(cache, allow_pickle=False)
            known = dict(zip(z["titles"].tolist(), z["vectors"]))
    missing = list(dict.fromkeys(t for t in titles if t not in known))  # only embed what the cache lacks
    if missing:
        if encoder is None:
            from .encoders import load_encoder

            encoder = load_encoder(index.encoder)
        new = np.asarray(encoder.encode(missing, kind=kind, show_progress=True), dtype=np.float32)
        known.update(zip(missing, new))
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, titles=np.array(list(known)), vectors=np.stack(list(known.values())))
    return np.stack([known[t] for t in titles]).astype(np.float32, copy=False)


# --- Parents ------------------------------------------------------------------------


def parent_path(path: Sequence[str], level: int) -> tuple[str, ...] | None:
    """The ancestor at ``level`` (the category itself if it is at that level), or None if
    the category is shallower than ``level``."""
    return tuple(path[:level]) if len(path) >= level else None


def train_parent_counts(level: int, by_path: dict, processed_dir: Path = DATA_PROCESSED) -> Counter:
    """How often each level-``level`` parent is the gold's parent in Shopify train."""
    path = processed_dir / "shopify_train_gpc.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; needed for top_parents")
    ids = pl.read_csv(path, columns=["gpc_id"])["gpc_id"].drop_nulls().cast(pl.Int64).to_list()
    paths = {c_id: p for p, c_id in by_path.items()}
    return Counter(pp for i in ids if i in paths and (pp := parent_path(paths[i], level)) is not None)


def parent_scores(sims: np.ndarray, member_cols: list[np.ndarray], self_cols: list[int], task: ParentTask) -> np.ndarray:
    """(titles, parents) scores from title-category similarities ``sims``."""
    out = np.empty((sims.shape[0], len(member_cols)), dtype=np.float32)
    for j, (cols, own) in enumerate(zip(member_cols, self_cols)):
        if task.method == "text":
            out[:, j] = sims[:, own]
        elif task.method == "max":
            out[:, j] = sims[:, cols].max(axis=1)
        else:
            sub = sims[:, cols]
            m = min(task.m, sub.shape[1])
            out[:, j] = -np.sort(-sub, axis=1)[:, :m].mean(axis=1)
    return out


# --- Scoring ------------------------------------------------------------------------


def score_parents(ranked: list[list[int]], gold: list[int | None], names: dict[int, str]) -> dict:
    """Metrics of ranked parent IDs against gold parent IDs (None = out of scope: a miss)."""
    n = len(gold)
    if n == 0:
        return {"n": 0}
    out: dict = {"n": n}
    for k in KS:
        hits = sum(g is not None and g in r[:k] for r, g in zip(ranked, gold))
        out["acc@1" if k == 1 else f"acc@{k}"] = hits / n
    out["mrr"] = sum(1 / (r.index(g) + 1) for r, g in zip(ranked, gold) if g is not None and g in r) / n
    tp, pred_n, gold_n = Counter(), Counter(), Counter()
    for r, g in zip(ranked, gold):
        p = r[0] if r else None
        pred_n[p] += 1
        gold_n[g] += 1
        tp[g] += p == g and g is not None
    per = {}
    for pid in sorted(set(gold_n) - {None}, key=lambda x: -gold_n[x]):
        prec = tp[pid] / pred_n[pid] if pred_n[pid] else 0.0
        rec = tp[pid] / gold_n[pid]
        per[names[pid]] = {"n": gold_n[pid], "predicted": pred_n[pid], "precision": prec, "recall": rec,
                           "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0}
    if per:
        out["macro_precision"] = sum(v["precision"] for v in per.values()) / len(per)
        out["macro_recall"] = sum(v["recall"] for v in per.values()) / len(per)
        out["macro_f1"] = sum(v["f1"] for v in per.values()) / len(per)
    out["per_parent"] = per
    conf = Counter((names.get(g, "(out of scope)"), names[r[0]]) for r, g in zip(ranked, gold) if r and r[0] != g)
    out["top_confusions"] = [{"gold": a, "pred": b, "n": c} for (a, b), c in conf.most_common(15)]
    return out


def evaluate_parents(
    dataset: str,
    index: IndexConfig,
    task: ParentTask = ParentTask(),
    taxonomy: str | Path = GPC_TAXONOMY,
    db_dir: str | Path = LANCEDB_DIR,
    processed_dir: Path = DATA_PROCESSED,
    out_dir: Path | None = EVAL_DIR,
    cache_dir: Path | None = EMBEDDINGS_DIR,
    limit: int | None = None,
    seed: int = 0,
    encoder=None,
    translations: dict[str, tuple[str, str]] | None = None,
) -> dict:
    """Rank the level-``task.level`` parents for every title and score them.

    Titles whose gold is shallower than the level are left out (``shallower``). With
    ``translations`` (see ``evaluate.load_translation_table``) the English titles are
    embedded, and results go to ``<table>-en-<task>`` with a ``by_language`` breakdown.
    """
    from .evaluate import language_group

    cats = list(iter_tree(parse_taxonomy(taxonomy)))
    by_path = {c.path: c.id for c in cats}
    cat_of = {c.path: c for c in cats}
    df = sample(load_eval_set(dataset, processed_dir), limit, seed)
    paths_of = {c.id: c.path for c in cats}
    unknown = [g for g in df["gpc_id"].to_list() if g not in paths_of]
    if unknown:
        raise ValueError(f"{len(unknown)} gold IDs not in {taxonomy}, e.g. {unknown[0]}")

    # Candidate parents: every category at the level, or the N most frequent in train.
    all_parents = [c.path for c in cats if len(c.path) == task.level]
    if task.top_parents:
        counts = train_parent_counts(task.level, by_path, processed_dir)
        cands = [p for p, _ in counts.most_common(task.top_parents)]
    else:
        cands = all_parents
    parent_ids = [by_path[p] for p in cands]
    names = {by_path[p]: SEP.join(p) for p in cands}

    # Titles are embedded with the task's instruction if it sets one. Passage settings are
    # unchanged, so index vectors built with the config's encoder still apply.
    q_index = index if task.query_prefix is None else replace(
        index, encoder=replace(index.encoder, query_prefix=task.query_prefix))
    encoder = encoder or _LazyEncoder(q_index.encoder)

    titles = df["title"].to_list()
    queries = [translations[t][1] if translations and t in translations else t for t in titles]
    langs = [translations[t][0] if translations and t in translations else None for t in titles]
    q = embed_titles(queries, q_index, encoder, cache_dir, tag="-en" if translations is not None else "")

    passages = None
    if task.method == "enriched":
        passages = [enriched_text(cat_of[c]) for c in cands]
        p = _embed_cached(passages, q_index, encoder, cache_dir, "passages.npz", "passage")
        scores = (q @ p.T).astype(np.float32)
    else:
        ids, paths, vectors = load_index_vectors(index, db_dir)
        col_of = {int(i): j for j, i in enumerate(ids)}
        split = [tuple(x.split(SEP)) for x in paths]
        member_cols = [np.array([j for j, x in enumerate(split) if x[: task.level] == c], dtype=np.int64) for c in cands]
        self_cols = [col_of[by_path[c]] for c in cands]
        scores = parent_scores(q @ vectors.T, member_cols, self_cols, task)
    order = np.argsort(-scores, axis=1, kind="stable")

    ranked, gold, keep, preds = [], [], [], []
    shallower = out_of_scope = 0
    for r_i, rec in enumerate(df.iter_rows(named=True)):
        gp = parent_path(paths_of[rec["gpc_id"]], task.level)
        if gp is None:
            shallower += 1
            continue
        g = by_path[gp] if gp in cands else None
        out_of_scope += g is None
        row_rank = [parent_ids[j] for j in order[r_i]]
        ranked.append(row_rank)
        gold.append(g)
        keep.append(r_i)
        preds.append(
            {
                "row_id": rec["row_id"],
                "title": rec["title"],
                **({"title_en": queries[r_i], "lang": langs[r_i]} if translations is not None else {}),
                "gold_id": rec["gpc_id"],
                "gold_parent_id": by_path[gp],
                "gold_parent": SEP.join(gp),
                "in_scope": g is not None,
                "gold_parent_rank": row_rank.index(g) + 1 if g is not None else None,
                "parent_ids": row_rank[:SAVE_TOP],
                "parents": [names[x] for x in row_rank[:SAVE_TOP]],
                "parent_scores": [round(float(scores[r_i, j]), 6) for j in order[r_i][:SAVE_TOP]],
            }
        )

    overall = score_parents(ranked, gold, names)
    in_idx = [i for i, g in enumerate(gold) if g is not None]
    in_scope = score_parents([ranked[i] for i in in_idx], [gold[i] for i in in_idx], names)
    table = index.table + ("-en" if translations is not None else "") + f"-{task.name}"
    metrics = {
        "dataset": dataset,
        "table": table,
        "index_table": index.table,
        "encoder": index.encoder.name,
        "model": index.encoder.model,
        "task": {"level": task.level, "method": task.method, "m": task.m, "top_parents": task.top_parents,
                 "candidates": len(cands), "parents_at_level": len(all_parents)},
        "query_prefix": q_index.encoder.query_prefix,
        "query_encoder": q_index.encoder.name,
        **({"passages": passages} if passages is not None else {}),
        "limit": limit,
        "seed": seed if limit is not None else None,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rows": len(titles),
        "shallower": shallower,
        "out_of_scope": out_of_scope,
        "overall": overall,
        "in_scope": {k: v for k, v in in_scope.items() if k not in ("per_parent", "top_confusions")},
    }
    if translations is not None:
        groups: dict[str, list[int]] = {}
        for i, r_i in enumerate(keep):
            groups.setdefault(language_group(langs[r_i]), []).append(i)
        metrics["by_language"] = {
            g: {k: v for k, v in score_parents([ranked[i] for i in ix], [gold[i] for i in ix], names).items()
                if k not in ("per_parent", "top_confusions")}
            for g, ix in sorted(groups.items(), key=lambda kv: -len(kv[1]))
        }
    if out_dir is not None:
        dest = out_dir / table / dataset
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        with (dest / "predictions.jsonl").open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in preds)
        metrics["output_dir"] = str(dest)
    return metrics

