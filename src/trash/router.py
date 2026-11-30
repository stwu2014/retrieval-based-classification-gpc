"""L1 routers: predict a title's top-level (L1) category as a probability over the 21 L1s.

Phase 1 of two-stage routing: measure how well each router finds the gold L1 before any
of them steers leaf retrieval. All three reuse the leaf model's query vector, so routing
adds no encoder pass at inference:

- ``leaf``: the baseline, read off the leaf ranking. An L1's score is its best category's
  cosine; probabilities are ``softmax(score / temperature)``.
- ``knn``: the L1 vote of the ``neighbors`` nearest Shopify-train titles, weighted by
  ``softmax(cosine / temperature)`` over those neighbours.
- ``probe``: multinomial logistic regression on the query vectors of Shopify train,
  ``C`` picked on a held-out 10% of train by log loss unless given.

Labels are free: a train title's L1 is the first segment of its gold path. Training rows
come from ``shopify_train`` (English titles with ``--translated``); test titles that also
occur in train are reported separately, since kNN finds them trivially.

Caveat: the fine-tuned encoders saw Shopify train, so train vectors cluster more tightly
than unseen titles do. Test accuracy is honest (neither model saw test), but the routers'
confidence on test may be off; the calibration figures (``nll``, ``ece``) show by how much.

Results go to ``artifacts/eval/<table>[-en]-router-<name>/<dataset>/``: ``metrics.json``,
``predictions.jsonl`` (top 3 L1s per title) and ``router_probs.npz`` (``row_ids``,
``l1s``, ``probs``) for the soft-routing step.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .evaluate import EVAL_DIR, load_eval_set, sample
from .paths import DATA_PROCESSED, EMBEDDINGS_DIR, LANCEDB_DIR
from .taxonomy import SEP, iter_tree, parse_taxonomy
from .taxonomy_index import GPC_TAXONOMY, IndexConfig

ROUTERS = ("leaf", "knn", "probe")
KS = (1, 2, 3, 5)
PROBE_CS = (1.0, 10.0, 100.0)  # grid for C when it isn't given
CHUNK = 1024


@dataclass(frozen=True)
class RouterSpec:
    method: str = "knn"
    neighbors: int = 20  # knn
    temperature: float = 0.05  # knn and leaf
    C: float | None = None  # probe; None = pick from PROBE_CS on held-out train
    seed: int = 0

    def __post_init__(self):
        if self.method not in ROUTERS:
            raise ValueError(f"router must be one of {ROUTERS}")
        if self.neighbors < 1 or self.temperature <= 0 or (self.C is not None and self.C <= 0):
            raise ValueError("neighbors, temperature and C must be positive")

    @property
    def name(self) -> str:
        if self.method == "knn":
            return f"router-knn{self.neighbors}-t{self.temperature:g}"
        if self.method == "leaf":
            return f"router-leaf-t{self.temperature:g}"
        return "router-probe" + (f"-C{self.C:g}" if self.C is not None else "")


# --- Routers: each returns (titles, L1s) probabilities --------------------------------


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    z = np.exp(x - x.max(axis=axis, keepdims=True))
    return z / z.sum(axis=axis, keepdims=True)


def leaf_probs(q: np.ndarray, vectors: np.ndarray, col_l1: np.ndarray, n_l1: int, temperature: float) -> np.ndarray:
    """Each L1 scored by its best category's cosine (``col_l1`` = L1 index per category)."""
    out = np.empty((len(q), n_l1), dtype=np.float32)
    for s in range(0, len(q), CHUNK):
        sims = q[s : s + CHUNK] @ vectors.T
        best = np.full((len(sims), n_l1), -np.inf, dtype=np.float32)
        for j in range(n_l1):
            cols = col_l1 == j
            if cols.any():
                best[:, j] = sims[:, cols].max(axis=1)
        out[s : s + CHUNK] = softmax(best / temperature)
    return out


def knn_probs(q: np.ndarray, train: np.ndarray, train_y: np.ndarray, n_l1: int, neighbors: int,
              temperature: float) -> np.ndarray:
    """Softmax-weighted L1 vote of the ``neighbors`` most similar train titles."""
    k = min(neighbors, len(train))
    out = np.zeros((len(q), n_l1), dtype=np.float32)
    for s in range(0, len(q), CHUNK):
        sims = q[s : s + CHUNK] @ train.T
        top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        w = softmax(np.take_along_axis(sims, top, axis=1) / temperature)
        rows = np.arange(len(sims))[:, None].repeat(k, axis=1)
        np.add.at(out[s : s + CHUNK], (rows, train_y[top]), w)
    return out


def fit_probe(x: np.ndarray, y: np.ndarray, n_l1: int, C: float | None, seed: int = 0) -> tuple[object, dict]:
    """Logistic regression over L1s; with ``C=None``, picks C on a held-out 10% (stratified
    by L1) by log loss, then refits on everything. Returns ``(model, info)``."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss

    info: dict = {}
    if C is None:
        rng = np.random.default_rng(seed)
        va_parts = []
        for j in np.unique(y):  # every L1 with 2+ rows keeps at least one row in train and in val
            rows = rng.permutation(np.flatnonzero(y == j))
            va_parts.append(rows[: max(1, len(rows) // 10)] if len(rows) >= 2 else rows[:0])
        va = np.concatenate(va_parts)
        tr = np.setdiff1d(np.arange(len(x)), va)
        losses = {}
        for c in PROBE_CS:
            m = LogisticRegression(C=c, max_iter=2000).fit(x[tr], y[tr])
            losses[c] = log_loss(y[va], _expand(m, m.predict_proba(x[va]), n_l1), labels=list(range(n_l1)))
        C = min(losses, key=losses.get)
        info["C_grid_val_log_loss"] = {f"{c:g}": round(v, 4) for c, v in losses.items()}
    info["C"] = C
    return LogisticRegression(C=C, max_iter=2000).fit(x, y), info


def _expand(model, p: np.ndarray, n_l1: int) -> np.ndarray:
    """Probe probabilities over all L1s (classes absent from train get 0)."""
    out = np.zeros((len(p), n_l1), dtype=np.float32)
    out[:, model.classes_] = p
    return out


# --- Scoring ----------------------------------------------------------------------------


def score_router(probs: np.ndarray, gold: np.ndarray, l1s: list[str], ks=KS, bins: int = 10) -> dict:
    """L1 accuracy at k (= gold L1 among the top k, the ceiling of hard top-k routing),
    log loss, calibration and the most common confusions."""
    n = len(gold)
    if n == 0:
        return {"n": 0}
    order = np.argsort(-probs, axis=1, kind="stable")
    rank = (order == gold[:, None]).argmax(axis=1) + 1
    p_gold = probs[np.arange(n), gold]
    conf = probs[np.arange(n), order[:, 0]]
    correct = order[:, 0] == gold
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(conf, edges[1:-1]), 0, bins - 1)
    ece = sum(abs(correct[which == b].mean() - conf[which == b].mean()) * (which == b).sum()
              for b in range(bins) if (which == b).any()) / n
    out = {"n": int(n), **{f"acc@{k}": float((rank <= k).mean()) for k in ks if k <= len(l1s)}}
    out |= {
        "mrr": float((1 / rank).mean()),
        "nll": float(-np.log(np.clip(p_gold, 1e-9, None)).mean()),
        "ece": float(ece),
        "mean_confidence": float(conf.mean()),
        "mean_gold_prob": float(p_gold.mean()),
    }
    out["per_l1"] = {
        l1: {"n": int((gold == j).sum()), "acc@1": float(correct[gold == j].mean()),
             "acc@2": float((rank[gold == j] <= 2).mean()), "predicted": int((order[:, 0] == j).sum())}
        for j, l1 in enumerate(l1s) if (gold == j).any()
    }
    conf_pairs = Counter((l1s[g], l1s[p]) for g, p in zip(gold[~correct], order[~correct, 0]))
    out["top_confusions"] = [{"gold": g, "pred": p, "n": c} for (g, p), c in conf_pairs.most_common(10)]
    return out


# --- Running one router -------------------------------------------------------------------


def evaluate_router(
    dataset: str,
    index: IndexConfig,
    spec: RouterSpec,
    taxonomy: str | Path = GPC_TAXONOMY,
    db_dir: str | Path = LANCEDB_DIR,
    processed_dir: Path = DATA_PROCESSED,
    out_dir: Path | None = EVAL_DIR,
    limit: int | None = None,
    seed: int = 0,
    translations: dict[str, tuple[str, str]] | None = None,
    encoder=None,
    cache_dir: Path | None = EMBEDDINGS_DIR,
    train_limit: int | None = None,
) -> dict:
    """Score one router on ``dataset`` (see the module docstring). ``train_limit`` uses a
    seeded sample of Shopify train (quick checks)."""
    from .parents import _LazyEncoder, embed_titles, load_index_vectors

    if dataset == "shopify_train":
        raise ValueError("the knn and probe routers are fit on shopify_train; evaluate on shopify_test")
    roots = parse_taxonomy(taxonomy)
    l1s = [r.name for r in roots]
    l1_idx = {name: j for j, name in enumerate(l1s)}
    l1_of_id = {c.id: l1_idx[c.path[0]] for c in iter_tree(roots)}
    encoder = encoder or _LazyEncoder(index.encoder)
    tag = "-en" if translations is not None else ""

    def english(titles: list[str]) -> list[str]:
        return [translations[t][1] if translations and t in translations else t for t in titles]

    df = sample(load_eval_set(dataset, processed_dir), limit, seed)
    unknown = [g for g in df["gpc_id"].to_list() if g not in l1_of_id]
    if unknown:
        raise ValueError(f"{len(unknown)} gold IDs not in {taxonomy}, e.g. {unknown[0]}")
    titles = df["title"].to_list()
    queries = english(titles)
    gold = np.array([l1_of_id[g] for g in df["gpc_id"].to_list()])
    q = embed_titles(queries, index, encoder, cache_dir, tag=tag)

    train_info: dict = {}
    train_queries: set[str] = set()
    if spec.method == "leaf":
        _, paths, vectors = load_index_vectors(index, db_dir)
        col_l1 = np.array([l1_idx[p.split(SEP)[0]] for p in paths])
        probs = leaf_probs(q, vectors, col_l1, len(l1s), spec.temperature)
        train_info = {"index_table": index.table}
    else:
        tr = sample(load_eval_set("shopify_train", processed_dir), train_limit, seed)
        tr = tr.filter(tr["gpc_id"].is_in(list(l1_of_id)))
        tr_q = english(tr["title"].to_list())
        train_queries = set(tr_q)
        uniq = sorted(train_queries)
        pos = {t: i for i, t in enumerate(uniq)}
        tr_vec = embed_titles(uniq, index, encoder, cache_dir, tag=tag)[[pos[t] for t in tr_q]]
        tr_y = np.array([l1_of_id[g] for g in tr["gpc_id"].to_list()])
        train_info = {"rows": len(tr_q), "unique_titles": len(uniq), "limit": train_limit,
                      "l1_counts": {l1s[j]: int(c) for j, c in sorted(Counter(tr_y.tolist()).items())}}
        if spec.method == "knn":
            probs = knn_probs(q, tr_vec, tr_y, len(l1s), spec.neighbors, spec.temperature)
        else:
            model, info = fit_probe(tr_vec, tr_y, len(l1s), spec.C, spec.seed)
            probs = _expand(model, model.predict_proba(q), len(l1s))
            train_info |= info

    in_train = np.array([t in train_queries for t in queries])
    metrics = {
        "dataset": dataset,
        "table": index.table + tag + "-" + spec.name,
        "index_table": index.table,
        "encoder": index.encoder.name,
        "model": index.encoder.model,
        "router": {"method": spec.method, "neighbors": spec.neighbors if spec.method == "knn" else None,
                   "temperature": spec.temperature if spec.method != "probe" else None,
                   "C": train_info.get("C") if spec.method == "probe" else None},
        "translated": translations is not None,
        "limit": limit,
        "seed": seed if limit is not None else None,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "train": train_info,
        "overall": score_router(probs, gold, l1s),
    }
    if spec.method != "leaf":
        metrics["by_title_in_train"] = {
            "yes": score_router(probs[in_train], gold[in_train], l1s) | {"per_l1": None, "top_confusions": None},
            "no": score_router(probs[~in_train], gold[~in_train], l1s) | {"per_l1": None, "top_confusions": None},
        }

    if out_dir is not None:
        dest = out_dir / metrics["table"] / dataset
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        np.savez(dest / "router_probs.npz", row_ids=df["row_id"].to_numpy(), l1s=np.array(l1s),
                 probs=probs.astype(np.float32))
        top = np.argsort(-probs, axis=1, kind="stable")[:, :3]
        with (dest / "predictions.jsonl").open("w", encoding="utf-8") as f:
            for r, (row_id, title, query) in enumerate(zip(df["row_id"].to_list(), titles, queries)):
                f.write(json.dumps({
                    "row_id": row_id, "title": title,
                    **({"title_en": query} if query != title else {}),
                    "gold_l1": l1s[gold[r]],
                    "gold_l1_rank": int((np.argsort(-probs[r], kind="stable") == gold[r]).argmax()) + 1,
                    "top3": [[l1s[j], round(float(probs[r, j]), 4)] for j in top[r]],
                    **({"title_in_train": bool(in_train[r])} if spec.method != "leaf" else {}),
                }, ensure_ascii=False) + "\n")
        metrics["output_dir"] = str(dest)
    return metrics


def load_router_probs(table: str, dataset: str, eval_dir: Path = EVAL_DIR) -> tuple[np.ndarray, list[str], np.ndarray]:
    """``(row_ids, l1s, probs)`` saved by ``evaluate_router``."""
    path = eval_dir / table / dataset / "router_probs.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `rbc eval-router` first")
    z = np.load(path, allow_pickle=False)
    return z["row_ids"], z["l1s"].tolist(), z["probs"]


