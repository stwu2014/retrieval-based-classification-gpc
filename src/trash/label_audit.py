"""Flag Shopify rows whose gold category looks wrong, for inspection (no labels are changed).

An independent model judges each label: the *base* Qwen3 embedder, which never saw the
Shopify labels, ranks all categories for the (English) title. A label is ``suspect`` when
the base model puts it far down that ranking **and** none of its top categories share the
gold's L1 branch, i.e. the title points somewhere else entirely (e.g. "Edelrid Boulder
Brush" -> Cigar Cutters). Brand/model-code-only titles are never suspect (nothing to judge by).
It's a candidate list, not a verdict: on a hand check most flagged labels were correct and
the base model simply lacked the product knowledge (niche brands, parts). Two weaker, separate flags: ``too_broad`` (the gold is a top-level
category, so any specific prediction counts as wrong) and ``uninformative_title`` (brand or
model code only, nothing to judge the label by).

The fine-tuned embedders aren't used: they were trained on these labels (train) or select
models on them, so they'd agree with wrong labels they memorized.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from .evaluate import load_eval_set
from .paths import DATA_PROCESSED, EMBEDDINGS_DIR, LANCEDB_DIR
from .taxonomy import SEP, iter_tree, parse_taxonomy
from .taxonomy_index import IndexConfig
from .title_embeddings import embed_titles


@dataclass(frozen=True)
class AuditSpec:
    min_rank: int = 200        # suspect only if the base model ranks the gold below this (of 5,595)
    top_l1: int = 20           # ... and none of its top-N categories is in the gold's L1
    chunk: int = 2048          # titles per similarity block (memory)


def category_vectors(index: IndexConfig, db_dir: str | Path = LANCEDB_DIR) -> tuple[np.ndarray, np.ndarray]:
    """(ids, unit vectors) of every category in the index's LanceDB table."""
    import lancedb

    t = lancedb.connect(str(db_dir)).open_table(index.table).to_arrow()
    ids = np.asarray(t.column("id").to_pylist(), dtype=np.int64)
    vec = np.asarray(t.column("vector").to_pylist(), dtype=np.float32)
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    return ids, vec


def audit_labels(
    index: IndexConfig,
    translations: dict[str, tuple[str, str]],
    taxonomy: str | Path,
    spec: AuditSpec = AuditSpec(),
    processed_dir: Path = DATA_PROCESSED,
    db_dir: str | Path = LANCEDB_DIR,
    cache_dir: Path | None = EMBEDDINGS_DIR,
    encoder=None,
) -> pl.DataFrame:
    """One row per Shopify train + test row with the base model's view of its label and the flags."""
    by_id = {c.id: c for c in iter_tree(parse_taxonomy(taxonomy))}
    frames = []
    for ds in ("shopify_train", "shopify_test"):
        df = load_eval_set(ds, processed_dir)
        frames.append(df.with_columns(pl.lit(ds.split("_")[1]).alias("split")))
    df = pl.concat(frames).filter(pl.col("gpc_id").is_in(list(by_id)))
    titles = df["title"].to_list()
    lang = [translations[t][0] if t in translations else "?" for t in titles]
    en = [translations[t][1] if t in translations else t for t in titles]

    cat_ids, cat_vec = category_vectors(index, db_dir)
    col = {int(c): j for j, c in enumerate(cat_ids)}
    cat_l1 = np.array([by_id[int(c)].path[0] for c in cat_ids])
    uniq = sorted(set(en))
    pos = {t: i for i, t in enumerate(uniq)}
    q = embed_titles(uniq, index, encoder, cache_dir, tag="-en")
    q = q / np.linalg.norm(q, axis=1, keepdims=True)

    golds = df["gpc_id"].to_list()
    rank, gold_cos, top1, top1_cos, l1_hit = [], [], [], [], []
    rows_of = np.array([pos[t] for t in en])
    gold_col = np.array([col[g] for g in golds])
    for s in range(0, len(en), spec.chunk):
        sim = q[rows_of[s : s + spec.chunk]] @ cat_vec.T
        g = gold_col[s : s + spec.chunk]
        gs = sim[np.arange(len(g)), g]
        rank += ((sim > gs[:, None]).sum(1) + 1).tolist()
        gold_cos += gs.tolist()
        top = np.argsort(-sim, axis=1)[:, : spec.top_l1]
        top1 += cat_ids[top[:, 0]].tolist()
        top1_cos += sim[np.arange(len(g)), top[:, 0]].tolist()
        gl1 = cat_l1[g]
        l1_hit += (cat_l1[top] == gl1[:, None]).any(1).tolist()

    gold_path = [SEP.join(by_id[g].path) for g in golds]
    depth = [len(by_id[g].path) for g in golds]
    # Brand/model-code titles (lang xx) say nothing the base model could judge the label by.
    suspect = [r > spec.min_rank and not h and lg != "xx" for r, h, lg in zip(rank, l1_hit, lang)]
    out = df.select("split", "row_id", "title", "gpc_id").with_columns(
        pl.Series("title_en", en),
        pl.Series("lang", lang),
        pl.Series("gold_path", gold_path),
        pl.Series("gold_depth", depth),
        pl.Series("base_gold_rank", rank),
        pl.Series("base_gold_cos", np.round(gold_cos, 4)),
        pl.Series("base_top1_path", [SEP.join(by_id[int(c)].path) for c in top1]),
        pl.Series("base_top1_cos", np.round(top1_cos, 4)),
        pl.Series(f"gold_l1_in_base_top{spec.top_l1}", l1_hit),
        pl.Series("flag_suspect_label", suspect),
        pl.Series("flag_too_broad", [d == 1 for d in depth]),
        pl.Series("flag_uninformative_title", [lg == "xx" for lg in lang]),
    )
    return out.with_columns(
        (pl.col("flag_suspect_label") | pl.col("flag_too_broad")).alias("flag_any_label_issue")
    )
