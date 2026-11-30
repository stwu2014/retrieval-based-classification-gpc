"""Evaluate title -> GPC retrieval against a labelled dataset.

Every title is embedded as a query (with the encoder's instruction) and searched against
the LanceDB taxonomy index for an encoder config (``search_categories``); the ranked
categories are compared with the gold ``gpc_id``. The same code scores the base and a
fine-tuned index: point ``--config`` at a different encoder YAML.

Datasets (gold labels): ``shopify_test`` / ``shopify_train``,
``data/processed/shopify_{split}_gpc.csv`` (``row_id`` = CSV position).

Metrics (all over rows; "levels" counts the top level as 1):

- ``acc@1``, ``recall@k``: gold is the top hit / in the top k
- ``mrr@K``: mean of 1/rank of the gold category (0 if not in the top K); reported for
  K = 10 and for the largest cutoff
- ``level1_acc@3``: one of the top 3 hits is in the gold's top-level branch
- ``level{L}_acc@1``: top hit agrees with the gold path down to level L (or down to the
  gold's own depth if it is shallower, so a descendant of the gold counts)
- ``top1_relation``: share of top hits that are exact / an ancestor of the gold (too
  broad) / a descendant (too specific) / elsewhere in the tree
- ``hier_precision@1``, ``hier_recall@1``, ``hier_f1@1``: micro-averaged hierarchical
  scores of the top hit, over each category's ancestors including itself (the usual
  measure for hierarchical classification)

Breakdowns repeat the main metrics by gold depth, gold top-level branch, and whether
the gold category appears in Shopify train (``seen_in_train``).

Outputs in ``artifacts/eval/<table>/<dataset>/``: ``metrics.json`` and
``predictions.jsonl`` (top-k per row with the gold's rank, for error analysis).
"""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from ..data.product_text import (
    DEFAULT_DESC_CHARS,
    check_mode,
    clean_description,
    product_text,
    run_suffix,
)
from ..index.tables import GPC_TAXONOMY, IndexConfig, search_categories
from ..paths import ARTIFACTS_DIR, DATA_PROCESSED, LANCEDB_DIR
from ..taxonomy import SEP, Category, iter_tree, parse_taxonomy

EVAL_DIR = ARTIFACTS_DIR / "eval"
DATASETS = ("shopify_test", "shopify_train")
DEFAULT_KS = (1, 5, 10, 20)
MRR_KS = (10,)  # always reported (when searched that deep), besides mrr@<largest k>
LEVELS = (1, 2, 3)
RELATIONS = ("exact", "ancestor", "descendant", "other")


# --- Data ---------------------------------------------------------------------------


def load_eval_set(dataset: str, processed_dir: Path = DATA_PROCESSED, with_description: bool = False) -> pl.DataFrame:
    """Rows with ``row_id``, ``title``, ``gpc_id`` (and ``description``, "" if missing, with
    ``with_description``); no missing labels or empty titles."""
    extra = ["product_description"] if with_description else []
    if dataset in ("shopify_test", "shopify_train"):
        path = processed_dir / f"shopify_{dataset.split('_')[1]}_gpc.csv"
        hint = "label it with data.shopify.label_shopify() or download it with evaluation.prepare_data()"
        df = (
            pl.read_csv(path, columns=["product_title", "gpc_id", *extra]).with_row_index("row_id")
            .rename({"product_title": "title", **({"product_description": "description"} if extra else {})})
            if path.exists()
            else None
        )
    else:
        raise ValueError(f"unknown dataset {dataset!r}; choose from {', '.join(DATASETS)}")
    if df is None:
        raise FileNotFoundError(f"{path} not found; {hint}")
    return (
        df.with_columns(pl.col("row_id").cast(pl.Int64), pl.col("title").fill_null("").str.strip_chars())
        .filter(pl.col("gpc_id").is_not_null() & (pl.col("title") != ""))
        .with_columns(pl.col("gpc_id").cast(pl.Int64))
        .with_columns(*([pl.col("description").cast(pl.String).fill_null("")] if extra else []))
        .select("row_id", "title", "gpc_id", *(["description"] if extra else []))
    )


def load_levels_dropped(dataset: str, processed_dir: Path = DATA_PROCESSED) -> dict[int, int]:
    """``{row_id: gpc_levels_dropped}`` for a Shopify split: how many trailing levels of the
    Shopify label were cut to reach a GPC category (0 = exact match). ``row_id`` is the CSV
    position, as in ``load_eval_set``. Empty for other datasets or a missing file."""
    if not dataset.startswith("shopify_"):
        return {}
    path = processed_dir / f"shopify_{dataset.split('_')[1]}_gpc.csv"
    if not path.exists():
        return {}
    df = pl.read_csv(path, columns=["gpc_levels_dropped"]).with_row_index("row_id")
    return {int(r): int(d) for r, d in zip(df["row_id"], df["gpc_levels_dropped"]) if d is not None}


def train_gpc_ids(processed_dir: Path = DATA_PROCESSED) -> set[int] | None:
    """GPC IDs that occur in Shopify train (None if the file isn't there)."""
    path = processed_dir / "shopify_train_gpc.csv"
    if not path.exists():
        return None
    return set(pl.read_csv(path, columns=["gpc_id"])["gpc_id"].drop_nulls().cast(pl.Int64).to_list())


def sample(df: pl.DataFrame, limit: int | None, seed: int = 0) -> pl.DataFrame:
    if limit is None or limit >= df.height:
        return df
    keep = sorted(random.Random(seed).sample(range(df.height), limit))
    return df[keep]


# --- Scoring one row ----------------------------------------------------------------


def relation(pred: Category, gold: Category) -> str:
    if pred.path == gold.path:
        return "exact"
    if gold.path[: len(pred.path)] == pred.path:
        return "ancestor"  # prediction is broader than the gold
    if pred.path[: len(gold.path)] == gold.path:
        return "descendant"  # prediction is more specific than the gold
    return "other"


def level_match(pred: Category, gold: Category, level: int) -> bool:
    m = min(level, len(gold.path))
    return pred.path[:m] == gold.path[:m]


def shared_levels(pred: Category, gold: Category) -> int:
    """Length of the common path prefix = |ancestors(pred) ∩ ancestors(gold)|, both
    counting the category itself."""
    n = 0
    for a, b in zip(pred.path, gold.path):
        if a != b:
            break
        n += 1
    return n


def score_row(ranked: Sequence[int], gold_id: int, by_id: dict[int, Category], ks: Sequence[int]) -> dict:
    """Per-row scores; aggregated by ``aggregate``."""
    gold = by_id[gold_id]
    rank = ranked.index(gold_id) + 1 if gold_id in ranked else None
    row = {f"hit@{k}": rank is not None and rank <= k for k in ks}
    row["rr"] = 1 / rank if rank else 0.0
    row["rank"] = rank
    # Right top-level branch anywhere in the top 3 (needs a search depth of at least 3).
    if max(ks) >= 3:
        row["level1@3"] = any(level_match(by_id[c], gold, 1) for c in ranked[:3] if c in by_id)
    top = by_id.get(ranked[0]) if ranked else None
    if top is None:
        row |= {f"level{lv}": False for lv in LEVELS}
        row |= {"relation": "other", "h_shared": 0, "h_pred": 0, "h_gold": len(gold.path)}
        return row
    row |= {f"level{lv}": level_match(top, gold, lv) for lv in LEVELS}
    row |= {
        "relation": relation(top, gold),
        "h_shared": shared_levels(top, gold),
        "h_pred": len(top.path),
        "h_gold": len(gold.path),
    }
    return row


def aggregate(rows: Sequence[dict], ks: Sequence[int]) -> dict:
    """Metrics over a group of ``score_row`` outputs."""
    n = len(rows)
    if n == 0:
        return {"n": 0}
    out: dict = {"n": n}
    for k in ks:
        out["acc@1" if k == 1 else f"recall@{k}"] = sum(r[f"hit@{k}"] for r in rows) / n
    # Only ranks within the cutoff count: the ranked list can be deeper than the largest k
    # (e.g. a reranked shortlist).
    for cut in sorted({c for c in MRR_KS if c <= max(ks)} | {max(ks)}):
        out[f"mrr@{cut}"] = sum(1 / r["rank"] for r in rows if r["rank"] and r["rank"] <= cut) / n
    for lv in LEVELS:
        out[f"level{lv}_acc@1"] = sum(r[f"level{lv}"] for r in rows) / n
    if all("level1@3" in r for r in rows):
        out["level1_acc@3"] = sum(r["level1@3"] for r in rows) / n
    shared = sum(r["h_shared"] for r in rows)
    hp = shared / max(1, sum(r["h_pred"] for r in rows))
    hr = shared / max(1, sum(r["h_gold"] for r in rows))
    out["hier_precision@1"], out["hier_recall@1"] = hp, hr
    out["hier_f1@1"] = 2 * hp * hr / (hp + hr) if hp + hr else 0.0
    rel = Counter(r["relation"] for r in rows)
    out["top1_relation"] = {name: rel[name] / n for name in RELATIONS}
    return out


def breakdown(rows: Sequence[dict], keys: Sequence, ks: Sequence[int]) -> dict:
    """``aggregate`` per group, groups sorted by size (largest first)."""
    groups: dict = {}
    for row, key in zip(rows, keys, strict=True):
        groups.setdefault(key, []).append(row)
    ordered = sorted(groups.items(), key=lambda kv: (-len(kv[1]), str(kv[0])))
    return {str(key): aggregate(group, ks) for key, group in ordered}


# --- Run ----------------------------------------------------------------------------


def evaluate(
    dataset: str,
    index: IndexConfig,
    ks: Sequence[int] = DEFAULT_KS,
    taxonomy: str | Path = GPC_TAXONOMY,
    db_dir: str | Path = LANCEDB_DIR,
    processed_dir: Path = DATA_PROCESSED,
    out_dir: Path | None = EVAL_DIR,
    limit: int | None = None,
    seed: int = 0,
    encoder=None,
    translations: dict[str, tuple[str, str]] | None = None,
    desc_translations: dict[tuple[str, str], tuple[str, str, str]] | None = None,
    search: Callable[[list[str], int, list[int], list[int]], list[list[dict]]] | None = None,
    table_suffix: str = "",
    extra: dict | None = None,
    text: str = "title",
    desc_chars: int = DEFAULT_DESC_CHARS,
) -> dict:
    """Retrieve the top ``max(ks)`` categories for every title and score them.

    ``text="title_desc"`` embeds ``"Title: ...\nDescription: ..."`` (``product_text``; the
    description cleaned and cut to ``desc_chars``) instead of the title, for an encoder
    whose ``query_prefix`` says so (configs/encoder_*title_desc.yaml); results get a
    ``-desc`` suffix.

    ``search(queries, k, gold_ids, row_ids)`` replaces the plain index search (e.g. a routed search,
    see ``routing``); it returns hits shaped like ``search_categories``. Its results go to
    ``<table>[-en]<table_suffix>`` with ``extra`` merged into ``metrics.json``.

    ``translations`` (``{title: (lang, English title)}``, from ``load_translation_table``)
    embeds the English title instead of the original; titles without one keep their
    original. Results then go to ``<table>-en`` (so the original run isn't overwritten),
    with a ``by_language`` breakdown.

    ``desc_translations`` (``load_desc_translation_table``), with ``text="title_desc"``: the
    English title *and* description from the title + description translation job, the text the
    title + description models are trained on. Rows not in that table (e.g. the dropped CJK
    products) fall back to ``translations`` for the title and keep their original description.

    Returns the metrics dict (also written to ``out_dir/<table>/<dataset>/metrics.json``
    with the per-row ``predictions.jsonl``, unless ``out_dir`` is None). ``limit`` scores
    a seeded sample (quick checks). ``encoder`` can be passed in (tests, or reusing a
    loaded model).
    """
    ks = sorted(set(ks))
    if ks[0] != 1:
        ks = [1, *ks]  # acc@1 and the top-1 metrics always need k=1
    by_id = {c.id: c for c in iter_tree(parse_taxonomy(taxonomy))}
    df = sample(load_eval_set(dataset, processed_dir, with_description=check_mode(text) == "title_desc"), limit, seed)
    unknown = df.filter(~pl.col("gpc_id").is_in(list(by_id)))
    if unknown.height:
        raise ValueError(f"{unknown.height} gold IDs not in {taxonomy}, e.g. {unknown['gpc_id'][0]}")

    titles = df["title"].to_list()
    descs = df["description"].to_list() if text == "title_desc" else [None] * len(titles)
    langs, title_q, desc_q, desc_source = query_texts(titles, descs, text, translations, desc_translations)
    queries = [product_text(t, d, text, desc_chars) for t, d in zip(title_q, desc_q)]
    if search is None:
        hits = search_categories(queries, index, k=max(ks), db_dir=db_dir, encoder=encoder)
    else:
        hits = search(queries, max(ks), df["gpc_id"].to_list(), df["row_id"].to_list())
    seen = train_gpc_ids(processed_dir)

    scores, preds = [], []
    for rec, row_hits, query, t_q, lang in zip(df.iter_rows(named=True), hits, queries, title_q, langs, strict=True):
        ranked = [h["id"] for h in row_hits]
        s = score_row(ranked, rec["gpc_id"], by_id, ks)
        scores.append(s)
        gold = by_id[rec["gpc_id"]]
        preds.append(
            {
                "row_id": rec["row_id"],
                "title": rec["title"],
                "gold_id": gold.id,
                "gold_path": SEP.join(gold.path),
                "gold_rank": s["rank"],
                "top1_relation": s["relation"],
                "pred_ids": ranked,
                "pred_paths": [h["path"] for h in row_hits],
                "pred_scores": [round(1 - h["_distance"], 6) for h in row_hits],  # cosine similarity
                **({"title_en": t_q, "lang": lang} if translations is not None else {}),
                **({"query": query} if text != "title" else {}),
            }
        )

    table = run_table(index.table, translations is not None, text) + table_suffix
    head = {"dataset": dataset, "table": table, "encoder": index.encoder.name, "model": index.encoder.model}
    gold_cats = [by_id[g] for g in df["gpc_id"].to_list()]
    metrics = _report(head, scores, gold_cats, ks, seen, limit, seed) | (extra or {})
    if text != "title":
        metrics["text"] = text_info(text, desc_chars, descs)
    if translations is not None:
        metrics["translated"] = {
            "index_table": index.table,
            "rows_with_translation": sum(lang is not None for lang in langs),
            "rows_changed": sum(q != t for q, t in zip(title_q, titles)),
            "rows_without_translation": sum(lang is None for lang in langs),
            **({"descriptions": desc_source,
                "rows_with_english_description": sum(d != o for d, o in zip(desc_q, descs))}
               if text == "title_desc" else {}),
        }
        metrics["by_language"] = breakdown(scores, [language_group(lang) for lang in langs], ks)
    return _write(metrics, preds, out_dir, table, dataset)


def language_group(lang: str | None) -> str:
    """``en`` / ``xx`` (no words to translate) / ``other`` / ``unknown`` (not translated)."""
    if lang is None:
        return "unknown"
    return lang if lang in ("en", "xx") else "other"


TRANSLATIONS_DIR = DATA_PROCESSED / "translations"


def load_translation_table(out_dir: Path | None = None) -> dict[str, tuple[str, str]]:
    """``{title: (lang, English title)}`` from the translation job's ``titles_en.jsonl`` (one JSON
    object per title: key, title, lang, en; the last line per key wins). The English title is the
    original when nothing was translated (``en`` empty)."""
    path = Path(out_dir or TRANSLATIONS_DIR) / "titles_en.jsonl"
    rows: dict[str, dict] = {}
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:  # a line cut off mid-write
                    continue
                rows[r.get("key", r["title"])] = r
    if not rows:
        raise FileNotFoundError(f"no translations in {path}: run notebooks/llm_translate.ipynb, or download them "
                                "(data.hf_data.download_files(['translations']))")
    return {r["title"]: (r["lang"], r.get("en") or r["title"]) for r in rows.values()}


# llm_translate_desc.ipynb's DESC_CHARS: its table is keyed on the description cleaned and cut to this.
DESC_TRANSLATION_CHARS = 500


def load_desc_translation_table(out_dir: Path | None = None, tag: str = "desc"
                                ) -> dict[tuple[str, str], tuple[str, str, str]]:
    """``{(title, cleaned description): (lang, English title, English description)}`` from the
    title + description translation job's ``titles_<tag>_en.jsonl`` (the last line per key wins).
    Each English field is the original when nothing was translated (empty in the file). The
    description in the key is ``clean_description(description, DESC_TRANSLATION_CHARS)``."""
    path = Path(out_dir or TRANSLATIONS_DIR) / f"titles_{tag}_en.jsonl"
    rows: dict[str, dict] = {}
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:  # a line cut off mid-write
                    continue
                rows[r["key"]] = r
    if not rows:
        raise FileNotFoundError(f"no title + description translations in {path}: run notebooks/llm_translate_desc.ipynb, "
                                f"or download them (data.hf_data.download_files(['translations'], tag={tag!r}))")
    return {(r["title"], r["description"]): (r["lang"], r.get("en_title") or r["title"],
                                             r.get("en_description") or r["description"]) for r in rows.values()}


def query_texts(titles: Sequence[str], descs: Sequence[str | None], text: str,
                translations: dict[str, tuple[str, str]] | None,
                desc_translations: dict[tuple[str, str], tuple[str, str, str]] | None
                ) -> tuple[list[str | None], list[str], list[str | None], str]:
    """``(langs, titles, descriptions, descriptions_source)`` to embed / rerank. With
    ``desc_translations`` and ``text="title_desc"``, a row in that table gets its English title
    and description; any other row gets its English title from ``translations`` (if any) and
    its original description. ``descriptions_source`` is "english" when ``desc_translations``
    was used, else "original"."""
    use_desc = desc_translations is not None and text == "title_desc"
    langs, out_t, out_d = [], [], []
    for t, d in zip(titles, descs, strict=True):
        hit = desc_translations.get((t, clean_description(d, DESC_TRANSLATION_CHARS))) if use_desc else None
        if hit is not None:
            lang, t_q, d_q = hit
        else:
            lang, t_q = translations[t] if translations and t in translations else (None, t)
            d_q = d
        langs.append(lang)
        out_t.append(t_q)
        out_d.append(d_q)
    return langs, out_t, out_d, "english" if use_desc else "original"


def run_table(index_table: str, translated: bool, text: str = "title") -> str:
    """Where a retrieval run's results go: ``<table>[-en][-desc]`` (and where ``eval-rerank``
    finds its saved shortlists)."""
    return index_table + ("-en" if translated else "") + run_suffix(text, index_table)


def text_info(text: str, desc_chars: int, descs: Sequence[str | None]) -> dict:
    return {"mode": text, "desc_chars": desc_chars,
            "rows_with_description": sum(bool(clean_description(d, 0)) for d in descs)}


def _report(head: dict, scores: list[dict], gold_cats: list[Category], ks: Sequence[int],
            seen: set[int] | None, limit: int | None, seed: int) -> dict:
    """The metrics.json body shared by eval-retrieval and eval-rerank."""
    metrics = {
        **head,
        "k": max(ks),
        "limit": limit,
        "seed": seed if limit is not None else None,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "overall": aggregate(scores, ks),
        "by_gold_levels": breakdown(scores, [len(c.path) for c in gold_cats], ks),
        "by_top_level": breakdown(scores, [c.path[0] for c in gold_cats], ks),
    }
    if seen is not None and head["dataset"] != "shopify_train":
        metrics["by_seen_in_train"] = breakdown(scores, [c.id in seen for c in gold_cats], ks)
    return metrics


def _write(metrics: dict, preds: list[dict], out_dir: Path | None, table: str, dataset: str) -> dict:
    if out_dir is not None:
        dest = out_dir / table / dataset
        if metrics.get("limit") and (dest / "metrics.json").exists():
            old = json.loads((dest / "metrics.json").read_text(encoding="utf-8"))
            if not old.get("limit"):
                raise FileExistsError(f"{dest} holds a full run ({old.get('overall', {}).get('n')} rows); a sampled run "
                                      f"(limit={metrics['limit']}) would replace it: give it its own table_suffix")
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        with (dest / "predictions.jsonl").open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in preds)
        metrics["output_dir"] = str(dest)
    return metrics


# --- Comparing saved runs -----------------------------------------------------------

COMPARE_METRICS = (
    "acc@1", "recall@5", "recall@10", "recall@20", "mrr@10", "mrr@20", "level1_acc@1", "level1_acc@3", "level2_acc@1", "level3_acc@1",
    "hier_f1@1",
)


def load_predictions(table: str, dataset: str, eval_dir: Path = EVAL_DIR) -> list[dict]:
    path = eval_dir / table / dataset / "predictions.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run evaluation.retrieval(...) on {dataset} with that embedder first")
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def compare(
    tables: Sequence[str],
    dataset: str,
    taxonomy: str | Path = GPC_TAXONOMY,
    eval_dir: Path = EVAL_DIR,
    group_of: dict[str, str] | None = None,
) -> dict:
    """Re-score saved ``eval-retrieval`` predictions of several tables on the rows they all
    share, so a sampled run (``--limit``) and a full run are compared like for like.

    Returns ``{"dataset", "n", "rows_per_table", "k", "metrics": {table: aggregate}}``.
    recall@k / mrr are limited to the smallest search depth among the runs. With
    ``group_of`` (``{original title: group}``), also ``"groups": {table: {group: aggregate}}``
    over the same shared rows (titles not in it count as "unknown").
    """
    if len(tables) < 2:
        raise ValueError("compare needs at least two tables")
    by_id = {c.id: c for c in iter_tree(parse_taxonomy(taxonomy))}
    runs = {t: {p["row_id"]: p for p in load_predictions(t, dataset, eval_dir)} for t in tables}
    shared = set.intersection(*(set(r) for r in runs.values()))
    if not shared:
        raise ValueError(f"the {dataset} runs of {', '.join(tables)} share no rows")
    k = min(len(p["pred_ids"]) for r in runs.values() for p in r.values())
    ks = [x for x in DEFAULT_KS if x <= k]

    metrics, groups = {}, {}
    order = sorted(shared)
    for table, rows in runs.items():
        golds = {rows[i]["gold_id"] for i in shared}
        if not golds <= set(by_id):
            raise ValueError(f"{table}: gold IDs not in {taxonomy}")
        scores = [score_row(rows[i]["pred_ids"][:k], rows[i]["gold_id"], by_id, ks) for i in order]
        metrics[table] = aggregate(scores, ks)
        if group_of is not None:
            keys = [group_of.get(rows[i]["title"], "unknown") for i in order]
            groups[table] = breakdown(scores, keys, ks)
    first = next(iter(runs.values()))
    if any(first[i]["gold_id"] != r[i]["gold_id"] for r in runs.values() for i in shared):
        raise ValueError(f"the {dataset} runs disagree on gold labels; re-run them on the same data")
    return {
        "dataset": dataset,
        "n": len(shared),
        "rows_per_table": {t: len(r) for t, r in runs.items()},
        "k": k,
        "metrics": metrics,
        **({"groups": groups} if group_of is not None else {}),
    }


# --- Reranking ----------------------------------------------------------------------


def shortlists(
    dataset: str,
    index: IndexConfig,
    df: pl.DataFrame,
    k: int,
    db_dir: str | Path = LANCEDB_DIR,
    eval_dir: Path = EVAL_DIR,
    encoder=None,
    queries: list[str] | None = None,
    run_table: str | None = None,
    descriptions: str | None = None,
) -> tuple[list[list[dict]], str]:
    """Top-``k`` candidates ``{"id", "path", "emb"}`` (emb = cosine similarity) per row of
    ``df``, best first, plus where they came from: ``"saved"`` when an ``eval-retrieval``
    run of the same encoder already covers every row at depth >= k (no model needed),
    else ``"searched"`` (embeds the titles and searches the index again). ``queries``
    replaces the titles that are embedded (English titles) and ``run_table`` the saved run
    to reuse (``<table>-en``). ``descriptions`` ("english" / "original"): reuse the saved run
    only if its descriptions were the same (runs from before English descriptions count as
    "original")."""
    run_table = run_table or index.table
    run = eval_dir / run_table / dataset
    if (run / "predictions.jsonl").exists() and (run / "metrics.json").exists():
        saved_metrics = json.loads((run / "metrics.json").read_text())
        same_encoder = saved_metrics["encoder"] == index.encoder.name
        saved_desc = (saved_metrics.get("translated") or {}).get("descriptions", "original")
        same_text = descriptions is None or saved_desc == descriptions
        saved = {p["row_id"]: p for p in load_predictions(run_table, dataset, eval_dir)}
        ids = df["row_id"].to_list()
        if same_encoder and same_text and all(i in saved and len(saved[i]["pred_ids"]) >= k for i in ids):
            rows = [saved[i] for i in ids]
            return [
                [{"id": a, "path": b, "emb": c} for a, b, c in zip(p["pred_ids"][:k], p["pred_paths"][:k], p["pred_scores"][:k])]
                for p in rows
            ], "saved"
    hits = search_categories(queries or df["title"].to_list(), index, k=k, db_dir=db_dir, encoder=encoder)
    return [[{"id": h["id"], "path": h["path"], "emb": 1 - h["_distance"]} for h in row] for row in hits], "searched"


def rerank_table(table: str, reranker_name: str, alpha: float) -> str:
    """Output name for a reranked run, e.g. ``<table>-rerank-Qwen3-Reranker-0.6B_1a2b3c4d``
    (``-a0.7`` appended when the embedding score is blended in)."""
    return f"{table}-rerank-{reranker_name}" + ("" if alpha == 1 else f"-a{alpha:g}")


def evaluate_rerank(
    dataset: str,
    index: IndexConfig,
    reranker_cfg,
    k: int = 20,
    alphas: Sequence[float] = (1.0,),
    taxonomy: str | Path = GPC_TAXONOMY,
    db_dir: str | Path = LANCEDB_DIR,
    processed_dir: Path = DATA_PROCESSED,
    out_dir: Path | None = EVAL_DIR,
    limit: int | None = None,
    seed: int = 0,
    encoder=None,
    reranker=None,
    translations: dict[str, tuple[str, str]] | None = None,
    desc_translations: dict[tuple[str, str], tuple[str, str, str]] | None = None,
    text: str = "title",
    desc_chars: int = DEFAULT_DESC_CHARS,
    table_suffix: str = "",
) -> list[dict]:
    """Shortlist the top ``k`` with the embedding index, rerank them with a cross-encoder,
    and score the new order with the same metrics as ``evaluate``.

    The final score of a candidate is ``alpha * rerank + (1 - alpha) * cosine``; each alpha
    gives its own result (the reranker runs once). Each is written like ``evaluate``'s
    output to ``out_dir/<rerank_table>/<dataset>/`` (so ``compare`` works on it), with
    the embedding-only scores on the same rows (``embedding_overall``) and the shortlist's
    recall (``recall_ceiling``: reranked acc@1 can't exceed it). Saved ``eval-retrieval``
    predictions are reused as shortlists when they are deep enough (see ``shortlists``).

    ``translations`` (``load_translation_table``) uses English titles throughout: the
    shortlists of the ``--translated`` retrieval run (``<table>-en``), English titles for
    the reranker, and results under ``<table>-en-rerank-...``. ``desc_translations`` as in
    ``evaluate`` (English descriptions too, for ``text="title_desc"``); a saved retrieval run
    is only reused as shortlists if it used the same descriptions.

    ``text="title_desc"`` gives both the shortlists' retrieval run and the reranker
    ``"Title: ...\nDescription: ..."`` (use a reranker config with
    ``INSTRUCTION_TITLE_DESC``); shortlists come from the ``-desc`` retrieval run and results
    go under ``<table>[-en]-desc-rerank-...``.
    """
    from ..reranker import load_reranker

    if k < 2:
        raise ValueError("k must be at least 2 for reranking to change anything")
    if not alphas or any(not 0 <= a <= 1 for a in alphas):
        raise ValueError("alpha must be in [0, 1]")
    ks = [x for x in DEFAULT_KS if x <= k]
    by_id = {c.id: c for c in iter_tree(parse_taxonomy(taxonomy))}
    df = sample(load_eval_set(dataset, processed_dir, with_description=check_mode(text) == "title_desc"), limit, seed)
    unknown = df.filter(~pl.col("gpc_id").is_in(list(by_id)))
    if unknown.height:
        raise ValueError(f"{unknown.height} gold IDs not in {taxonomy}, e.g. {unknown['gpc_id'][0]}")

    titles = df["title"].to_list()
    base_table = run_table(index.table, translations is not None, text)
    descs = df["description"].to_list() if text == "title_desc" else [None] * len(titles)
    _, title_q, desc_q, desc_source = query_texts(titles, descs, text, translations, desc_translations)
    titles_en = [product_text(t, d, text, desc_chars) for t, d in zip(title_q, desc_q)]
    # A sampled rerank reads the sampled retrieval run when there is one, else the full run.
    sampled = base_table + table_suffix
    use_run = sampled if table_suffix and (Path(out_dir or EVAL_DIR) / sampled / dataset / "predictions.jsonl").exists() \
        else base_table
    cands, source = shortlists(dataset, index, df, k, db_dir, out_dir or EVAL_DIR, encoder,
                               queries=titles_en, run_table=use_run,
                               descriptions=desc_source if text == "title_desc" and translations is not None else None)
    reranker = reranker or load_reranker(reranker_cfg)
    flat = reranker.score(
        [t for t, c in zip(titles_en, cands) for _ in c], [x["path"] for c in cands for x in c], show_progress=True
    )
    rr, pos = [], 0
    for c in cands:
        rr.append([float(s) for s in flat[pos : pos + len(c)]])
        pos += len(c)

    golds = df["gpc_id"].to_list()
    gold_cats = [by_id[g] for g in golds]
    emb_scores = [score_row([x["id"] for x in c], g, by_id, ks) for c, g in zip(cands, golds)]
    ceiling = sum(g in {x["id"] for x in c} for c, g in zip(cands, golds)) / max(1, len(golds))
    seen = train_gpc_ids(processed_dir)

    results = []
    for alpha in alphas:
        scores, preds = [], []
        for rec, c, r, en in zip(df.iter_rows(named=True), cands, rr, titles_en, strict=True):
            final = [alpha * s + (1 - alpha) * x["emb"] for x, s in zip(c, r)]
            order = sorted(range(len(c)), key=lambda j: -final[j])  # stable: ties keep the embedding order
            ranked = [c[j]["id"] for j in order]
            s = score_row(ranked, rec["gpc_id"], by_id, ks)
            scores.append(s)
            gold = by_id[rec["gpc_id"]]
            preds.append(
                {
                    "row_id": rec["row_id"],
                    "title": rec["title"],
                    "gold_id": gold.id,
                    "gold_path": SEP.join(gold.path),
                    "gold_rank": s["rank"],
                    "top1_relation": s["relation"],
                    "pred_ids": ranked,
                    "pred_paths": [c[j]["path"] for j in order],
                    "pred_scores": [round(final[j], 6) for j in order],
                    "rerank_scores": [round(r[j], 6) for j in order],
                    "embedding_scores": [round(c[j]["emb"], 6) for j in order],
                    "embedding_ranks": [j + 1 for j in order],
                    **({"title_en": en} if translations is not None and text == "title" else {}),
                    **({"query": en} if text != "title" else {}),
                }
            )
        table = rerank_table(base_table, reranker_cfg.name, alpha) + table_suffix
        head = {
            "dataset": dataset,
            "table": table,
            "encoder": index.encoder.name,
            "model": index.encoder.model,
            "embedding_table": base_table,
            "translated": translations is not None,
            **({"descriptions": desc_source} if text == "title_desc" and translations is not None else {}),
            **({"text": text_info(text, desc_chars, descs)} if text != "title" else {}),
            "reranker": reranker_cfg.to_dict(),
            "reranker_name": reranker_cfg.name,
            "alpha": alpha,
            "shortlist_k": k,
            "shortlist_source": source,
            "recall_ceiling": ceiling,
            "embedding_overall": aggregate(emb_scores, ks),
        }
        metrics = _report(head, scores, gold_cats, ks, seen, limit, seed)
        results.append(_write(metrics, preds, out_dir, table, dataset))
    return results


# --- Blending saved rerank scores ---------------------------------------------------

NORMS = ("none", "minmax")


def _normalize(values: Sequence[float], norm: str) -> list[float]:
    """Per-title rescaling so cosine (~0.3-0.9) and P(yes) (0-1) are comparable."""
    if norm == "none":
        return list(values)
    lo, hi = min(values), max(values)
    return [(v - lo) / (hi - lo) if hi > lo else 0.0 for v in values]


def blend_order(rerank: Sequence[float], emb: Sequence[float], alpha: float, norm: str = "none") -> list[int]:
    """Candidate indices sorted by ``alpha * rerank + (1 - alpha) * cosine``, best first
    (stable, so ties keep the input order)."""
    r, e = _normalize(rerank, norm), _normalize(emb, norm)
    final = [alpha * a + (1 - alpha) * b for a, b in zip(r, e)]
    return sorted(range(len(final)), key=lambda j: -final[j])


def blend(
    table: str,
    dataset: str,
    alphas: Sequence[float],
    norm: str = "none",
    taxonomy: str | Path = GPC_TAXONOMY,
    eval_dir: Path = EVAL_DIR,
) -> dict:
    """Re-rank a saved ``eval-rerank`` run with different blends of its stored reranker and
    cosine scores, without running either model. Returns ``{"n", "k", "norm",
    "results": {alpha: aggregate}}``. Tuning alpha on a test set makes its best score
    optimistic; choose alpha on validation data."""
    if norm not in NORMS:
        raise ValueError(f"norm must be one of {NORMS}")
    if not alphas or any(not 0 <= a <= 1 for a in alphas):
        raise ValueError("alpha must be in [0, 1]")
    preds = load_predictions(table, dataset, eval_dir)
    if not preds or "rerank_scores" not in preds[0]:
        raise ValueError(f"{table}/{dataset} is not an eval-rerank run (no rerank scores saved)")
    by_id = {c.id: c for c in iter_tree(parse_taxonomy(taxonomy))}
    k = min(len(p["pred_ids"]) for p in preds)
    ks = [x for x in DEFAULT_KS if x <= k]
    results = {}
    for alpha in alphas:
        scores = []
        for p in preds:
            order = blend_order(p["rerank_scores"], p["embedding_scores"], alpha, norm)
            scores.append(score_row([p["pred_ids"][j] for j in order], p["gold_id"], by_id, ks))
        results[alpha] = aggregate(scores, ks)
    return {"n": len(preds), "k": k, "norm": norm, "results": results}


def save_blend(
    table: str,
    dataset: str,
    alpha: float,
    norm: str = "none",
    taxonomy: str | Path = GPC_TAXONOMY,
    processed_dir: Path = DATA_PROCESSED,
    eval_dir: Path = EVAL_DIR,
) -> dict:
    """Write one blend of a saved ``eval-rerank`` run as its own result folder
    (``<table>-blend-a<alpha>[-minmax]``), in the usual format, for ``eval-compare``."""
    if norm not in NORMS:
        raise ValueError(f"norm must be one of {NORMS}")
    src = json.loads((eval_dir / table / dataset / "metrics.json").read_text(encoding="utf-8"))
    preds = load_predictions(table, dataset, eval_dir)
    if not preds or "rerank_scores" not in preds[0]:
        raise ValueError(f"{table}/{dataset} is not an eval-rerank run (no rerank scores saved)")
    by_id = {c.id: c for c in iter_tree(parse_taxonomy(taxonomy))}
    ks = [x for x in DEFAULT_KS if x <= min(len(p["pred_ids"]) for p in preds)]
    r_norm, out_scores, out_preds = (lambda v: _normalize(v, norm)), [], []
    for p in preds:
        order = blend_order(p["rerank_scores"], p["embedding_scores"], alpha, norm)
        r, e = r_norm(p["rerank_scores"]), r_norm(p["embedding_scores"])
        ranked = [p["pred_ids"][j] for j in order]
        s = score_row(ranked, p["gold_id"], by_id, ks)
        out_scores.append(s)
        out_preds.append(
            {
                **p,
                "gold_rank": s["rank"],
                "top1_relation": s["relation"],
                "pred_ids": ranked,
                "pred_paths": [p["pred_paths"][j] for j in order],
                "pred_scores": [round(alpha * r[j] + (1 - alpha) * e[j], 6) for j in order],
                "rerank_scores": [p["rerank_scores"][j] for j in order],
                "embedding_scores": [p["embedding_scores"][j] for j in order],
                "embedding_ranks": [p["embedding_ranks"][j] for j in order],
            }
        )
    source_table = src.get("embedding_table", table)
    name = f"{source_table}-rerank-{src.get('reranker_name', 'unknown')}-blend-a{alpha:g}" + ("" if norm == "none" else f"-{norm}")
    head = {k_: v for k_, v in src.items() if k_ not in ("overall", "by_gold_levels", "by_top_level", "by_seen_in_train",
                                                       "created", "k", "limit", "seed", "output_dir")}
    head |= {"table": name, "alpha": alpha, "norm": norm, "blended_from": table}
    gold_cats = [by_id[p["gold_id"]] for p in preds]
    metrics = _report(head, out_scores, gold_cats, ks, train_gpc_ids(processed_dir), src.get("limit"), src.get("seed") or 0)
    return _write(metrics, out_preds, eval_dir, name, dataset)
