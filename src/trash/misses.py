"""Why does retrieval miss? Sort the titles whose gold isn't in the top ``k`` into causes.

Works on any saved ``eval-retrieval`` / ``eval-rerank`` run (``predictions.jsonl``); no
model is loaded. Each miss gets one **cause** from what the top ``k`` holds, checked in
this order (the first that applies wins):

- ``ancestor_in_top``: a broader category on the gold's path (too broad)
- ``descendant_in_top``: a category under the gold (too specific)
- ``sibling_in_top``: a category with the same parent as the gold
- ``same_l2``: something in the gold's level-2 branch
- ``same_l1``: something in the gold's top-level branch
- ``wrong_branch``: nothing in the gold's top-level branch

The first three are near misses: shortlist expansion along the taxonomy (adding the
children / parent / siblings of top hits) would catch them without retraining.

Misses also get **tags**, which overlap, for rows that are hard or unfixable however
good the model is:

- ``brand_only_title``: the translation job found nothing to translate (code ``xx``;
  brands and model numbers only)
- ``non_english``: the title was translated from another language
- ``label_cut_back``: Shopify's label wasn't in GPC and was mapped to an ancestor
  (``gpc_levels_dropped > 0``); the gold is then broader than the product
- ``gold_unseen_in_train``: the gold category never occurs in Shopify train
- ``gold_depth_le_2``: the gold is a top- or second-level category

For each tag the report gives its share of misses and the miss rate with and without
it, so a tag that is merely common can be told apart from one that causes misses.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .evaluate import EVAL_DIR, load_levels_dropped, load_predictions, train_gpc_ids
from .paths import DATA_PROCESSED
from .taxonomy import SEP, Category, iter_tree, parse_taxonomy
from .taxonomy_index import GPC_TAXONOMY

CAUSES = ("ancestor_in_top", "descendant_in_top", "sibling_in_top", "same_l2", "same_l1", "wrong_branch")
NEAR_MISS = CAUSES[:3]
TAGS = ("brand_only_title", "non_english", "label_cut_back", "gold_unseen_in_train", "gold_depth_le_2")


def miss_cause(gold: Category, cands: list[Category]) -> str:
    """The first cause in ``CAUSES`` that the candidates show (see the module docstring)."""
    g = gold.path
    if any(len(c.path) < len(g) and g[: len(c.path)] == c.path for c in cands):
        return "ancestor_in_top"
    if any(len(c.path) > len(g) and c.path[: len(g)] == g for c in cands):
        return "descendant_in_top"
    if len(g) > 1 and any(c.path != g and c.path[:-1] == g[:-1] for c in cands):
        return "sibling_in_top"
    if len(g) >= 2 and any(c.path[:2] == g[:2] for c in cands):
        return "same_l2"
    if any(c.path[0] == g[0] for c in cands):
        return "same_l1"
    return "wrong_branch"


def _langs(preds: list[dict], translations_dir: Path | None) -> dict[str, str]:
    """``{title: lang}`` from the predictions (``--translated`` runs) or the translation job."""
    if preds and "lang" in preds[0]:
        return {p["title"]: p["lang"] for p in preds if p.get("lang")}
    try:
        from .evaluate import load_translation_table

        return {t: lang for t, (lang, _) in load_translation_table(translations_dir).items()}
    except FileNotFoundError:
        return {}


def analyze_misses(
    table: str,
    dataset: str = "shopify_test",
    k: int = 20,
    taxonomy: str | Path = GPC_TAXONOMY,
    eval_dir: Path = EVAL_DIR,
    processed_dir: Path = DATA_PROCESSED,
    translations_dir: Path | None = None,
    examples: int = 5,
    write: bool = True,
) -> dict:
    """Causes and tags of the misses at ``k`` in a saved run; written to
    ``<eval_dir>/<table>/<dataset>/misses@<k>.json`` unless ``write`` is False."""
    preds = load_predictions(table, dataset, eval_dir)
    depth = min(len(p["pred_ids"]) for p in preds)
    if depth < k:
        raise ValueError(f"{table}/{dataset} was searched {depth} deep; re-run it with --k {k} (or pick k <= {depth})")
    by_id = {c.id: c for c in iter_tree(parse_taxonomy(taxonomy))}
    seen = train_gpc_ids(processed_dir)
    dropped = load_levels_dropped(dataset, processed_dir)
    langs = _langs(preds, translations_dir)

    def tags_of(p: dict) -> set[str]:
        gold, lang = by_id[p["gold_id"]], langs.get(p["title"])
        out = set()
        if lang == "xx":
            out.add("brand_only_title")
        elif lang and lang != "en":
            out.add("non_english")
        if dropped.get(p["row_id"], 0) > 0:
            out.add("label_cut_back")
        if seen is not None and gold.id not in seen:
            out.add("gold_unseen_in_train")
        if len(gold.path) <= 2:
            out.add("gold_depth_le_2")
        return out

    n = len(preds)
    causes: Counter = Counter()
    cause_by_l1: dict[str, Counter] = {}
    tag_rows, tag_misses = Counter(), Counter()
    ex: dict[str, list[dict]] = {c: [] for c in CAUSES}
    misses = 0
    for p in preds:
        tags = tags_of(p)
        tag_rows.update(tags)
        rank = p.get("gold_rank")
        if rank is not None and rank <= k:
            continue
        misses += 1
        tag_misses.update(tags)
        gold = by_id[p["gold_id"]]
        cands = [by_id[c] for c in p["pred_ids"][:k] if c in by_id]
        cause = miss_cause(gold, cands)
        causes[cause] += 1
        cause_by_l1.setdefault(gold.path[0], Counter())[cause] += 1
        if len(ex[cause]) < examples:
            ex[cause].append({
                "row_id": p["row_id"],
                "title": p["title"],
                **({"title_en": p["title_en"]} if p.get("title_en") and p["title_en"] != p["title"] else {}),
                "gold": SEP.join(gold.path),
                "top3": [SEP.join(c.path) for c in cands[:3]],
                "tags": sorted(tags),
            })

    hits = n - misses
    report = {
        "table": table,
        "dataset": dataset,
        "k": k,
        "rows": n,
        f"recall@{k}": hits / n if n else 0.0,
        "misses": misses,
        "causes": {
            c: {"n": causes[c], "share_of_misses": causes[c] / misses if misses else 0.0,
                f"recall@{k}_if_fixed": (hits + causes[c]) / n if n else 0.0}
            for c in CAUSES
        },
        f"recall@{k}_if_near_misses_fixed": (hits + sum(causes[c] for c in NEAR_MISS)) / n if n else 0.0,
        "tags": {
            t: {"rows": tag_rows[t], "misses": tag_misses[t],
                "share_of_misses": tag_misses[t] / misses if misses else 0.0,
                "miss_rate_with": tag_misses[t] / tag_rows[t] if tag_rows[t] else None,
                "miss_rate_without": (misses - tag_misses[t]) / (n - tag_rows[t]) if n - tag_rows[t] else None}
            for t in TAGS
        },
        "by_gold_l1": {
            l1: {"misses": sum(c.values()), **{cause: c[cause] for cause in CAUSES}}
            for l1, c in sorted(cause_by_l1.items(), key=lambda kv: -sum(kv[1].values()))
        },
        "examples": ex,
    }
    if write:
        dest = eval_dir / table / dataset / f"misses@{k}.json"
        dest.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        report["output"] = str(dest)
    return report
