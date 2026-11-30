"""Training groups for fine-tuning the cross-encoder reranker (Qwen3-Reranker).

Built from the same contrastive dataset as the embedder fine-tune
(``train_negatives_en.jsonl``: English title, gold, the LLM's s/c/x negatives,
``levels_dropped``). One **group** per title: the gold plus ~15 negatives, for a
listwise loss (softmax over the group's yes-scores, cross-entropy on the gold):

- ``retriever``: the hardest categories from one or more **miners** (encoder configs whose
  category index exists), i.e. what the reranker reorders at inference. Miners are
  interleaved rank by rank. Mining with the base model as well as the fine-tuned one is
  deliberate: the fine-tuned model saw these train titles, so its own top-k on them is
  easier than on unseen titles (see ``gold_rank_by_miner`` in the summary).
- ``ancestor``: the gold's parent, grandparent, ... (exact labels only), since the reranker
  is asked for the *most specific* category.
- ``llm_s`` / ``llm_c`` / ``llm_x``: the LLM negatives (sibling / cousin / other branch),
  one of each type first.
- ``easy``: a random category from the gold's L1, to keep scores calibrated on obvious
  mismatches.
- ``fill``: further miner candidates when the above run short (duplicates, small branches).

Labels follow the embedder's one-sided masking. A category that may also be correct is
never a negative:

- exact label (``levels_dropped == 0``): the gold's descendants are excluded (a deeper
  category may fit too); ancestors are negatives;
- cut-back label (``levels_dropped > 0``) or unknown: the gold stands in for something
  deeper, so all its ancestors and descendants are excluded.

Rows whose title is brand-only (``lang == "xx"``) are dropped by default, as are titles
that also occur in Shopify test. A seeded share of titles goes to a validation file
(split by English title, so duplicates stay on one side).

Built from ``train_negatives_desc_en.jsonl`` instead, each group also carries the row's
``description`` and ``description_en`` (for a title + description reranker; the miners still
embed the English title only).

Output (``data/processed/rerank/``): ``train_groups.jsonl``, ``val_groups.jsonl`` and
``summary.json``. Each group::

    {"row_id", "title", "title_en", "lang", "levels_dropped", ["description", "description_en",]
     "gold_id", "gold_path",
     "gold_rank": {"<miner table>": rank or null},
     "negatives": [{"id", "path", "source", "rank": {"<miner table>": rank}}, ...]}
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from ..evaluation.metrics import EVAL_DIR, load_eval_set, load_predictions
from ..index.tables import GPC_TAXONOMY, IndexConfig
from ..paths import DATA_PROCESSED, EMBEDDINGS_DIR, LANCEDB_DIR
from ..taxonomy import SEP, Category, iter_tree, parse_taxonomy

RERANK_DIR = DATA_PROCESSED / "rerank"
NEGATIVES_EN = DATA_PROCESSED / "negatives" / "train_negatives_en.jsonl"
LLM_TYPES = ("s", "c", "x")
CHUNK = 1024


@dataclass(frozen=True)
class GroupSpec:
    n_retriever: int = 9
    n_ancestor: int = 2
    n_llm: int = 3
    n_easy: int = 1
    depth: int = 30  # miner candidates considered per title
    skip_top: int = 0  # ignore each miner's first N non-gold candidates (harder-than-top mining)
    val_frac: float = 0.05
    keep_brand_only: bool = False
    seed: int = 0

    def __post_init__(self):
        if min(self.n_retriever, self.n_ancestor, self.n_llm, self.n_easy, self.skip_top) < 0 or self.depth < 1:
            raise ValueError("counts must be >= 0 and depth >= 1")
        if not 0 <= self.val_frac < 1:
            raise ValueError("val_frac must be in [0, 1)")

    @property
    def size(self) -> int:
        return self.n_retriever + self.n_ancestor + self.n_llm + self.n_easy


# --- Taxonomy relations -----------------------------------------------------------------


class Tax:
    def __init__(self, taxonomy: str | Path):
        self.by_id: dict[int, Category] = {c.id: c for c in iter_tree(parse_taxonomy(taxonomy))}
        self.by_path = {c.path: c.id for c in self.by_id.values()}
        self.by_l1: dict[str, list[int]] = {}
        for c in self.by_id.values():
            self.by_l1.setdefault(c.path[0], []).append(c.id)

    def path(self, i: int) -> str:
        return SEP.join(self.by_id[i].path)

    def ancestors(self, i: int) -> list[int]:
        """Parent first, up to the L1."""
        p = self.by_id[i].path
        return [self.by_path[p[:d]] for d in range(len(p) - 1, 0, -1)]

    def descendants(self, i: int) -> set[int]:
        out, stack = set(), list(self.by_id[i].children)
        while stack:
            c = stack.pop()
            out.add(c.id)
            stack.extend(c.children)
        return out

    def excluded(self, gold: int, exact: bool) -> set[int]:
        """Categories that must not be negatives for this gold (see the module docstring)."""
        out = {gold} | self.descendants(gold)
        return out if exact else out | set(self.ancestors(gold))


# --- Mining -----------------------------------------------------------------------------


def mine(index: IndexConfig, titles: list[str], depth: int, db_dir: str | Path = LANCEDB_DIR, encoder=None,
         cache_dir: Path | None = EMBEDDINGS_DIR, cache_tag: str = "-en") -> list[list[int]]:
    """Top ``depth`` category IDs per title from ``index`` (exact, in memory)."""
    from ..index.vectors import LazyEncoder as _LazyEncoder
    from ..index.vectors import embed_titles, load_index_vectors

    ids, _, vectors = load_index_vectors(index, db_dir)
    uniq = sorted(set(titles))
    pos = {t: i for i, t in enumerate(uniq)}
    q = embed_titles(uniq, index, encoder or _LazyEncoder(index.encoder), cache_dir, tag=cache_tag)
    depth = min(depth, len(ids))
    top_u = np.empty((len(uniq), depth), dtype=np.int64)
    for s in range(0, len(uniq), CHUNK):
        sims = q[s : s + CHUNK] @ vectors.T
        part = np.argpartition(-sims, depth - 1, axis=1)[:, :depth]
        order = np.take_along_axis(sims, part, axis=1).argsort(axis=1, kind="stable")[:, ::-1]
        top_u[s : s + CHUNK] = ids[np.take_along_axis(part, order, axis=1)]
    return [top_u[pos[t]].tolist() for t in titles]


# --- One group --------------------------------------------------------------------------


def build_group(row: dict, mined: dict[str, list[int]], tax: Tax, spec: GroupSpec, rng: random.Random) -> dict:
    """The gold and its negatives for one contrastive row; ``mined`` = ``{miner: top ids}``."""
    gold = row["label_id"]
    exact = row.get("levels_dropped") == 0
    banned = tax.excluded(gold, exact)
    chosen: list[tuple[int, str]] = []
    used = set(banned)

    def take(i: int, source: str) -> bool:
        if i in used or i not in tax.by_id:
            return False
        used.add(i)
        chosen.append((i, source))
        return True

    # retriever: interleave miners rank by rank, skipping each miner's first skip_top non-gold hits
    streams = []
    for ranked in mined.values():
        clean = [i for i in ranked if i not in banned]
        streams.append(clean[spec.skip_top :])
    n = 0
    for rank in range(max((len(s) for s in streams), default=0)):
        for s in streams:
            if n < spec.n_retriever and rank < len(s) and take(s[rank], "retriever"):
                n += 1

    if exact:  # ancestors are wrong answers only when the gold is the exact label
        n = 0
        for a in tax.ancestors(gold):
            if n < spec.n_ancestor and take(a, "ancestor"):
                n += 1

    neg = row.get("neg") or {}
    pools = {t: list(neg.get(t) or []) for t in LLM_TYPES}
    n = 0
    while n < spec.n_llm and any(pools.values()):
        for t in LLM_TYPES:  # one of each type per round
            while pools[t] and n < spec.n_llm:
                if take(pools[t].pop(0), f"llm_{t}"):
                    n += 1
                    break

    same_l1 = [i for i in tax.by_l1[tax.by_id[gold].path[0]] if i not in used]
    for i in rng.sample(same_l1, min(spec.n_easy, len(same_l1))):
        take(i, "easy")

    # top up from the remaining miner candidates (including the skipped top ones)
    for ranked in mined.values():
        for i in ranked:
            if len(chosen) >= spec.size:
                break
            take(i, "fill")

    def ranks(i: int) -> dict[str, int | None]:
        return {m: (ranked.index(i) + 1 if i in ranked else None) for m, ranked in mined.items()}

    return {
        "row_id": row.get("row_id"),
        "title": row["title"],
        "title_en": row.get("title_en") or row["title"],
        "lang": row.get("lang"),
        "levels_dropped": row.get("levels_dropped"),
        # carried over when the contrastive dataset has them (*_negatives_desc_en.jsonl), for text="title_desc"
        **{f: row[f] for f in ("description", "description_en") if f in row},
        "gold_id": gold,
        "gold_path": tax.path(gold),
        "gold_rank": ranks(gold),
        "negatives": [{"id": i, "path": tax.path(i), "source": src, "rank": ranks(i)} for i, src in chosen],
    }


def is_val(title_en: str, frac: float, seed: int) -> bool:
    """Stable per-title split (duplicates land on the same side)."""
    h = int(hashlib.sha1(f"{seed}:{title_en}".encode()).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < frac


# --- The whole dataset --------------------------------------------------------------------


def build_rerank_data(
    miners: list[IndexConfig],
    negatives: Path = NEGATIVES_EN,
    out_dir: Path = RERANK_DIR,
    spec: GroupSpec = GroupSpec(),
    taxonomy: str | Path = GPC_TAXONOMY,
    db_dir: str | Path = LANCEDB_DIR,
    processed_dir: Path = DATA_PROCESSED,
    eval_dir: Path = EVAL_DIR,
    cache_dir: Path | None = EMBEDDINGS_DIR,
    encoders: dict[str, object] | None = None,
    limit: int | None = None,
) -> dict:
    """Write train/val groups and a summary (see the module docstring). ``encoders`` maps a
    miner's table to an encoder (tests); ``limit`` uses the first N usable rows."""
    if not miners:
        raise ValueError("give at least one miner (an encoder config with a built index)")
    if not negatives.exists():
        raise FileNotFoundError(f"{negatives} not found; build it in notebooks/llm_translate.ipynb (section 5) or download it: data.hf_data.download_files(['train_negatives_en'])")
    tax = Tax(taxonomy)
    try:
        test_titles = set(load_eval_set("shopify_test", processed_dir)["title"].to_list())
    except FileNotFoundError:
        test_titles = set()

    rows, dropped = [], Counter()
    with negatives.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if "title_en" not in r:
                raise KeyError(f"{negatives.name} has no title_en; use the English file from notebooks/llm_translate.ipynb (section 5)")
            if r["label_id"] not in tax.by_id:
                dropped["gold_not_in_taxonomy"] += 1
            elif r.get("lang") == "xx" and not spec.keep_brand_only:
                dropped["brand_only_title"] += 1
            elif r["title"] in test_titles or r["title_en"] in test_titles:
                dropped["title_in_test"] += 1
            else:
                rows.append(r)
            if limit is not None and len(rows) >= limit:
                break

    queries = [r["title_en"] for r in rows]
    mined_by: dict[str, list[list[int]]] = {}
    for m in miners:
        enc = (encoders or {}).get(m.table)
        mined_by[m.table] = mine(m, queries, spec.depth, db_dir, enc, cache_dir)

    rng = random.Random(spec.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"train": out_dir / "train_groups.jsonl", "val": out_dir / "val_groups.jsonl"}
    counts, sources, sizes = Counter(), Counter(), Counter()
    gold_ranks: dict[str, list[int | None]] = {m: [] for m in mined_by}
    tmp = {k: p.with_suffix(".jsonl.tmp") for k, p in paths.items()}
    with tmp["train"].open("w", encoding="utf-8") as ft, tmp["val"].open("w", encoding="utf-8") as fv:
        for i, r in enumerate(rows):
            g = build_group(r, {m: mined_by[m][i] for m in mined_by}, tax, spec, rng)
            split = "val" if is_val(g["title_en"], spec.val_frac, spec.seed) else "train"
            (fv if split == "val" else ft).write(json.dumps(g, ensure_ascii=False) + "\n")
            counts[split] += 1
            sizes[len(g["negatives"])] += 1
            sources.update(n["source"] for n in g["negatives"])
            for m, rank in g["gold_rank"].items():
                gold_ranks[m].append(rank)
    for k, path in paths.items():
        tmp[k].replace(path)

    def rank_stats(ranks: list[int | None], depth: int | None = spec.depth) -> dict:
        n = len(ranks) or 1
        out = {"rows": len(ranks), "acc@1": sum(r == 1 for r in ranks) / n,
               "recall@20": sum(r is not None and r <= 20 for r in ranks) / n}
        if depth:
            out[f"recall@{depth}"] = sum(r is not None for r in ranks) / n
        return out

    test_ranks = {}
    for m in mined_by:  # the same miner on unseen titles, if that eval was run
        try:
            preds = load_predictions(m + "-en", "shopify_test", eval_dir)
            test_ranks[m] = rank_stats([p["gold_rank"] for p in preds], depth=None)  # saved 20 deep
        except FileNotFoundError:
            test_ranks[m] = None

    summary = {
        "negatives_file": str(negatives),
        "miners": list(mined_by),
        "spec": asdict(spec),
        "rows_used": len(rows),
        "dropped": dict(dropped),
        "groups": dict(counts),
        "negatives_per_group": dict(sorted(sizes.items())),
        "negative_sources": dict(sources.most_common()),
        "exact_labels": sum(r.get("levels_dropped") == 0 for r in rows),
        "gold_rank_by_miner": {m: {"train_titles": rank_stats(v), "test_titles": test_ranks[m]}
                               for m, v in gold_ranks.items()},
        "outputs": {k: str(p) for k, p in paths.items()},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary
