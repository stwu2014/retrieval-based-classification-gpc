"""Map Shopify product labels onto the Google Product Category (GPC) taxonomy.

Shopify's ``ground_truth_category`` uses Shopify's Standard Product Taxonomy, which is
built on GPC but goes deeper and adds a few top-level categories of its own. Roughly
half the labels match a GPC path exactly; most of the rest add one or two levels below
an existing GPC node. Each label is mapped to its deepest GPC ancestor-or-self.

Labels under Shopify-only roots (Services, Product Add-Ons, Gift Cards, Bundles,
Uncategorized) have no GPC equivalent and get null GPC columns.

Notebook use::

    reports = label_shopify()                    # every split: data/raw -> data/processed
    reports["test"].stats                        # rows, exact / via-ancestor / unmapped shares
    df = reports["train"].df                     # the labelled rows
    df = map_labels_to_gpc(my_df, load_gpc_index())   # any frame with ground_truth_category
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from ...paths import DATA_PROCESSED, DATA_RAW
from ...taxonomy import SEP, TaxonomyIndex, parse_taxonomy

GPC_TAXONOMY = DATA_RAW / "google_product_taxonomy.txt"

GPC_SCHEMA = {
    "gpc_id": pl.Int64,
    "gpc_path": pl.String,
    "gpc_levels_dropped": pl.Int64,
}


def load_gpc_index(path: str | Path = GPC_TAXONOMY) -> TaxonomyIndex:
    return TaxonomyIndex(parse_taxonomy(path))


def map_labels_to_gpc(
    df: pl.DataFrame,
    index: TaxonomyIndex,
    label_col: str = "ground_truth_category",
) -> pl.DataFrame:
    """Add GPC columns for ``label_col``.

    - ``gpc_id``: GPC category id (null if unmappable)
    - ``gpc_path``: GPC path joined with " > " (null if unmappable)
    - ``gpc_levels_dropped``: trailing Shopify levels removed to reach GPC; 0 = exact
      match, null if unmappable
    """
    cache: dict[str, dict] = {}
    rows = []
    for label in df[label_col].to_list():
        if label not in cache:
            cat, dropped = index.resolve(label) if label is not None else (None, 0)
            cache[label] = (
                {"gpc_id": cat.id, "gpc_path": SEP.join(cat.path), "gpc_levels_dropped": dropped}
                if cat is not None
                else {"gpc_id": None, "gpc_path": None, "gpc_levels_dropped": None}
            )
        rows.append(cache[label])
    return df.hstack(pl.DataFrame(rows, schema=GPC_SCHEMA))


def mapping_stats(df: pl.DataFrame) -> dict:
    """How the labels mapped: counts and shares of exact matches, matches via an ancestor
    (Shopify went deeper than GPC), and unmapped rows (Shopify-only roots or no label), plus
    the distribution of levels dropped."""
    n = df.height
    exact = int((df["gpc_levels_dropped"] == 0).sum())
    unmapped = int(df["gpc_id"].null_count())
    via_ancestor = n - exact - unmapped
    dropped = df.filter(pl.col("gpc_levels_dropped") > 0)["gpc_levels_dropped"].value_counts(sort=True)
    return {
        "rows": n,
        "exact": exact,
        "via_ancestor": via_ancestor,
        "unmapped": unmapped,
        "exact_share": exact / n if n else 0.0,
        "via_ancestor_share": via_ancestor / n if n else 0.0,
        "unmapped_share": unmapped / n if n else 0.0,
        "levels_dropped": {int(k): int(v) for k, v in dropped.iter_rows()},
    }


@dataclass
class LabelReport:
    split: str
    df: pl.DataFrame          # the split with gpc_id / gpc_path / gpc_levels_dropped added
    stats: dict               # ``mapping_stats``
    path: Path | None         # where it was written (None if write=False)

    def summary(self) -> str:
        s = self.stats
        return (f"{self.split}: {s['rows']} rows, {s['exact_share']:.1%} exact, {s['via_ancestor_share']:.1%} via "
                f"ancestor, {s['unmapped_share']:.1%} unmapped" + (f" -> {self.path}" if self.path else ""))


def label_split(
    split: str,
    index: TaxonomyIndex | None = None,
    raw_dir: Path = DATA_RAW,
    out_dir: Path = DATA_PROCESSED,
    write: bool = True,
) -> LabelReport:
    """Read the downloaded Shopify ``split`` (data/raw/shopify_<split>.csv), add the GPC
    columns and, with ``write``, save ``out_dir/shopify_<split>_gpc.csv`` (list columns as
    JSON, like the raw CSV) for the rest of the project to read."""
    from ..base import encode_list_columns
    from .loaders import load_shopify_config, read_shopify_csv

    cfg = load_shopify_config()
    df = map_labels_to_gpc(read_shopify_csv(split, raw_dir), index or load_gpc_index())
    path = None
    if write:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"shopify_{split}_gpc.csv"
        encode_list_columns(df, cfg.list_columns).write_csv(path)
    return LabelReport(split, df, mapping_stats(df), path)


def label_shopify(
    splits: Sequence[str] | None = None,
    taxonomy: str | Path = GPC_TAXONOMY,
    raw_dir: Path = DATA_RAW,
    out_dir: Path = DATA_PROCESSED,
    write: bool = True,
) -> dict[str, LabelReport]:
    """``label_split`` for each split (default: all in configs/data/shopify.yaml), sharing
    one taxonomy lookup."""
    from .loaders import load_shopify_config

    index = load_gpc_index(taxonomy)
    return {name: label_split(name, index, raw_dir, out_dir, write)
            for name in (splits or load_shopify_config().splits)}
