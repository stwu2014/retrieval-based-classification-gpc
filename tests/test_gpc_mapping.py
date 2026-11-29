"""Mapping Shopify labels onto the Google Product Taxonomy."""

from __future__ import annotations

import polars as pl
import pytest

from retrieval_based_classification.data.shopify import (
    label_shopify,
    label_split,
    map_labels_to_gpc,
    mapping_stats,
)
from retrieval_based_classification.taxonomy import TaxonomyIndex, parse_taxonomy

TAXONOMY = """\
# Google_Product_Taxonomy_Version: test
1 - Animals & Pet Supplies
2 - Animals & Pet Supplies > Pet Supplies
5 - Animals & Pet Supplies > Pet Supplies > Pet Leashes
8 - Home & Garden
"""


@pytest.fixture
def index(tmp_path) -> TaxonomyIndex:
    path = tmp_path / "taxonomy.txt"
    path.write_text(TAXONOMY, encoding="utf-8")
    return TaxonomyIndex(parse_taxonomy(path))


def test_resolve_exact(index):
    cat, dropped = index.resolve("Animals & Pet Supplies > Pet Supplies > Pet Leashes")
    assert (cat.id, dropped) == (5, 0)


def test_resolve_falls_back_to_deepest_ancestor(index):
    cat, dropped = index.resolve("Animals & Pet Supplies > Pet Supplies > Pet Leashes > Standard Leashes")
    assert (cat.id, dropped) == (5, 1)


def test_resolve_stops_at_renamed_intermediate(index):
    # "Pet Gear" isn't in GPC, so the deeper "Pet Leashes" is not matched by name.
    cat, dropped = index.resolve("Animals & Pet Supplies > Pet Gear > Pet Leashes")
    assert (cat.id, dropped) == (1, 2)


def test_resolve_unknown_root(index):
    assert index.resolve("Services > Repair") == (None, 2)


def test_resolve_accepts_tuple(index):
    assert index.resolve(("Home & Garden",))[0].id == 8


def test_map_labels_to_gpc(index):
    df = pl.DataFrame(
        {
            "product_title": ["a", "b", "c", "d"],
            "ground_truth_category": [
                "Home & Garden",
                "Animals & Pet Supplies > Pet Supplies > Collars",
                "Services > Repair",
                "Home & Garden",
            ],
        }
    )
    out = map_labels_to_gpc(df, index)

    assert out.columns == [*df.columns, "gpc_id", "gpc_path", "gpc_levels_dropped"]
    assert out["gpc_id"].to_list() == [8, 2, None, 8]
    assert out["gpc_path"].to_list() == [
        "Home & Garden",
        "Animals & Pet Supplies > Pet Supplies",
        None,
        "Home & Garden",
    ]
    assert out["gpc_levels_dropped"].to_list() == [0, 1, None, 0]


def test_map_labels_to_gpc_empty(index):
    df = pl.DataFrame({"ground_truth_category": []}, schema={"ground_truth_category": pl.String})
    out = map_labels_to_gpc(df, index)
    assert out.height == 0
    assert out.schema["gpc_id"] == pl.Int64


def test_mapping_stats(index):
    df = map_labels_to_gpc(pl.DataFrame({"ground_truth_category": [
        "Home & Garden", "Animals & Pet Supplies > Pet Supplies > Collars", "Services > Repair",
        "Animals & Pet Supplies > Pet Gear > Pet Leashes", None]}), index)
    s = mapping_stats(df)
    assert (s["rows"], s["exact"], s["via_ancestor"], s["unmapped"]) == (5, 1, 2, 2)
    assert s["exact_share"] == 0.2 and s["levels_dropped"] == {1: 1, 2: 1}


def test_label_split_and_label_shopify_write_the_processed_csv(index, tmp_path):
    import json

    raw, out = tmp_path / "raw", tmp_path / "processed"
    raw.mkdir()
    for split, labels in {"train": ["Home & Garden", "Services > Repair"],
                          "test": ["Animals & Pet Supplies > Pet Supplies > Pet Leashes > Standard Leashes"]}.items():
        pl.DataFrame({
            "product_title": [f"{split} {i}" for i in range(len(labels))],
            "product_description": ["d"] * len(labels),
            "potential_product_categories": [json.dumps(["a", "b"])] * len(labels),
            "ground_truth_brand": ["x"] * len(labels),
            "ground_truth_is_secondhand": [False] * len(labels),
            "ground_truth_category": labels,
        }).write_csv(raw / f"shopify_{split}.csv")

    r = label_split("train", index, raw, out, write=False)
    assert r.path is None and not out.exists() and r.df["gpc_id"].to_list() == [8, None]
    assert r.df["potential_product_categories"].to_list() == [["a", "b"], ["a", "b"]]  # decoded lists

    tax = tmp_path / "taxonomy.txt"
    tax.write_text(TAXONOMY, encoding="utf-8")
    reports = label_shopify(taxonomy=tax, raw_dir=raw, out_dir=out)
    assert set(reports) == {"train", "test"}
    assert reports["test"].stats["via_ancestor"] == 1 and "100.0% via ancestor" in reports["test"].summary()
    written = pl.read_csv(out / "shopify_test_gpc.csv")
    assert written["gpc_id"].to_list() == [5] and written["gpc_levels_dropped"].to_list() == [1]
    assert written["potential_product_categories"].to_list() == ['["a", "b"]']  # JSON again, like data/raw
    assert label_shopify(["train"], tax, raw, out, write=False).keys() == {"train"}
