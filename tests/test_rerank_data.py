"""Reranker training groups: label rules (what may be a negative), source mix, splits and
the summary. Fake encoder and a temp LanceDB; no model loaded."""

from __future__ import annotations

import json
import random

import polars as pl
import pytest
from test_taxonomy_index import (
    FakeEncoder,  # tests/ is on sys.path (rootdir import mode)
)

from retrieval_based_classification.encoders import EncoderConfig
from retrieval_based_classification.data.rerank import (
    GroupSpec,
    Tax,
    build_group,
    build_rerank_data,
    is_val,
)
from retrieval_based_classification.index.tables import (
    IndexConfig,
    build_taxonomy_index,
)

TAX = """\
# Google_Product_Taxonomy_Version: 2021-09-21
1 - Animals
2 - Animals > Pet Supplies
3 - Animals > Pet Supplies > Dog Beds
4 - Animals > Pet Supplies > Dog Beds > Orthopedic Dog Beds
5 - Animals > Pet Supplies > Cat Beds
6 - Animals > Pet Supplies > Bird Cages
7 - Animals > Live Animals
10 - Home
11 - Home > Bedding
12 - Home > Decor
"""


@pytest.fixture
def tax(tmp_path):
    p = tmp_path / "taxonomy.txt"
    p.write_text(TAX, encoding="utf-8")
    return p


def row(gold=3, dropped=0, neg=None, title="dog bed", lang="en"):
    return {"row_id": 0, "title": title, "title_en": title, "lang": lang, "label_id": gold,
            "levels_dropped": dropped, "neg": neg or {"s": [5, 6], "c": [11], "x": [12]}}


def test_tax_relations(tax):
    t = Tax(tax)
    assert t.ancestors(4) == [3, 2, 1] and t.descendants(2) == {3, 4, 5, 6}
    assert t.excluded(3, exact=True) == {3, 4}  # gold + descendants
    assert t.excluded(3, exact=False) == {3, 4, 2, 1}  # + ancestors for cut-back labels


def test_group_exact_label(tax):
    t = Tax(tax)
    spec = GroupSpec(n_retriever=2, n_ancestor=2, n_llm=3, n_easy=1)
    mined = {"ft": [3, 4, 5, 2, 11, 6], "base": [11, 12, 3, 7]}
    g = build_group(row(), mined, t, spec, random.Random(0))
    ids = [n["id"] for n in g["negatives"]]
    src = {n["id"]: n["source"] for n in g["negatives"]}
    assert 3 not in ids and 4 not in ids  # gold and its descendant are never negatives
    assert ids[:2] == [5, 11] and src[5] == src[11] == "retriever"  # interleaved: ft #1 (after 3, 4), base #1
    assert src[2] == "ancestor" and src[1] == "ancestor"  # parent, grandparent
    assert {src[i] for i in (6, 12)} == {"llm_s", "llm_x"}  # 5 and 11 already used: next s, then x
    assert src[7] == "easy"  # the only unused Animals category
    assert len(ids) == len(set(ids)) == 7  # one short of spec.size: the LLM pools and mined lists ran dry
    assert g["gold_rank"] == {"ft": 1, "base": 3} and g["negatives"][0]["rank"] == {"ft": 3, "base": None}
    assert g["gold_path"] == "Animals > Pet Supplies > Dog Beds"


def test_group_cut_back_label_and_fill(tax):
    t = Tax(tax)
    spec = GroupSpec(n_retriever=1, n_ancestor=2, n_llm=1, n_easy=0)
    g = build_group(row(dropped=1, neg={"s": [2], "c": [], "x": []}), {"ft": [2, 1, 3, 5, 6, 7]}, t, spec,
                    random.Random(0))
    ids = [n["id"] for n in g["negatives"]]
    assert not {1, 2, 3, 4} & set(ids)  # ancestors and descendants excluded for a cut-back label
    assert [n["source"] for n in g["negatives"]] == ["retriever", "fill", "fill"]  # LLM neg was the parent
    assert ids == [5, 6, 7]  # short group: fill only draws from the mined lists


def test_skip_top_and_split():
    t_spec = GroupSpec(skip_top=1)
    assert t_spec.size == 15
    with pytest.raises(ValueError):
        GroupSpec(val_frac=1.0)
    titles = [f"t{i}" for i in range(2000)]
    share = sum(is_val(x, 0.05, 0) for x in titles) / len(titles)
    assert 0.03 < share < 0.07 and is_val("a", 0.05, 0) == is_val("a", 0.05, 0)


def test_build_rerank_data_end_to_end(tmp_path, tax):
    cfg = EncoderConfig(model="org/fake-model", pooling="last", query_prefix="Instruct: x\nQuery:")
    index = IndexConfig(encoder=cfg, table="fake-model-16D-default")
    db = tmp_path / "db"
    build_taxonomy_index(index, tax, db, encoder=FakeEncoder(cfg))
    processed = tmp_path / "processed"
    processed.mkdir()
    pl.DataFrame({"product_title": ["in test"], "gpc_id": [3]}).write_csv(processed / "shopify_test_gpc.csv")
    neg = tmp_path / "train_negatives_en.jsonl"
    rows = [row(title=f"title {i}") for i in range(40)]
    rows += [row(title="brand", lang="xx"), row(title="in test"), row(gold=999)]
    neg.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    out = tmp_path / "rerank"
    s = build_rerank_data([index], neg, out, GroupSpec(depth=8, val_frac=0.2), tax, db, processed,
                          eval_dir=tmp_path / "eval", cache_dir=tmp_path / "emb",
                          encoders={index.table: FakeEncoder(cfg)})
    assert s["rows_used"] == 40
    assert s["dropped"] == {"brand_only_title": 1, "title_in_test": 1, "gold_not_in_taxonomy": 1}
    assert s["groups"]["train"] + s["groups"]["val"] == 40 and s["groups"]["val"] > 0
    assert s["gold_rank_by_miner"][index.table]["test_titles"] is None  # no saved test run
    assert 0 <= s["gold_rank_by_miner"][index.table]["train_titles"]["recall@8"] <= 1
    groups = [json.loads(x) for x in (out / "train_groups.jsonl").read_text().splitlines()]
    assert all(g["gold_id"] == 3 and not {3, 4} & {n["id"] for n in g["negatives"]} for g in groups)
    assert set(s["negative_sources"]) <= {"retriever", "ancestor", "llm_s", "llm_c", "llm_x", "easy", "fill"}
    assert not list(out.glob("*.tmp"))
    with pytest.raises(KeyError, match="title_en"):
        bad = tmp_path / "bad.jsonl"
        bad.write_text(json.dumps({"title": "x", "label_id": 3}) + "\n")
        build_rerank_data([index], bad, out, GroupSpec(), tax, db, processed, cache_dir=tmp_path / "emb",
                          encoders={index.table: FakeEncoder(cfg)})


def test_group_carries_descriptions(tax):
    t = Tax(tax)
    spec = GroupSpec(n_retriever=2, n_ancestor=2, n_llm=3, n_easy=1)
    mined = {"ft": [5, 11, 2]}
    plain = build_group(row(), mined, t, spec, random.Random(0))
    assert "description" not in plain and "description_en" not in plain   # title-only data: unchanged
    with_desc = build_group({**row(), "description": "Ein weiches Bett", "description_en": "A soft bed"},
                            mined, t, spec, random.Random(0))
    assert (with_desc["description"], with_desc["description_en"]) == ("Ein weiches Bett", "A soft bed")
    assert with_desc["negatives"] == plain["negatives"]
