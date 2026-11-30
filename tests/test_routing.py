"""Oracle L1 routing: gold branch first, lists stay k deep, results named like the retired
eval-route runs. Fake encoder and a temp LanceDB; no model loaded."""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest

from retrieval_based_classification.encoders import EncoderConfig
from retrieval_based_classification.evaluation.metrics import evaluate
from retrieval_based_classification.evaluation.routing import (
    ORACLE_SUFFIX,
    oracle_search,
    routed_order,
    top_k,
)
from retrieval_based_classification.index.tables import IndexConfig, build_taxonomy_index

from test_taxonomy_index import TAXONOMY, FakeEncoder  # tests/ is on sys.path (rootdir import mode)

# TAXONOMY: 1 Animals, 2 Animals > Pet Supplies, 3 ... > Dog Beds, 10 Home, 11 Home > Bedding


def test_top_k_and_routed_order():
    sims = np.array([[0.9, 0.1, 0.5, 0.3]])
    assert top_k(sims, 2).tolist() == [[0, 2]]
    assert top_k(sims, 10).tolist() == [[0, 2, 3, 1]]            # k larger than the columns
    allowed = np.array([[False, True, False, True]])
    assert routed_order(sims, allowed, 4).tolist() == [[3, 1, 0, 2]]   # allowed first, each by similarity


@pytest.fixture
def index_db(tmp_path):
    taxonomy = tmp_path / "taxonomy.txt"
    taxonomy.write_text(TAXONOMY, encoding="utf-8")
    cfg = EncoderConfig(model="org/fake-model", pooling="last", query_prefix="Instruct: x\nQuery:")
    index = IndexConfig(encoder=cfg, table="fake-model-16D-default")
    db = tmp_path / "db"
    build_taxonomy_index(index, taxonomy, db, encoder=FakeEncoder(cfg))
    return index, db, taxonomy, cfg


def test_oracle_search_ranks_the_gold_branch_first(index_db):
    index, db, _, cfg = index_db
    search = oracle_search(index, db, encoder=FakeEncoder(cfg))
    # The fake encoder puts a query equal to a path on that category's vector: flat search would
    # rank Home > Bedding first, but the gold (Dog Beds) is in Animals, so Animals comes first.
    hits = search(["Home > Bedding"], 5, [3])[0]
    assert len(hits) == 5                                          # still k deep
    assert [h["path"].split(" > ")[0] for h in hits[:3]] == ["Animals"] * 3
    assert {h["id"] for h in hits[3:]} == {10, 11}                 # the other branch follows
    assert hits[3]["id"] == 11 and hits[3]["_distance"] == pytest.approx(0, abs=1e-5)
    with pytest.raises(ValueError, match="gold IDs not in table"):
        search(["x"], 5, [999])


def test_evaluate_with_oracle_routing(tmp_path, index_db):
    index, db, taxonomy, cfg = index_db
    processed = tmp_path / "processed"
    processed.mkdir()
    # Row 0's title is the Bedding path but its gold is Dog Beds: flat search ranks Home > Bedding
    # first, the oracle moves the Animals branch ahead of it, so the gold's rank must improve.
    pl.DataFrame({"product_title": ["Home > Bedding", "Animals > Pet Supplies > Dog Beds"],
                  "gpc_id": [3, 3]}).write_csv(processed / "shopify_test_gpc.csv")
    out = tmp_path / "eval"
    run = lambda **kw: evaluate("shopify_test", index, [5], taxonomy, db, processed, out,  # noqa: E731
                                encoder=FakeEncoder(cfg), **kw)
    flat = run()
    routed = run(search=oracle_search(index, db, encoder=FakeEncoder(cfg)), table_suffix=ORACLE_SUFFIX,
                 extra={"routing": {"method": "oracle", "level": 1, "index_table": index.table}})
    assert routed["table"] == "fake-model-16D-default-route-oracle-L1"
    assert routed["routing"] == {"method": "oracle", "level": 1, "index_table": index.table}
    ranks = lambda m: [json.loads(x)["gold_rank"] for x in  # noqa: E731
                       (out / m["table"] / "shopify_test" / "predictions.jsonl").read_text().splitlines()]
    flat_r, routed_r = ranks(flat), ranks(routed)
    assert routed_r[1] == flat_r[1] == 1                          # already right: unchanged
    assert flat_r[0] > 1 and routed_r[0] < flat_r[0]               # gold branch moved ahead of Home
    assert routed_r[0] <= 3                                        # within the 3 Animals categories


def test_retrieval_rejects_unknown_routing():
    from retrieval_based_classification.evaluation import retrieval

    with pytest.raises(ValueError, match="routing"):
        retrieval("unused", routing="router")
