"""Oracle L1 routing: ordering, and an end-to-end run through evaluate() with a fake
encoder and a temp LanceDB (no model loaded)."""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest
from test_taxonomy_index import (  # tests/ is on sys.path (rootdir import mode)
    TAXONOMY,
    FakeEncoder,
)

from retrieval_based_classification.encoders import EncoderConfig
from retrieval_based_classification.evaluate import evaluate
from retrieval_based_classification.routing import oracle_search, routed_order
from retrieval_based_classification.taxonomy_index import (
    IndexConfig,
    build_taxonomy_index,
)

# TAXONOMY: 1 Animals, 2 Animals > Pet Supplies, 3 ... > Dog Beds, 10 Home, 11 Home > Bedding


def test_routed_order_allowed_first_then_rest():
    sims = np.array([[0.9, 0.1, 0.5, -0.2]])
    allowed = np.array([[False, True, False, True]])
    assert routed_order(sims, allowed, 4).tolist() == [[1, 3, 0, 2]]  # allowed by cosine, then the rest
    assert routed_order(sims, allowed, 10).tolist() == [[1, 3, 0, 2]]  # k capped at the number of categories
    assert routed_order(sims, allowed, 1).tolist() == [[1]]


def test_oracle_routing_end_to_end(tmp_path):
    taxonomy = tmp_path / "taxonomy.txt"
    taxonomy.write_text(TAXONOMY, encoding="utf-8")
    cfg = EncoderConfig(model="org/fake-model", pooling="last", query_prefix="Instruct: x\nQuery:")
    index = IndexConfig(encoder=cfg, table="fake-model-16D-default")
    db = tmp_path / "db"
    build_taxonomy_index(index, taxonomy, db, encoder=FakeEncoder(cfg))
    processed = tmp_path / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({
        "product_title": ["Animals > Pet Supplies > Dog Beds", "Home > Bedding"],
        "gpc_id": [3, 1],  # the second title sits exactly on Home > Bedding but is labelled Animals
    }).write_csv(processed / "shopify_test_gpc.csv")

    flat = evaluate("shopify_test", index, [1, 5], taxonomy, db, processed, None, encoder=FakeEncoder(cfg))
    search = oracle_search(index, db, encoder=FakeEncoder(cfg), cache_dir=tmp_path / "emb")
    m = evaluate("shopify_test", index, [1, 5], taxonomy, db, processed, tmp_path / "eval", search=search,
                 table_suffix="-route-oracle-L1", extra={"routing": {"method": "oracle"}})

    assert m["table"] == "fake-model-16D-default-route-oracle-L1" and m["routing"] == {"method": "oracle"}
    assert m["overall"]["level1_acc@1"] == 1.0  # the top hit is always in the gold L1
    assert flat["overall"]["level1_acc@1"] == 0.5  # flat search puts the second title in Home
    out = tmp_path / "eval" / m["table"] / "shopify_test"
    preds = [json.loads(x) for x in (out / "predictions.jsonl").read_text().splitlines()]
    assert set(preds[1]["pred_ids"][:3]) == {1, 2, 3} and set(preds[1]["pred_ids"][3:]) == {10, 11}  # Animals first
    assert len(preds[1]["pred_ids"]) == 5  # still k deep
    assert all(-1.0 <= s <= 1.0 + 1e-6 for s in preds[1]["pred_scores"])  # raw cosines, not the routing bonus
    assert preds[0]["gold_rank"] == 1


def test_soft_key_and_top_k():
    from retrieval_based_classification.routing import soft_key, top_k

    sims = np.array([[0.9, 0.8, 0.1]])
    probs = np.array([[0.01, 0.99, 0.99]])  # router: column 0's L1 is unlikely
    assert top_k(soft_key(sims, probs, 0.0), 3).tolist() == [[0, 1, 2]]  # lam 0 = flat
    assert top_k(soft_key(sims, probs, 0.1), 3).tolist() == [[1, 0, 2]]  # 0.9 - 0.46 < 0.8 - 0.001
    assert np.isfinite(soft_key(sims, np.zeros_like(sims), 1.0)).all()  # zero probabilities are floored


def test_router_routing_end_to_end(tmp_path):
    from retrieval_based_classification.routing import router_search

    taxonomy = tmp_path / "taxonomy.txt"
    taxonomy.write_text(TAXONOMY, encoding="utf-8")
    cfg = EncoderConfig(model="org/fake-model", pooling="last", query_prefix="Instruct: x\nQuery:")
    index = IndexConfig(encoder=cfg, table="fake-model-16D-default")
    db = tmp_path / "db"
    build_taxonomy_index(index, taxonomy, db, encoder=FakeEncoder(cfg))
    processed = tmp_path / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({
        "product_title": ["Animals > Pet Supplies > Dog Beds", "Home > Bedding"],
        "gpc_id": [3, 1],  # the second sits on Home > Bedding but is labelled Animals
    }).write_csv(processed / "shopify_test_gpc.csv")
    l1s = ["Animals", "Home"]
    # Rows listed in reverse order: probabilities must be matched by row_id, not by position.
    probs = (np.array([1, 0]), l1s, np.array([[0.8, 0.2], [0.9, 0.1]], dtype=np.float32))  # router says Animals

    def run(**kw):
        search = router_search(index, [probs], db_dir=db, encoder=FakeEncoder(cfg), cache_dir=tmp_path / "emb", **kw)
        return evaluate("shopify_test", index, [1, 5], taxonomy, db, processed, None, search=search, table_suffix="-r")

    assert run(lam=0.0)["overall"]["level1_acc@1"] == 0.5  # flat: second title lands in Home
    assert run(top_m=1)["overall"]["level1_acc@1"] == 1.0  # hard: Animals first
    assert run(top_m=2)["overall"]["level1_acc@1"] == 0.5  # both L1s allowed = flat
    assert run(lam=10.0)["overall"]["level1_acc@1"] == 1.0  # a strong bias acts like a filter

    with pytest.raises(ValueError, match="exactly one"):
        router_search(index, [probs], db_dir=db)
    bad = (np.array([0]), l1s, np.array([[0.5, 0.5]], dtype=np.float32))  # row 1 missing
    search = router_search(index, [bad], lam=1.0, db_dir=db, encoder=FakeEncoder(cfg), cache_dir=tmp_path / "emb")
    with pytest.raises(ValueError, match="no router probabilities"):
        evaluate("shopify_test", index, [1, 5], taxonomy, db, processed, None, search=search)
    two = router_search(index, [probs, probs], lam=1.0, db_dir=db, encoder=FakeEncoder(cfg), cache_dir=tmp_path / "emb")
    assert len(two(["Home > Bedding"], 3, [1], [1])[0]) == 3  # averaged runs, still k deep
