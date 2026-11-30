"""Two-stage retrieval through LanceDB: policy helpers, the l1 column migration, and
end-to-end runs that must match the in-memory routed search. Fake encoder, temp LanceDB."""

from __future__ import annotations

import lancedb
import numpy as np
import polars as pl
import pytest
from test_taxonomy_index import (  # tests/ is on sys.path (rootdir import mode)
    TAXONOMY,
    FakeEncoder,
)

from retrieval_based_classification.encoders import EncoderConfig
from retrieval_based_classification.evaluate import evaluate
from retrieval_based_classification.router import (
    RouterSpec,
    evaluate_router,
    load_router_probs,
)
from retrieval_based_classification.routing import router_search
from retrieval_based_classification.taxonomy_index import (
    IndexConfig,
    build_taxonomy_index,
    ensure_l1_column,
    search_categories,
    sql_in,
)
from retrieval_based_classification.twostage import (
    TwoStagePolicy,
    allocate_slots,
    build_router_table,
    choose_l1s,
    fill_merge,
    fill_split,
    router_table_name,
    two_stage_search,
    vote,
)

# TAXONOMY: 1 Animals, 2 Animals > Pet Supplies, 3 ... > Dog Beds, 10 Home, 11 Home > Bedding


def test_policy_helpers():
    assert TwoStagePolicy().name == "2stage-split-m3-p0.05-s2"
    assert TwoStagePolicy(fill="merge", lam=0.1, flat_below=0.3, neighbors=50).name == "2stage-merge0.1-m3-p0.05-f0.3-knn50-t0.05"
    with pytest.raises(ValueError):
        TwoStagePolicy(fill="vote")

    p = vote(np.array([0, 0, 1]), np.array([0.9, 0.9, 0.1]), 3, temperature=0.05)
    assert p.sum() == pytest.approx(1) and p[0] > 0.99 and p[2] == 0
    assert vote(np.array([], dtype=int), np.array([]), 3, 0.05).sum() == 0

    p = np.array([0.6, 0.3, 0.07, 0.03])
    assert choose_l1s(p, TwoStagePolicy(top_m=3, min_prob=0.05)) == [0, 1, 2]
    assert choose_l1s(p, TwoStagePolicy(top_m=3, min_prob=0.1)) == [0, 1]
    assert choose_l1s(p, TwoStagePolicy(top_m=2, min_prob=0.0)) == [0, 1]
    assert choose_l1s(p, TwoStagePolicy(flat_below=0.7)) is None  # unsure router: flat search
    assert choose_l1s(np.zeros(3), TwoStagePolicy(top_m=2, min_prob=0)) == [0, 1]  # ties: L1 order

    assert allocate_slots(np.array([1.0]), 20, 2) == [20]
    assert allocate_slots(np.array([0.6, 0.3, 0.1]), 20, 2) == [11, 6, 3]  # 2 each + 14 split 8.4/4.2/1.4, largest remainder
    assert sum(allocate_slots(np.array([0.5, 0.5, 0.0]), 7, 3)) == 7
    assert allocate_slots(np.array([0.0, 0.0]), 4, 0) == [2, 2]


def test_fill():
    h = lambda i, d: {"id": i, "_distance": d}
    a = [h(1, 0.1), h(2, 0.2), h(3, 0.3)]
    b = [h(4, 0.15), h(5, 0.5)]
    assert [x["id"] for x in fill_split([a, b], [1, 2], 3)] == [1, 4, 5]  # slots, then by cosine
    assert [x["id"] for x in fill_split([a, b[:0]], [1, 2], 3)] == [1, 2, 3]  # unfilled slots go to leftovers
    assert [x["id"] for x in fill_merge([a, b], [0.9, 0.1], 0.0, 3)] == [1, 4, 2]  # lam 0 = by cosine
    assert [x["id"] for x in fill_merge([a, b], [0.9, 0.1], 1.0, 3)] == [1, 2, 3]  # router pulls a up


@pytest.fixture
def s(tmp_path):
    taxonomy = tmp_path / "taxonomy.txt"
    taxonomy.write_text(TAXONOMY, encoding="utf-8")
    cfg = EncoderConfig(model="org/fake-model", pooling="last", query_prefix="Instruct: x\nQuery:")
    index = IndexConfig(encoder=cfg, table="fake-model-16D-default")
    db = tmp_path / "db"
    build_taxonomy_index(index, taxonomy, db, encoder=FakeEncoder(cfg))
    processed = tmp_path / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({
        "product_title": ["Animals > Pet Supplies > Dog Beds", "Home > Bedding", "Home", "kibble"],
        "gpc_id": [3, 11, 2, 1],
    }).write_csv(processed / "shopify_test_gpc.csv")
    pl.DataFrame({
        "product_title": ["Animals > Pet Supplies", "Animals > Pet Supplies > Dog Beds", "Home > Bedding", "Home", "kibble"],
        "gpc_id": [2, 3, 11, 1, 10],
    }).write_csv(processed / "shopify_train_gpc.csv")
    return {"taxonomy": taxonomy, "cfg": cfg, "index": index, "db": db, "processed": processed,
            "cache": tmp_path / "emb", "out": tmp_path / "eval"}


def setup(s):
    return build_router_table(s["index"], None, s["taxonomy"], s["db"], s["processed"],
                              encoder=FakeEncoder(s["cfg"]), cache_dir=s["cache"])


def run(s, policy, **kw):
    search = two_stage_search(s["index"], policy, False, s["taxonomy"], s["db"], FakeEncoder(s["cfg"]), s["cache"])
    m = evaluate("shopify_test", s["index"], [1, 5], s["taxonomy"], s["db"], s["processed"], s["out"], search=search,
                 table_suffix="-route-" + policy.name, **kw)
    return m, search.stats


def preds(s, table):
    import json

    path = s["out"] / table / "shopify_test" / "predictions.jsonl"
    return [json.loads(x)["pred_ids"] for x in path.read_text().splitlines()]


def test_l1_column_and_filtered_search(s):
    db = lancedb.connect(str(s["db"]))
    t = db.open_table(s["index"].table)
    assert "l1" in t.schema.names  # new tables have it
    old = t.to_arrow().drop_columns(["l1"])
    db.create_table(s["index"].table, data=old, mode="overwrite")  # a table from before the column
    with pytest.raises(ValueError, match="no l1 column"):
        search_categories(["Home"], s["index"], 5, s["db"], FakeEncoder(s["cfg"]), where=sql_in("l1", ["Home"]))
    assert ensure_l1_column(s["index"], s["db"]) is True and ensure_l1_column(s["index"], s["db"]) is False
    after = db.open_table(s["index"].table).to_arrow()
    assert dict(zip(after["id"].to_pylist(), after["l1"].to_pylist())) == {1: "Animals", 2: "Animals", 3: "Animals", 10: "Home", 11: "Home"}
    assert after["vector"].to_pylist() == old["vector"].to_pylist()  # vectors untouched
    hits = search_categories(["Animals"], s["index"], 5, s["db"], FakeEncoder(s["cfg"]), where=sql_in("l1", ["Home"]))[0]
    assert {h["id"] for h in hits} == {10, 11}
    assert sql_in("l1", ["it's"]) == "l1 IN ('it''s')"


def test_router_table(s):
    with pytest.raises(FileNotFoundError, match="index-router"):
        two_stage_search(s["index"], TwoStagePolicy(), False, s["taxonomy"], s["db"], FakeEncoder(s["cfg"]), s["cache"])
    r = setup(s)
    assert r["router_table"] == router_table_name(s["index"], False) == "fake-model-16D-default-train-titles"
    assert r["rows"] == 5 and r["l1_counts"] == {"Animals": 3, "Home": 2}
    rows = lancedb.connect(str(s["db"])).open_table(r["router_table"]).to_arrow()
    assert rows["l1"].to_pylist() == ["Animals", "Animals", "Home", "Animals", "Home"]
    with pytest.raises(FileExistsError):
        setup(s)


def test_two_stage_matches_in_memory_routing(s):
    setup(s)
    # in-memory: knn router (same neighbours and temperature) + hard top-m
    evaluate_router("shopify_test", s["index"], RouterSpec("knn", neighbors=2), s["taxonomy"], s["db"], s["processed"],
                    s["out"], encoder=FakeEncoder(s["cfg"]), cache_dir=s["cache"])
    probs = load_router_probs("fake-model-16D-default-router-knn2-t0.05", "shopify_test", s["out"])
    for m in (1, 2):
        mem = router_search(s["index"], [probs], top_m=m, db_dir=s["db"], encoder=FakeEncoder(s["cfg"]), cache_dir=s["cache"])
        evaluate("shopify_test", s["index"], [1, 5], s["taxonomy"], s["db"], s["processed"], s["out"], search=mem,
                 table_suffix=f"-mem-top{m}")
        policy = TwoStagePolicy(top_m=m, min_prob=0.0, fill="merge", lam=0.0, neighbors=2)
        m2, stats = run(s, policy)
        assert preds(s, m2["table"]) == preds(s, f"fake-model-16D-default-mem-top{m}")
        assert all(len(p) == 5 for p in preds(s, m2["table"]))  # padded to k from the other L1
        assert stats["mean_l1s_searched"] == m and stats["fallback_flat"] == 0
    assert stats["gold_l1_searched"] == 1.0  # both L1s searched


def test_split_fallback_and_stats(s):
    setup(s)
    flat = evaluate("shopify_test", s["index"], [1, 5], s["taxonomy"], s["db"], s["processed"], s["out"],
                    encoder=FakeEncoder(s["cfg"]))
    m, stats = run(s, TwoStagePolicy(flat_below=1.0, temperature=1.0))  # never confident enough: always flat
    assert stats["fallback_flat"] == 4 and stats["gold_l1_searched"] == 1.0
    assert preds(s, m["table"]) == preds(s, flat["table"])

    m, stats = run(s, TwoStagePolicy(top_m=1, neighbors=1))
    assert stats["l1s_searched"] == {"1": 4} and stats["padded_rows"] == 4  # one L1 holds < 5 categories
    assert 0 <= stats["router_acc@1"] <= 1 and set(stats["ms_per_title"]) >= {"router", "leaf_search", "fill"}
    assert m["overall"]["n"] == 4
