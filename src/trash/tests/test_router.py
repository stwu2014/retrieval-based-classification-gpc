"""L1 routers (leaf / knn / probe): the probability helpers, scoring, and an end-to-end run
with a fake encoder and a temp LanceDB (no model loaded)."""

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
from retrieval_based_classification.router import (
    RouterSpec,
    evaluate_router,
    knn_probs,
    leaf_probs,
    load_router_probs,
    score_router,
)
from retrieval_based_classification.taxonomy_index import (
    IndexConfig,
    build_taxonomy_index,
)

# TAXONOMY: 1 Animals, 2 Animals > Pet Supplies, 3 ... > Dog Beds, 10 Home, 11 Home > Bedding


def test_spec_names_and_validation():
    assert RouterSpec("knn").name == "router-knn20-t0.05"
    assert RouterSpec("leaf", temperature=0.1).name == "router-leaf-t0.1"
    assert RouterSpec("probe").name == "router-probe" and RouterSpec("probe", C=10).name == "router-probe-C10"
    with pytest.raises(ValueError):
        RouterSpec("vote")
    with pytest.raises(ValueError):
        RouterSpec("knn", neighbors=0)


def test_knn_and_leaf_probs():
    train = np.array([[1, 0], [0.9, 0.1], [0, 1]], dtype=np.float32)
    y = np.array([0, 0, 1])
    p = knn_probs(np.array([[1, 0], [0, 1]], dtype=np.float32), train, y, 3, neighbors=2, temperature=0.05)
    assert p.shape == (2, 3) and np.allclose(p.sum(1), 1)
    assert p[0].argmax() == 0 and p[0, 0] == pytest.approx(1.0) and p[0, 2] == 0  # both neighbours are L1 0
    assert p[1].argmax() == 1
    # neighbours capped at the train size
    assert np.allclose(knn_probs(train[:1], train, y, 3, neighbors=50, temperature=1).sum(1), 1)

    vectors = np.array([[1, 0], [0.8, 0.6], [0, 1]], dtype=np.float32)
    col_l1 = np.array([0, 0, 1])
    lp = leaf_probs(np.array([[0, 1]], dtype=np.float32), vectors, col_l1, 3, 0.05)
    assert lp[0].argmax() == 1 and lp[0, 2] == pytest.approx(0, abs=1e-6)  # an L1 with no categories gets 0


def test_score_router():
    probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6], [0.5, 0.4, 0.1]], dtype=np.float32)
    gold = np.array([0, 1, 1])
    m = score_router(probs, gold, ["A", "B", "C"], ks=(1, 2, 3, 5))
    assert m["n"] == 3 and "acc@5" not in m  # only 3 L1s
    assert m["acc@1"] == pytest.approx(1 / 3) and m["acc@2"] == pytest.approx(1.0) and m["acc@3"] == 1.0
    assert m["mrr"] == pytest.approx((1 + 0.5 + 0.5) / 3)
    assert m["nll"] == pytest.approx(-np.log([0.7, 0.3, 0.4]).mean(), rel=1e-5)
    assert m["per_l1"]["B"] == {"n": 2, "acc@1": 0.0, "acc@2": 1.0, "predicted": 0}
    assert {"gold": "B", "pred": "C", "n": 1} in m["top_confusions"]
    assert 0 <= m["ece"] <= 1
    assert score_router(probs[:0], gold[:0], ["A", "B", "C"]) == {"n": 0}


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
    # The fake encoder puts a title equal to a category path exactly on that category.
    pl.DataFrame({
        "product_title": ["Animals > Pet Supplies > Dog Beds", "Home > Bedding", "Home"],
        "gpc_id": [3, 11, 2],  # the last is labelled Animals: wrong for leaf, right for knn (see train)
    }).write_csv(processed / "shopify_test_gpc.csv")
    pl.DataFrame({
        "product_title": ["Animals > Pet Supplies", "Animals > Pet Supplies > Dog Beds", "Home > Bedding", "Home"],
        "gpc_id": [2, 3, 11, 1],  # the train copy of "Home" is labelled Animals too
    }).write_csv(processed / "shopify_train_gpc.csv")
    return {"taxonomy": taxonomy, "cfg": cfg, "index": index, "db": db, "processed": processed,
            "out": tmp_path / "eval", "cache": tmp_path / "emb"}


def run(s, spec, **kw):
    return evaluate_router("shopify_test", s["index"], spec, s["taxonomy"], s["db"], s["processed"], s["out"],
                           encoder=FakeEncoder(s["cfg"]), cache_dir=s["cache"], **kw)


def test_routers_end_to_end(s):
    leaf = run(s, RouterSpec("leaf"))
    assert leaf["table"] == "fake-model-16D-default-router-leaf-t0.05"
    assert leaf["overall"]["n"] == 3 and leaf["overall"]["acc@1"] == pytest.approx(2 / 3)
    assert leaf["overall"]["acc@2"] == 1.0 and "by_title_in_train" not in leaf

    knn = run(s, RouterSpec("knn", neighbors=1))
    assert knn["overall"]["acc@1"] == 1.0  # nearest train title of "Home" is its labelled-Animals copy
    assert knn["train"]["rows"] == 4 and knn["train"]["l1_counts"] == {"Animals": 3, "Home": 1}
    assert knn["by_title_in_train"]["yes"]["n"] == 3  # every test title is also a train title

    probe = run(s, RouterSpec("probe", C=1.0))
    assert probe["router"]["C"] == 1.0 and probe["overall"]["n"] == 3

    out = s["out"] / knn["table"] / "shopify_test"
    row_ids, l1s, probs = load_router_probs(knn["table"], "shopify_test", s["out"])
    assert l1s == ["Animals", "Home"] and row_ids.tolist() == [0, 1, 2] and probs.shape == (3, 2)
    preds = [json.loads(x) for x in (out / "predictions.jsonl").read_text().splitlines()]
    assert preds[2]["gold_l1"] == "Animals" and preds[2]["gold_l1_rank"] == 1 and preds[2]["title_in_train"]
    assert json.loads((out / "metrics.json").read_text())["router"]["neighbors"] == 1


def test_probe_picks_C_and_train_split_refused(s):
    probe = run(s, RouterSpec("probe"))
    assert probe["router"]["C"] in (1.0, 10.0, 100.0) and set(probe["train"]["C_grid_val_log_loss"]) == {"1", "10", "100"}
    with pytest.raises(ValueError, match="shopify_train"):
        evaluate_router("shopify_train", s["index"], RouterSpec("knn"), s["taxonomy"], s["db"], s["processed"], None,
                        encoder=FakeEncoder(s["cfg"]), cache_dir=s["cache"])
