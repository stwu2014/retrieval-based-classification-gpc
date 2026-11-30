"""Parent-category prediction: scoring methods, scope, levels, caching. Fake encoder and
a temp LanceDB; no model loaded."""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest

from retrieval_based_classification.encoders import EncoderConfig
from retrieval_based_classification.parents import ParentTask, evaluate_parents, parent_path, score_parents
from retrieval_based_classification.taxonomy_index import IndexConfig, build_taxonomy_index

from test_taxonomy_index import TAXONOMY, FakeEncoder  # tests/ is on sys.path (rootdir import mode)

# TAXONOMY: 1 Animals, 2 Animals > Pet Supplies, 3 ... > Dog Beds, 10 Home, 11 Home > Bedding


class NoCalls:
    def encode(self, *a, **k):
        raise AssertionError("should have used the cached title vectors")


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
        "product_title": ["Animals > Pet Supplies > Dog Beds", "Home > Bedding", "Animals", "Home > Bedding"],
        "gpc_id": [3, 11, 1, 2],  # the last is labelled Animals > Pet Supplies: a miss at level 1
    }).write_csv(processed / "shopify_test_gpc.csv")
    pl.DataFrame({"product_title": ["a", "b", "c"], "gpc_id": [3, 3, 11]}).write_csv(processed / "shopify_train_gpc.csv")
    return {"taxonomy": taxonomy, "cfg": cfg, "index": index, "db": db, "processed": processed,
            "out": tmp_path / "eval", "cache": tmp_path / "emb", "tmp_db_missing": tmp_path / "no-db"}


def run(s, task, encoder=None, **kw):
    return evaluate_parents("shopify_test", s["index"], task, s["taxonomy"], s["db"], s["processed"], s["out"], s["cache"],
                            encoder=encoder or FakeEncoder(s["cfg"]), **kw)


def test_task_and_helpers():
    assert ParentTask().name == "parents-L1-max"
    assert ParentTask(level=2, method="topm", m=3, top_parents=5).name == "parents-L2-top3mean-top5"
    with pytest.raises(ValueError):
        ParentTask(method="vote")
    assert parent_path(("A", "B", "C"), 1) == ("A",) and parent_path(("A",), 2) is None
    m = score_parents([[1, 2], [2, 1], [1, 2]], [1, 1, None], {1: "A", 2: "B"})
    assert m["acc@1"] == pytest.approx(1 / 3) and m["acc@3"] == pytest.approx(2 / 3)  # None never counts
    assert m["per_parent"]["A"] == {"n": 2, "predicted": 2, "precision": 0.5, "recall": 0.5, "f1": 0.5}
    assert {"gold": "(out of scope)", "pred": "A", "n": 1} in m["top_confusions"]


def test_level1_max_and_outputs(s):
    r = run(s, ParentTask())
    assert r["task"]["candidates"] == 2 and r["shallower"] == 0 and r["out_of_scope"] == 0
    o = r["overall"]
    assert o["acc@1"] == 0.75 and o["acc@3"] == 1.0  # only 2 parents
    assert o["per_parent"]["Animals"]["n"] == 3 and o["per_parent"]["Home"]["precision"] == 0.5
    assert o["top_confusions"] == [{"gold": "Animals", "pred": "Home", "n": 1}]
    preds = [json.loads(x) for x in (s["out"] / r["table"] / "shopify_test" / "predictions.jsonl").read_text().splitlines()]
    assert r["table"] == "fake-model-16D-default-parents-L1-max"
    assert preds[0]["parents"][0] == "Animals" and preds[0]["gold_parent_rank"] == 1 and len(preds[0]["parent_scores"]) == 2
    assert preds[0]["parent_scores"][0] == pytest.approx(1.0, abs=1e-5)  # exact match inside the subtree

    # Re-scoring with another method reuses the cached title vectors.
    r2 = run(s, ParentTask(method="topm", m=2), encoder=NoCalls())
    assert r2["overall"]["n"] == 4 and r2["table"].endswith("parents-L1-top2mean")
    r3 = run(s, ParentTask(method="text"), encoder=NoCalls())
    assert r3["overall"]["per_parent"]["Animals"]["n"] == 3


def test_scope_and_deeper_levels(s):
    r = run(s, ParentTask(top_parents=1))  # Animals is the most frequent parent in train
    assert r["task"]["candidates"] == 1 and r["out_of_scope"] == 1  # the Home > Bedding row labelled Home
    assert r["overall"]["n"] == 4 and r["in_scope"]["n"] == 3
    r = run(s, ParentTask(level=2))
    assert r["shallower"] == 1 and r["overall"]["n"] == 3  # "Animals" (depth 1) has no level-2 parent
    assert set(r["overall"]["per_parent"]) <= {"Animals > Pet Supplies", "Home > Bedding"}


def test_translated_titles(s):
    tr = {"Animals": ("de", "Animals > Pet Supplies > Dog Beds"), "Home > Bedding": ("en", "Home > Bedding")}
    r = run(s, ParentTask(), translations=tr)
    assert r["table"] == "fake-model-16D-default-en-parents-L1-max"
    assert set(r["by_language"]) == {"en", "other", "unknown"} and r["by_language"]["other"]["acc@1"] == 1.0


def test_refuses_wrong_encoder(s):
    other = IndexConfig(encoder=EncoderConfig(model="org/other", pooling="last"), table=s["index"].table)
    with pytest.raises(ValueError, match="built with encoder"):
        evaluate_parents("shopify_test", other, ParentTask(), s["taxonomy"], s["db"], s["processed"], s["out"], s["cache"],
                         encoder=FakeEncoder(s["cfg"]))


def test_enriched_passages_no_index(s):
    # Children's names after the path; no LanceDB needed (point db_dir at nothing).
    enc = FakeEncoder(s["cfg"])
    r = evaluate_parents("shopify_test", s["index"], ParentTask(method="enriched"), s["taxonomy"], s["tmp_db_missing"],
                         s["processed"], s["out"], s["cache"], encoder=enc)
    assert r["table"] == "fake-model-16D-default-parents-L1-enriched"
    assert r["passages"] == ["Animals: Pet Supplies", "Home: Bedding"]
    assert ([t for t, kind in enc.calls if kind == "passage"] == [["Animals: Pet Supplies", "Home: Bedding"]])
    assert r["overall"]["n"] == 4 and r["query_prefix"] == s["cfg"].query_prefix

    # Titles and passages both come from the cache the second time.
    r2 = evaluate_parents("shopify_test", s["index"], ParentTask(method="enriched"), s["taxonomy"], s["tmp_db_missing"],
                          s["processed"], s["out"], s["cache"], encoder=NoCalls())
    assert r2["overall"] == r["overall"]


def test_query_prefix_override(s):
    task = ParentTask(query_prefix="Instruct: top level\nQuery:")
    assert task.name.startswith("parents-L1-max-q") and len(task.name) == len("parents-L1-max-q") + 6
    # Index built with the config's encoder still applies (only the query side changes).
    r = run(s, task)
    assert r["query_prefix"] == "Instruct: top level\nQuery:" and r["query_encoder"] != s["cfg"].name
    # Titles are cached under the overridden encoder, not the config's.
    assert (s["cache"] / r["query_encoder"] / "titles.npz").exists()
    assert not (s["cache"] / s["cfg"].name / "titles.npz").exists()
    with pytest.raises(AssertionError, match="cached"):
        run(s, ParentTask(), encoder=NoCalls())  # the config's own instruction isn't cached yet
