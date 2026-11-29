"""Notebook evaluation API: data preparation, embedder references, retrieval (index built on
demand), reranking, alpha sweeps and comparisons; results land where the CLI puts them.
Tiny real Qwen3 embedder (CPU), a fake reranker, tiny data."""

from __future__ import annotations

import json

import polars as pl
import pytest
from test_training_models import _tiny  # tests/ is on sys.path (rootdir import mode)

from retrieval_based_classification.evaluation import (
    Paths,
    alpha_sweep,
    compare_runs,
    embedder,
    prepare_data,
    reranking,
    retrieval,
    retrieval_run_table,
)
from retrieval_based_classification.reranker import (
    INSTRUCTION_TITLE_DESC,
    RerankerConfig,
)

TAX = """\
# Google_Product_Taxonomy_Version: 2021-09-21
1 - Animals
2 - Animals > Pet Supplies
3 - Animals > Pet Supplies > Dog Beds
10 - Home
11 - Home > Bedding
20 - Electronics
21 - Electronics > Cables
"""


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    return _tiny("embedding", tmp_path_factory.mktemp("emb"))


@pytest.fixture
def root(tmp_path):
    p = Paths(tmp_path / "project")
    p.raw.mkdir(parents=True)
    p.taxonomy.write_text(TAX, encoding="utf-8")
    p.translations.mkdir(parents=True)
    rows = [("Hundebett orthopädisch", 3, "Weiches Bett"), ("Bettdecke", 11, None), ("USB-C Kabel", 21, "2 m"),
            ("dog bed", 3, ""), ("cable", 21, "fast")]
    pl.DataFrame({"product_title": [r[0] for r in rows], "gpc_id": [r[1] for r in rows],
                  "product_description": [r[2] for r in rows]}).write_csv(p.processed / "shopify_test_gpc.csv")
    pl.DataFrame({"product_title": ["x"], "gpc_id": [3]}).write_csv(p.processed / "shopify_train_gpc.csv")
    en = {"Hundebett orthopädisch": "orthopedic dog bed", "Bettdecke": "duvet", "USB-C Kabel": "USB-C cable"}
    (p.translations / "titles_en.jsonl").write_text("".join(
        json.dumps({"key": t, "title": t, "lang": "de", "en": e, "model": "m"}) + "\n" for t, e in en.items()))
    return p


class FakeReranker:
    def __init__(self):
        self.queries = []

    def score(self, queries, documents, show_progress=False):
        self.queries += list(queries)
        return [1.0 / (1 + len(d)) for d in documents]  # prefers short paths


def test_prepare_data_offline(root, tmp_path):
    assert prepare_data(root, hf_data_repo=None)["present"] == ["taxonomy", "shopify_test_gpc", "shopify_train_gpc",
                                                                "translations"]
    # A labelled split missing but its raw download present: rebuilt with label_shopify, no network.
    (root.processed / "shopify_train_gpc.csv").unlink()
    pl.DataFrame({"product_title": ["dog bed"], "product_description": ["d"],
                  "potential_product_categories": ['["a"]'], "ground_truth_brand": ["b"],
                  "ground_truth_is_secondhand": [False],
                  "ground_truth_category": ["Animals > Pet Supplies > Dog Beds > Orthopedic"]}
                 ).write_csv(root.raw / "shopify_train.csv")
    done = prepare_data(root, hf_data_repo=None, translations=False)
    assert done["labelled"] == ["shopify_train_gpc"]
    assert pl.read_csv(root.processed / "shopify_train_gpc.csv")["gpc_id"].to_list() == [3]
    with pytest.raises(FileNotFoundError, match="taxonomy"):
        prepare_data(Paths(tmp_path / "empty"), hf_data_repo=None, splits=(), translations=False)


def test_embedder_reference():
    cfg = embedder("swu612/rbc-qwen3-emb-full-en-masking-v1", size="0.6B", tag="full-llm-en-masking-v1")
    assert cfg.table == "qwen3-embedding-0.6B-1024D-full-llm-en-masking-v1"  # same name as the CLI's table
    assert cfg.encoder.dtype == "fp32" and cfg.encoder.max_length == 128 and "title or shopping" in cfg.encoder.query_prefix
    d = embedder("Qwen/Qwen3-Embedding-8B", size="8B", tag="default", text="title_desc")
    assert d.table == "qwen3-embedding-8B-4096D-default-title-desc" and "description" in d.encoder.query_prefix
    assert d.encoder.max_length == 256
    assert retrieval_run_table(cfg, translated=True, text="title_desc") == "qwen3-embedding-0.6B-1024D-full-llm-en-masking-v1-en-desc"


def test_retrieval_reranking_sweep_and_compare(tiny, root):
    emb = embedder(tiny, size="0.6B", tag="tiny", dim=32)
    r = retrieval(emb, translated=True, root=root, ks=(1, 3))   # builds the index first
    assert r.table == "qwen3-embedding-0.6B-32D-tiny-en" and r.metrics["overall"]["n"] == 5
    assert (root.eval_dir / r.table / "shopify_test" / "metrics.json").exists()
    assert "by language" in r.summary() and r.frame().height == 1
    preds = [json.loads(x) for x in (r.output_dir / "predictions.jsonl").read_text().splitlines()]
    assert preds[0]["title_en"] == "orthopedic dog bed"  # English titles were embedded

    plain = retrieval(emb, translated=False, root=root, ks=(1, 3), build_index=False)
    assert plain.table == "qwen3-embedding-0.6B-32D-tiny"

    fake = FakeReranker()
    rr = reranking(emb, RerankerConfig(model="org/fake-rr"), translated=True, alphas=(1.0, 0.5), k=3, root=root,
                   reranker_model=fake, dtype=None)
    assert rr.results[0]["shortlist_source"] == "saved" and rr.table.startswith(r.table + "-rerank-")
    assert "orthopedic dog bed" in fake.queries
    f = rr.frame()
    assert f["run"].to_list() == ["embedding only", "reranked a=1", "reranked a=0.5"]
    assert "recall ceiling" in rr.summary()

    sweep = alpha_sweep(rr)
    assert sweep.height == 22 and set(sweep["norm"]) == {"none", "minmax"}
    both = compare_runs([r.table, rr.table], root=root)
    assert both["table"].to_list() == [r.table, rr.table] and (both["n"] == 5).all()


def test_title_desc_reranker_from_a_model_id_gets_the_description_instruction(tiny, root):
    emb = embedder(tiny, size="0.6B", tag="tiny-desc", dim=32, text="title_desc")
    retrieval(emb, translated=False, text="title_desc", root=root, ks=(1, 3))
    fake = FakeReranker()
    rr = reranking(emb, "org/fake-rr", translated=False, text="title_desc", alphas=(1.0,), k=3, root=root,
                   reranker_model=fake, dtype=None)
    assert rr.results[0]["reranker"]["instruction"] == INSTRUCTION_TITLE_DESC
    assert "Title: Hundebett orthopädisch\nDescription: Weiches Bett" in fake.queries


def test_sampled_runs_never_replace_full_runs(tiny, root):
    emb = embedder(tiny, size="0.6B", tag="tiny-s", dim=32)
    full = retrieval(emb, translated=False, root=root, ks=(1, 3))
    sample = retrieval(emb, translated=False, root=root, ks=(1, 3), limit=3)
    assert sample.table == full.table + "-sample3" and full.metrics["overall"]["n"] == 5
    kept = json.loads((root.eval_dir / full.table / "shopify_test" / "metrics.json").read_text())
    assert kept["overall"]["n"] == 5 and kept["limit"] is None  # the full run is untouched
    assert retrieval_run_table(emb, translated=False, root=root, limit=3) == sample.table

    rr = reranking(emb, RerankerConfig(model="org/fake-rr"), translated=False, alphas=(1.0,), k=3, root=root,
                   reranker_model=FakeReranker(), dtype=None, limit=3)
    assert rr.table.endswith("-sample3") and rr.results[0]["embedding_table"] == full.table

    from retrieval_based_classification.evaluation.metrics import evaluate
    with pytest.raises(FileExistsError, match="full run"):  # the engine itself refuses too
        evaluate("shopify_test", emb, [1, 3], root.taxonomy, root.lancedb, root.processed, root.eval_dir, limit=2)
