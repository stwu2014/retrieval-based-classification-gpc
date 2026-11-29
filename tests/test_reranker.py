"""Reranking: prompt format, config, and an end-to-end eval-rerank with a fake encoder and
a fake reranker (no model download). One slow test loads the real Qwen3-Reranker-0.6B."""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest

from retrieval_based_classification.encoders import EncoderConfig
from retrieval_based_classification.evaluation.metrics import compare, evaluate, evaluate_rerank, rerank_table
from retrieval_based_classification.reranker import (
    ASSISTANT_SUFFIX,
    RERANKER_CONFIG,
    SYSTEM_PREFIX,
    BaseReranker,
    RerankerConfig,
    format_pair,
)
from retrieval_based_classification.index.tables import IndexConfig, build_taxonomy_index

from test_taxonomy_index import TAXONOMY, FakeEncoder  # tests/ is on sys.path (rootdir import mode)

# TAXONOMY: 1 Animals, 2 Animals > Pet Supplies, 3 ... > Dog Beds, 10 Home, 11 Home > Bedding


class DeeperIsBetter(BaseReranker):
    """Prefers candidates in the title's top-level branch, and within it the deepest one:
    a reranker that knows the product and picks the most specific category."""

    def __init__(self, config=None):
        super().__init__(config or RerankerConfig())
        self.pairs: list[tuple[str, str]] = []

    def score(self, queries, documents, show_progress=False):
        self.pairs.extend(zip(queries, documents))
        root = lambda text: text.split(" > ")[0]  # noqa: E731
        return np.array([(root(q) == root(d)) + d.count(" > ") / 10 for q, d in zip(queries, documents)],
                        dtype=np.float32)


def test_prompt_format_matches_model_card():
    assert format_pair("Do X", "usb cable", "Electronics > Cables") == (
        "<Instruct>: Do X\n<Query>: usb cable\n<Document>: Electronics > Cables"
    )
    assert SYSTEM_PREFIX.startswith("<|im_start|>system\nJudge whether the Document")
    assert SYSTEM_PREFIX.endswith("<|im_end|>\n<|im_start|>user\n")
    assert ASSISTANT_SUFFIX == "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def test_config_fingerprint_and_yaml():
    cfg = RerankerConfig.from_yaml(RERANKER_CONFIG)
    assert cfg.model.startswith("Qwen/Qwen3-Reranker") and "most specific" in cfg.instruction
    other = RerankerConfig(model=cfg.model, instruction="something else")
    assert cfg.name != other.name and cfg.name.startswith("Qwen3-Reranker-0.6B_")
    assert RerankerConfig(batch_size=1).name == RerankerConfig(batch_size=99).name  # batching doesn't change scores
    with pytest.raises(ValueError):
        RerankerConfig(dtype="int8")


@pytest.fixture
def setup(tmp_path):
    taxonomy = tmp_path / "taxonomy.txt"
    taxonomy.write_text(TAXONOMY, encoding="utf-8")
    cfg = EncoderConfig(model="org/fake-model", pooling="last", query_prefix="Instruct: x\nQuery:")
    index = IndexConfig(encoder=cfg, table="fake-model-16D-default")
    db = tmp_path / "db"
    build_taxonomy_index(index, taxonomy, db, encoder=FakeEncoder(cfg))
    processed = tmp_path / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    # The fake encoder puts a title equal to a path exactly on that category, so the
    # embedding ranks the *parent* first for rows 0 and 1; the reranker fixes both.
    pl.DataFrame(
        {
            "product_title": ["Animals > Pet Supplies", "Home", "Animals > Pet Supplies > Dog Beds"],
            "gpc_id": [3, 11, 3],
        }
    ).write_csv(processed / "shopify_test_gpc.csv")
    return {"taxonomy": taxonomy, "cfg": cfg, "index": index, "db": db, "processed": processed,
            "out": tmp_path / "eval"}


def run(s, encoder, reranker, k=5, alphas=(1.0,)):
    return evaluate_rerank("shopify_test", s["index"], reranker.config, k, alphas, s["taxonomy"], s["db"],
                           s["processed"], s["out"], encoder=encoder, reranker=reranker)


def test_rerank_end_to_end_searches_when_nothing_saved(setup):
    enc, rr = FakeEncoder(setup["cfg"]), DeeperIsBetter()
    [m] = run(setup, enc, rr)
    assert m["shortlist_source"] == "searched" and enc.calls[0][1] == "query"
    assert m["embedding_overall"]["acc@1"] == pytest.approx(1 / 3)  # parents ranked first on rows 0, 1
    assert m["overall"]["acc@1"] == 1.0 and m["recall_ceiling"] == 1.0
    assert m["overall"]["top1_relation"]["exact"] == 1.0
    assert len(rr.pairs) == 3 * 5 and rr.pairs[0][0] == "Animals > Pet Supplies"  # raw title, no instruction

    table = rerank_table(setup["index"].table, rr.config.name, 1.0)
    out = setup["out"] / table / "shopify_test"
    assert json.loads((out / "metrics.json").read_text())["table"] == table
    preds = [json.loads(line) for line in (out / "predictions.jsonl").read_text().splitlines()]
    assert preds[0]["pred_ids"][0] == 3 and preds[0]["gold_rank"] == 1
    assert preds[0]["embedding_ranks"][0] > 1  # Dog Beds wasn't first before reranking
    assert len(preds[0]["rerank_scores"]) == len(preds[0]["embedding_scores"]) == 5


def test_rerank_reuses_saved_shortlists_and_blends(setup):
    s = setup
    evaluate("shopify_test", s["index"], [5], s["taxonomy"], s["db"], s["processed"], s["out"],
             encoder=FakeEncoder(s["cfg"]))
    enc = FakeEncoder(s["cfg"])
    results = run(s, enc, DeeperIsBetter(), k=5, alphas=(1.0, 0.0))
    assert enc.calls == []  # shortlists came from the saved predictions: no embedding
    assert [m["shortlist_source"] for m in results] == ["saved", "saved"]
    rerank_only, embedding_only = results
    assert rerank_only["overall"]["acc@1"] == 1.0
    assert embedding_only["overall"]["acc@1"] == embedding_only["embedding_overall"]["acc@1"]  # alpha=0: unchanged

    # Too shallow saved run -> searches again.
    enc2 = FakeEncoder(s["cfg"])
    evaluate("shopify_test", s["index"], [1, 2], s["taxonomy"], s["db"], s["processed"], s["out"], encoder=enc2)
    enc3 = FakeEncoder(s["cfg"])
    [m] = run(s, enc3, DeeperIsBetter(), k=5)  # saved run is only 2 deep
    assert m["shortlist_source"] == "searched" and enc3.calls

    # The reranked run compares against the embedding run on shared rows.
    table = rerank_table(s["index"].table, RerankerConfig().name, 1.0)
    r = compare([s["index"].table, table], "shopify_test", s["taxonomy"], s["out"])
    assert r["n"] == 3 and r["metrics"][table]["acc@1"] == 1.0


def test_rerank_translated_uses_english_titles_and_en_shortlists(setup):
    s = setup
    # "Home" and "Animals > Pet Supplies" arrive in another language; the English titles are the paths.
    translations = {"Heim": ("de", "Home"), "Tiere > Heimtierbedarf": ("de", "Animals > Pet Supplies")}
    pl.DataFrame({"product_title": ["Tiere > Heimtierbedarf", "Heim"], "gpc_id": [3, 11]}).write_csv(s["processed"] / "shopify_test_gpc.csv")
    evaluate("shopify_test", s["index"], [5], s["taxonomy"], s["db"], s["processed"], s["out"],
             encoder=FakeEncoder(s["cfg"]), translations=translations)  # writes <table>-en
    enc, rr = FakeEncoder(s["cfg"]), DeeperIsBetter()
    [m] = evaluate_rerank("shopify_test", s["index"], rr.config, 5, (1.0,), s["taxonomy"], s["db"], s["processed"],
                          s["out"], encoder=enc, reranker=rr, translations=translations)
    assert m["shortlist_source"] == "saved" and enc.calls == []  # reused the -en retrieval run
    assert m["embedding_table"] == "fake-model-16D-default-en" and m["translated"] is True
    assert m["table"] == rerank_table("fake-model-16D-default-en", rr.config.name, 1.0)
    assert {q for q, _ in rr.pairs} == {"Animals > Pet Supplies", "Home"}  # English titles to the reranker
    assert m["overall"]["acc@1"] == 1.0
    preds = [json.loads(x) for x in (s["out"] / m["table"] / "shopify_test" / "predictions.jsonl").read_text().splitlines()]
    assert preds[1]["title"] == "Heim" and preds[1]["title_en"] == "Home"


def test_rerank_rejects_bad_arguments(setup):
    with pytest.raises(ValueError, match="k must"):
        run(setup, FakeEncoder(setup["cfg"]), DeeperIsBetter(), k=1)
    with pytest.raises(ValueError, match="alpha"):
        run(setup, FakeEncoder(setup["cfg"]), DeeperIsBetter(), alphas=(1.5,))


@pytest.mark.slow
def test_real_qwen_reranker_prefers_the_right_category():
    from retrieval_based_classification.reranker import load_reranker

    rr = load_reranker(RerankerConfig(device="cpu", batch_size=4))
    title = "Orthopedic Memory Foam Dog Bed"
    docs = ["Animals & Pet Supplies > Pet Supplies > Dog Supplies > Dog Beds", "Electronics > Computers > Laptops"]
    scores = rr.score([title] * 2, docs)
    assert scores.shape == (2,) and ((scores >= 0) & (scores <= 1)).all()
    assert scores[0] > scores[1]
    # Batched and one-by-one scoring agree (left padding doesn't change the last-token logits).
    single = np.array([rr.score([title], [d])[0] for d in docs])
    assert np.allclose(scores, single, atol=1e-4)


def test_blend_saved_scores(setup):
    from retrieval_based_classification.evaluation.metrics import blend, blend_order, save_blend

    assert blend_order([0.9, 0.1], [0.2, 0.8], 1.0) == [0, 1]
    assert blend_order([0.9, 0.1], [0.2, 0.8], 0.0) == [1, 0]
    # minmax: rerank -> [1, 0.8, 0], cosine -> [0, 1, 1/3]; at 0.5: [0.5, 0.9, 0.17]
    assert blend_order([0.6, 0.5, 0.1], [0.3, 0.9, 0.5], 0.5, "minmax") == [1, 0, 2]

    s = setup
    [m] = run(s, FakeEncoder(s["cfg"]), DeeperIsBetter())
    table = m["table"]
    r = blend(table, "shopify_test", [0.0, 1.0], taxonomy=s["taxonomy"], eval_dir=s["out"])
    assert r["n"] == 3 and r["k"] == 5
    assert r["results"][1.0]["acc@1"] == m["overall"]["acc@1"] == 1.0  # alpha 1 reproduces the rerank run
    assert r["results"][0.0]["acc@1"] == pytest.approx(m["embedding_overall"]["acc@1"])  # alpha 0 = embedding order
    with pytest.raises(ValueError, match="norm"):
        blend(table, "shopify_test", [0.5], norm="zscore", taxonomy=s["taxonomy"], eval_dir=s["out"])
    evaluate("shopify_test", s["index"], [5], s["taxonomy"], s["db"], s["processed"], s["out"], encoder=FakeEncoder(s["cfg"]))
    with pytest.raises(ValueError, match="not an eval-rerank run"):
        blend(s["index"].table, "shopify_test", [0.5], taxonomy=s["taxonomy"], eval_dir=s["out"])

    saved = save_blend(table, "shopify_test", 0.0, taxonomy=s["taxonomy"], processed_dir=s["processed"], eval_dir=s["out"])
    assert saved["table"].endswith("-blend-a0") and saved["blended_from"] == table
    assert saved["overall"]["acc@1"] == pytest.approx(m["embedding_overall"]["acc@1"])
    c = compare([table, saved["table"]], "shopify_test", s["taxonomy"], s["out"])
    assert c["metrics"][table]["acc@1"] == 1.0
