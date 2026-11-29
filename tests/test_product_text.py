"""Title + description variant: text building, evaluation with descriptions (fake encoder and
reranker), and the reranker keeping the category when a long description is cut. No models."""

from __future__ import annotations

import json

import polars as pl
import pytest
from test_taxonomy_index import (  # tests/ is on sys.path (rootdir import mode)
    TAXONOMY,
    FakeEncoder,
)

from retrieval_based_classification.encoders import (
    QWEN3_QUERY_PREFIX_TITLE_DESC,
    EncoderConfig,
)
from retrieval_based_classification.evaluation.metrics import (
    evaluate,
    evaluate_rerank,
    load_eval_set,
    run_table,
)
from retrieval_based_classification.data.product_text import (
    clean_description,
    product_text,
    run_suffix,
)
from retrieval_based_classification.reranker import (
    INSTRUCTION_TITLE_DESC,
    PairEncoder,
    RerankerConfig,
)
from retrieval_based_classification.index.tables import (
    IndexConfig,
    build_taxonomy_index,
)


def test_clean_description():
    raw = "<p>Soft &amp; warm   merino</p>\n<br/>socks. See https://shop.example.com/x for sizes."
    assert clean_description(raw) == "Soft & warm merino socks. See for sizes."
    assert clean_description(None) == "" and clean_description("   ") == ""
    long = "word " * 200
    cut = clean_description(long, max_chars=50)
    assert cut.endswith("...") and len(cut) <= 53 and "wor..." not in cut  # cut at a word boundary
    assert clean_description(long, max_chars=0) == long.strip()  # 0 = no cap


def test_product_text_modes_and_suffix():
    assert product_text("Merino socks", "Warm.", "title") == "Merino socks"
    assert product_text("Merino socks", "Warm.", "title_desc") == "Title: Merino socks\nDescription: Warm."
    assert product_text("Merino socks", "", "title_desc") == "Title: Merino socks"
    with pytest.raises(ValueError):
        product_text("x", None, "desc_only")
    assert run_suffix("title") == "" and run_suffix("title_desc") == "-desc"
    assert run_suffix("title_desc", "qwen3-...-title-desc") == ""  # table already says desc
    assert run_table("t", True, "title_desc") == "t-en-desc" and run_table("t", False) == "t"
    assert "description" in QWEN3_QUERY_PREFIX_TITLE_DESC and "description" in INSTRUCTION_TITLE_DESC


@pytest.fixture
def setup(tmp_path):
    tax = tmp_path / "taxonomy.txt"
    tax.write_text(TAXONOMY, encoding="utf-8")
    cfg = EncoderConfig(model="org/fake-model", pooling="last", query_prefix=QWEN3_QUERY_PREFIX_TITLE_DESC)
    index = IndexConfig(encoder=cfg, table="fake-model-16D-default")
    db = tmp_path / "db"
    build_taxonomy_index(index, tax, db, encoder=FakeEncoder(cfg))
    processed = tmp_path / "processed"
    processed.mkdir()
    pl.DataFrame({"product_title": ["Dog bed", "Duvet", "Blanket"], "gpc_id": [3, 11, 11],
                  "product_description": ["<b>Orthopedic</b> foam bed", None, "Wool blanket"]}
                 ).write_csv(processed / "shopify_test_gpc.csv")
    pl.DataFrame({"product_title": ["t"], "gpc_id": [3]}).write_csv(processed / "shopify_train_gpc.csv")
    return tax, index, db, processed, tmp_path / "eval"


def test_load_eval_set_with_description(setup):
    processed = setup[3]
    assert load_eval_set("shopify_test", processed).columns == ["row_id", "title", "gpc_id"]
    df = load_eval_set("shopify_test", processed, with_description=True)
    assert df.columns == ["row_id", "title", "gpc_id", "description"] and df["description"][1] == ""


def test_retrieval_and_rerank_with_descriptions(setup):
    tax, index, db, processed, eval_dir = setup
    enc = FakeEncoder(index.encoder)
    m = evaluate("shopify_test", index, [5], tax, db, processed, eval_dir, encoder=enc, text="title_desc")
    assert enc.calls[0] == (["Title: Dog bed\nDescription: Orthopedic foam bed", "Title: Duvet",
                             "Title: Blanket\nDescription: Wool blanket"], "query")
    assert m["table"] == "fake-model-16D-default-desc" and m["text"]["rows_with_description"] == 2
    out = eval_dir / "fake-model-16D-default-desc" / "shopify_test"
    preds = [json.loads(line) for line in (out / "predictions.jsonl").read_text().splitlines()]
    assert preds[1]["query"] == "Title: Duvet" and preds[1]["title"] == "Duvet"
    assert not (eval_dir / "fake-model-16D-default").exists()  # title-only results untouched

    class FakeReranker:
        def __init__(self):
            self.queries = []

        def score(self, queries, documents, show_progress=False):
            self.queries += list(queries)
            return [float(len(d)) for d in documents]

    rr = FakeReranker()
    results = evaluate_rerank("shopify_test", index, RerankerConfig(model="org/fake-rr",
                              instruction=INSTRUCTION_TITLE_DESC), k=5, alphas=[1.0], taxonomy=tax, db_dir=db,
                              processed_dir=processed, out_dir=eval_dir, reranker=rr, text="title_desc")
    r = results[0]
    assert r["shortlist_source"] == "saved" and r["embedding_table"] == "fake-model-16D-default-desc"
    assert r["table"].startswith("fake-model-16D-default-desc-rerank-") and r["text"]["mode"] == "title_desc"
    assert set(rr.queries) == {"Title: Dog bed\nDescription: Orthopedic foam bed", "Title: Duvet",
                               "Title: Blanket\nDescription: Wool blanket"}


def test_long_pairs_lose_description_not_category():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-Reranker-0.6B", padding_side="left")
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")
    pairs = PairEncoder(tok, INSTRUCTION_TITLE_DESC, max_length=160)
    doc = "Animals & Pet Supplies > Pet Supplies > Dog Supplies > Dog Beds"
    short = product_text("Dog bed", "Soft.", "title_desc")
    long = product_text("Orthopedic dog bed", "memory foam " * 300, "title_desc", max_desc_chars=0)

    texts = pairs.texts([short, long], [doc, doc])
    assert texts[0].endswith(doc) and texts[0] == f"<Instruct>: {INSTRUCTION_TITLE_DESC}\n<Query>: {short}\n<Document>: {doc}"
    assert texts[1].endswith(doc) and "Title: Orthopedic dog bed" in texts[1] and "..." in texts[1]
    ids = pairs.batch(texts)["input_ids"]
    assert ids.shape[1] <= 160
    assert tok.decode(ids[1][-len(pairs.suffix_ids) - 12 : -len(pairs.suffix_ids)]).strip().endswith("Dog Beds")
