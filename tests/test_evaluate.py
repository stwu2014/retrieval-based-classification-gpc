"""Retrieval evaluation: per-row scoring, aggregation, and an end-to-end run with a fake
encoder and a temp LanceDB (no model loaded, artifacts/ untouched)."""

from __future__ import annotations

import json

import polars as pl
import pytest

from retrieval_based_classification.encoders import EncoderConfig
from retrieval_based_classification.evaluation.metrics import aggregate, evaluate, load_eval_set, score_row
from retrieval_based_classification.taxonomy import iter_tree, parse_taxonomy
from retrieval_based_classification.index.tables import IndexConfig, build_taxonomy_index

from test_taxonomy_index import TAXONOMY, FakeEncoder  # tests/ is on sys.path (rootdir import mode)

# TAXONOMY: 1 Animals, 2 Animals > Pet Supplies, 3 ... > Dog Beds, 10 Home, 11 Home > Bedding


@pytest.fixture
def taxonomy(tmp_path):
    path = tmp_path / "taxonomy.txt"
    path.write_text(TAXONOMY, encoding="utf-8")
    return path


@pytest.fixture
def by_id(taxonomy):
    return {c.id: c for c in iter_tree(parse_taxonomy(taxonomy))}


def test_score_row_exact_and_relations(by_id):
    ks = [1, 5]
    s = score_row([3, 2, 1], 3, by_id, ks)
    assert (s["hit@1"], s["hit@5"], s["rr"], s["relation"]) == (True, True, 1.0, "exact")
    assert (s["h_shared"], s["h_pred"], s["h_gold"]) == (3, 3, 3)

    s = score_row([2, 3], 3, by_id, ks)  # top hit is the gold's parent: too broad
    assert (s["hit@1"], s["hit@5"], s["rank"], s["relation"]) == (False, True, 2, "ancestor")
    assert (s["level1"], s["level2"], s["level3"]) == (True, True, False)
    assert (s["h_shared"], s["h_pred"]) == (2, 2)

    s = score_row([3], 2, by_id, ks)  # top hit is the gold's child: too specific, matches every level
    assert s["relation"] == "descendant" and s["level3"] and not s["hit@1"]

    s = score_row([11, 10], 3, by_id, ks)  # wrong branch, gold not retrieved
    assert (s["relation"], s["level1"], s["rr"], s["rank"]) == ("other", False, 0.0, None)


def test_aggregate(by_id):
    ks = [1, 5]
    rows = [score_row([3, 2], 3, by_id, ks), score_row([2, 3], 3, by_id, ks)]
    m = aggregate(rows, ks)
    assert m["n"] == 2 and m["acc@1"] == 0.5 and m["recall@5"] == 1.0
    assert m["mrr@5"] == pytest.approx((1 + 0.5) / 2)
    # shared 3+2, predicted 3+2, gold 3+3
    assert m["hier_precision@1"] == 1.0 and m["hier_recall@1"] == pytest.approx(5 / 6)
    assert m["top1_relation"] == {"exact": 0.5, "ancestor": 0.5, "descendant": 0.0, "other": 0.0}


def test_recall_at_20_and_mrr_cutoffs(by_id):
    # Gold at rank 15 of a 20-deep list: in recall@20 and mrr@20, but not recall@10 / mrr@10.
    ranked = [11] * 14 + [3] + [11] * 5
    ks = [1, 5, 10, 20]
    m = aggregate([score_row(ranked, 3, by_id, ks)], ks)
    assert (m["recall@10"], m["recall@20"]) == (0.0, 1.0)
    assert m["mrr@10"] == 0.0 and m["mrr@20"] == pytest.approx(1 / 15)
    # A ranked list deeper than the largest k (a reranked shortlist): mrr@10 ignores rank 15.
    assert aggregate([score_row(ranked, 3, by_id, [1, 5, 10])], [1, 5, 10])["mrr@10"] == 0.0
    assert "mrr@10" not in aggregate([score_row([3], 3, by_id, [1, 5])], [1, 5])  # depth 5: only mrr@5


def test_load_eval_sets_drop_unusable_rows(tmp_path):
    pl.DataFrame({"product_title": ["a", "b", None], "gpc_id": [None, 11, 3]}).write_csv(tmp_path / "shopify_test_gpc.csv")
    shop = load_eval_set("shopify_test", tmp_path)
    assert shop.to_dicts() == [{"row_id": 1, "title": "b", "gpc_id": 11}]  # row_id = position in the CSV

    pl.DataFrame({"product_title": [" Dog Bed ", "", "x"], "gpc_id": [3, 3, None]}).write_csv(tmp_path / "shopify_test_gpc.csv")
    assert load_eval_set("shopify_test", tmp_path).to_dicts() == [{"row_id": 0, "title": "Dog Bed", "gpc_id": 3}]  # stripped

    with pytest.raises(ValueError, match="unknown dataset"):
        load_eval_set("nope", tmp_path)


def test_evaluate_end_to_end(tmp_path, taxonomy):
    cfg = EncoderConfig(model="org/fake-model", pooling="last", query_prefix="Instruct: x\nQuery:")
    index = IndexConfig(encoder=cfg, table="fake-model-16D-default")
    db = tmp_path / "db"
    build_taxonomy_index(index, taxonomy, db, encoder=FakeEncoder(cfg))

    processed = tmp_path / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    # FakeEncoder gives a title equal to a category path that category's exact vector.
    pl.DataFrame(
        {
            "product_title": ["Animals > Pet Supplies > Dog Beds", "Home > Bedding", "Home > Bedding"],
            "gpc_id": [3, 11, 1],  # last one is labelled Animals: a guaranteed miss at top 1
        }
    ).write_csv(processed / "shopify_test_gpc.csv")
    pl.DataFrame({"product_title": ["t"], "gpc_id": [3]}).write_csv(processed / "shopify_train_gpc.csv")

    enc = FakeEncoder(cfg)
    m = evaluate("shopify_test", index, [5], taxonomy, db, processed, tmp_path / "eval", encoder=enc)
    assert enc.calls[0][1] == "query"  # titles go through the query path (instruction)
    assert m["k"] == 5 and m["overall"]["n"] == 3
    assert m["overall"]["acc@1"] == pytest.approx(2 / 3)
    assert m["overall"]["recall@5"] == 1.0  # 5 categories, k=5: everything is retrieved
    assert m["by_seen_in_train"]["True"]["n"] == 1 and m["by_seen_in_train"]["False"]["n"] == 2
    assert set(m["by_gold_levels"]) == {"1", "2", "3"}

    out = tmp_path / "eval" / "fake-model-16D-default" / "shopify_test"
    assert json.loads((out / "metrics.json").read_text())["overall"]["n"] == 3
    preds = [json.loads(line) for line in (out / "predictions.jsonl").read_text().splitlines()]
    assert preds[0]["gold_rank"] == 1 and preds[0]["pred_ids"][0] == 3 and len(preds[0]["pred_ids"]) == 5
    assert preds[2]["top1_relation"] == "other" and preds[2]["gold_rank"] > 1


def test_evaluate_rejects_unknown_gold_ids(tmp_path, taxonomy):
    pl.DataFrame({"product_title": ["t"], "gpc_id": [999]}).write_csv(tmp_path / "shopify_test_gpc.csv")
    index = IndexConfig(encoder=EncoderConfig(model="org/x"), table="x")
    with pytest.raises(ValueError, match="not in"):
        evaluate("shopify_test", index, taxonomy=taxonomy, processed_dir=tmp_path, out_dir=None)


def test_compare_uses_shared_rows(tmp_path, taxonomy):
    from retrieval_based_classification.evaluation.metrics import compare

    def write(table, rows):
        d = tmp_path / "eval" / table / "shopify_test"
        d.mkdir(parents=True)
        (d / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    row = lambda i, gold, preds: {"row_id": i, "gold_id": gold, "pred_ids": preds}  # noqa: E731
    # "full" covers rows 0-2; "sample" only 0-1. Row 2 (a miss in "full") must not count.
    write("full", [row(0, 3, [3, 2, 1, 10, 11]), row(1, 11, [10, 11, 1, 2, 3]), row(2, 1, [10, 11, 2, 3, 1])])
    write("sample", [row(0, 3, [2, 3, 1, 10, 11]), row(1, 11, [11, 10, 1, 2, 3])])

    r = compare(["full", "sample"], "shopify_test", taxonomy, tmp_path / "eval")
    assert r["n"] == 2 and r["rows_per_table"] == {"full": 3, "sample": 2} and r["k"] == 5
    full, sample = r["metrics"]["full"], r["metrics"]["sample"]
    assert full["acc@1"] == 0.5 and sample["acc@1"] == 0.5
    assert full["top1_relation"]["ancestor"] == 0.5  # row 1: predicted Home for Home > Bedding
    assert sample["top1_relation"]["ancestor"] == 0.5  # row 0: predicted the parent of Dog Beds

    with pytest.raises(FileNotFoundError):
        compare(["full", "missing"], "shopify_test", taxonomy, tmp_path / "eval")
    write("other_labels", [row(0, 1, [3])])
    with pytest.raises(ValueError, match="disagree"):
        compare(["full", "other_labels"], "shopify_test", taxonomy, tmp_path / "eval")


def test_evaluate_translated_titles_and_language_groups(tmp_path, taxonomy):
    from retrieval_based_classification.evaluation.metrics import compare

    cfg = EncoderConfig(model="org/fake-model", pooling="last", query_prefix="Instruct: x\nQuery:")
    index = IndexConfig(encoder=cfg, table="fake-model-16D-default")
    db = tmp_path / "db"
    build_taxonomy_index(index, taxonomy, db, encoder=FakeEncoder(cfg))
    processed = tmp_path / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"product_title": ["Hundebett", "Home > Bedding", "Katzenfutter"],
                  "gpc_id": [3, 11, 1]}).write_csv(processed / "shopify_test_gpc.csv")
    out = tmp_path / "eval"
    run = lambda tr: evaluate("shopify_test", index, [5], taxonomy, db, processed, out, encoder=FakeEncoder(cfg),  # noqa: E731
                              translations=tr)
    original = run(None)
    # The fake encoder puts a title equal to a category path on that category's vector.
    tr = {"Hundebett": ("de", "Animals > Pet Supplies > Dog Beds"), "Home > Bedding": ("en", "Home > Bedding")}
    m = run(tr)
    assert m["table"] == "fake-model-16D-default-en" and original["table"] == "fake-model-16D-default"
    assert m["translated"] == {"index_table": "fake-model-16D-default", "rows_with_translation": 2,
                               "rows_changed": 1, "rows_without_translation": 1}
    assert m["by_language"]["other"]["acc@1"] == 1.0 and m["by_language"]["unknown"]["n"] == 1
    preds = [json.loads(line) for line in (out / m["table"] / "shopify_test" / "predictions.jsonl").read_text().splitlines()]
    assert preds[0]["title"] == "Hundebett" and preds[0]["title_en"].endswith("Dog Beds") and preds[0]["lang"] == "de"

    group_of = {t: ("other" if lang != "en" else "en") for t, (lang, _) in tr.items()}
    r = compare([original["table"], m["table"]], "shopify_test", taxonomy, out, group_of)
    assert r["groups"][m["table"]]["other"]["acc@1"] == 1.0
    assert r["groups"][m["table"]]["unknown"]["n"] == 1 and r["groups"][original["table"]]["en"]["n"] == 1


def test_level1_acc_at_3(by_id):
    from retrieval_based_classification.evaluation.metrics import aggregate, score_row

    ks = [1, 5]
    wrong_top_right_third = score_row([10, 11, 2], 3, by_id, ks)  # Home, Home > Bedding, then Animals branch
    assert wrong_top_right_third["level1"] is False and wrong_top_right_third["level1@3"] is True
    assert score_row([10, 11, 1, 3], 3, by_id, ks)["level1@3"] is True   # Animals at rank 3
    assert score_row([10, 11, 10, 3], 3, by_id, ks)["level1@3"] is False  # right branch only at rank 4
    m = aggregate([wrong_top_right_third, score_row([10, 11, 10, 3], 3, by_id, ks)], ks)
    assert m["level1_acc@1"] == 0.0 and m["level1_acc@3"] == 0.5
    assert "level1_acc@3" not in aggregate([score_row([3], 3, by_id, [1])], [1])  # search depth 1: not defined


def test_query_texts_english_descriptions():
    from retrieval_based_classification.evaluation.metrics import query_texts

    titles = ["Hundebett", "Katzenfutter", "Dog bed"]
    descs = ["Ein <b>weiches</b> Bett", "Trockenfutter", ""]
    tr = {"Hundebett": ("de", "Dog bed (title job)"), "Katzenfutter": ("de", "Cat food")}
    # keyed on the cleaned description, as the translation job stores it
    desc_tr = {("Hundebett", "Ein weiches Bett"): ("de", "Dog bed", "A soft bed"),
               ("Dog bed", ""): ("en", "Dog bed", "")}
    langs, t, d, src = query_texts(titles, descs, "title_desc", tr, desc_tr)
    assert src == "english" and langs == ["de", "de", "en"]
    assert t == ["Dog bed", "Cat food", "Dog bed"]          # row 2 not in desc_tr: title job's title
    assert d == ["A soft bed", "Trockenfutter", ""]         # ... and its original description
    # title-only runs and runs without the desc table: unchanged behaviour
    assert query_texts(titles, [None] * 3, "title", tr, desc_tr)[1:] == (
        ["Dog bed (title job)", "Cat food", "Dog bed"], [None] * 3, "original")
    assert query_texts(titles, descs, "title_desc", tr, None)[2:] == (descs, "original")


def test_load_desc_translation_table(tmp_path):
    from retrieval_based_classification.evaluation.metrics import load_desc_translation_table

    rows = [{"key": "a", "title": "Hundebett", "description": "Ein Bett", "lang": "de", "en_title": "Dog bed",
             "en_description": "A bed"},
            {"key": "b", "title": "Dog bed", "description": "Soft", "lang": "en", "en_title": "", "en_description": ""},
            {"key": "a", "title": "Hundebett", "description": "Ein Bett", "lang": "de", "en_title": "Dog bed v2",
             "en_description": "A bed v2"}]
    (tmp_path / "titles_desc_en.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows) + '{"cut off', "utf-8")
    t = load_desc_translation_table(tmp_path)
    assert t == {("Hundebett", "Ein Bett"): ("de", "Dog bed v2", "A bed v2"),   # last line per key wins
                 ("Dog bed", "Soft"): ("en", "Dog bed", "Soft")}               # empty = the original
    with pytest.raises(FileNotFoundError, match="llm_translate_desc"):
        load_desc_translation_table(tmp_path / "missing")


def test_evaluate_title_desc_uses_english_descriptions(tmp_path, taxonomy):
    from retrieval_based_classification.evaluation.metrics import shortlists

    cfg = EncoderConfig(model="org/fake-model", pooling="last", query_prefix="Instruct: x\nQuery:")
    index = IndexConfig(encoder=cfg, table="fake-model-16D-default")
    db = tmp_path / "db"
    build_taxonomy_index(index, taxonomy, db, encoder=FakeEncoder(cfg))
    processed = tmp_path / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"product_title": ["Hundebett", "Katzenfutter"], "product_description": ["Ein Bett", "Futter"],
                  "gpc_id": [3, 1]}).write_csv(processed / "shopify_test_gpc.csv")
    out = tmp_path / "eval"
    tr = {"Hundebett": ("de", "Dog bed (title job)"), "Katzenfutter": ("de", "Cat food")}
    desc_tr = {("Hundebett", "Ein Bett"): ("de", "Dog bed", "A bed")}
    run = lambda d: evaluate("shopify_test", index, [5], taxonomy, db, processed, out, encoder=FakeEncoder(cfg),  # noqa: E731
                             translations=tr, desc_translations=d, text="title_desc")
    old = run(None)
    assert old["translated"]["descriptions"] == "original"
    m = run(desc_tr)
    assert m["table"] == old["table"] == "fake-model-16D-default-en-desc"
    assert m["translated"]["descriptions"] == "english" and m["translated"]["rows_with_english_description"] == 1
    preds = [json.loads(line) for line in (out / m["table"] / "shopify_test" / "predictions.jsonl").read_text().splitlines()]
    assert preds[0]["query"] == "Title: Dog bed\nDescription: A bed"
    assert preds[1]["query"] == "Title: Cat food\nDescription: Futter"   # not in desc_tr: original description

    # Reranking reuses a saved run as shortlists only if it used the same descriptions.
    df = load_eval_set("shopify_test", processed)
    kw = dict(db_dir=db, eval_dir=out, encoder=FakeEncoder(cfg), run_table=m["table"])
    assert shortlists("shopify_test", index, df, 3, descriptions="english", **kw)[1] == "saved"
    assert shortlists("shopify_test", index, df, 3, descriptions="original", **kw)[1] == "searched"
    metrics_path = out / m["table"] / "shopify_test" / "metrics.json"   # a run from before this change
    saved = json.loads(metrics_path.read_text())
    saved["translated"].pop("descriptions")
    metrics_path.write_text(json.dumps(saved))
    assert shortlists("shopify_test", index, df, 3, descriptions="english", **kw)[1] == "searched"
