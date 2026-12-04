"""Miss analysis on hand-written predictions (no model, no index)."""

from __future__ import annotations

import json

import polars as pl
import pytest

from retrieval_based_classification.misses import analyze_misses, miss_cause
from retrieval_based_classification.taxonomy import iter_tree, parse_taxonomy

TAXONOMY = """\
# Google_Product_Taxonomy_Version: test
1 - A
2 - A > B
3 - A > B > C
4 - A > B > D
5 - A > E
6 - A > E > F
10 - X
11 - X > Y
"""


@pytest.fixture
def s(tmp_path):
    tax = tmp_path / "tax.txt"
    tax.write_text(TAXONOMY, encoding="utf-8")
    return {"tax": tax, "by_id": {c.id: c for c in iter_tree(parse_taxonomy(tax))}, "tmp": tmp_path}


def test_miss_cause_order(s):
    b = s["by_id"]
    gold = b[3]  # A > B > C
    assert miss_cause(gold, [b[11], b[2]]) == "ancestor_in_top"
    assert miss_cause(b[2], [b[11], b[3]]) == "descendant_in_top"
    assert miss_cause(gold, [b[11], b[4]]) == "sibling_in_top"
    assert miss_cause(b[6], [b[11], b[5]]) == "ancestor_in_top"  # parent beats everything below it
    assert miss_cause(gold, [b[11], b[6]]) == "same_l1"          # A > E > F: same L1, different L2
    assert miss_cause(gold, [b[11], b[10]]) == "wrong_branch"
    assert miss_cause(b[1], [b[11]]) == "wrong_branch"           # depth-1 gold has no siblings / L2


def test_analyze_misses(s):
    eval_dir, processed = s["tmp"] / "eval", s["tmp"] / "processed"
    preds = [
        {"row_id": 0, "title": "hit", "gold_id": 3, "gold_rank": 1, "pred_ids": [3, 4]},
        {"row_id": 1, "title": "near", "gold_id": 3, "gold_rank": None, "pred_ids": [4, 11]},
        {"row_id": 2, "title": "far", "gold_id": 3, "gold_rank": None, "pred_ids": [11, 10], "lang": "xx"},
        {"row_id": 3, "title": "late", "gold_id": 3, "gold_rank": 2, "pred_ids": [11, 3]},  # miss at k=1 only
    ]
    for p in preds:
        p.setdefault("lang", "en")
    out = eval_dir / "t" / "shopify_test"
    out.mkdir(parents=True)
    (out / "predictions.jsonl").write_text("".join(json.dumps(p) + "\n" for p in preds))
    processed.mkdir()
    pl.DataFrame({"product_title": ["hit", "near", "far", "late"], "gpc_id": [3] * 4,
                  "gpc_levels_dropped": [0, 1, 0, 0]}).write_csv(processed / "shopify_test_gpc.csv")
    pl.DataFrame({"product_title": ["x"], "gpc_id": [4]}).write_csv(processed / "shopify_train_gpc.csv")

    r = analyze_misses("t", "shopify_test", 2, s["tax"], eval_dir, processed)
    assert (r["rows"], r["misses"], r["recall@2"]) == (4, 2, 0.5)
    assert r["causes"]["sibling_in_top"]["n"] == 1 and r["causes"]["wrong_branch"]["n"] == 1
    assert r["causes"]["sibling_in_top"]["recall@2_if_fixed"] == 0.75
    assert r["recall@2_if_near_misses_fixed"] == 0.75
    t = r["tags"]
    assert t["brand_only_title"] == {"rows": 1, "misses": 1, "share_of_misses": 0.5,
                                     "miss_rate_with": 1.0, "miss_rate_without": pytest.approx(1 / 3)}
    assert t["label_cut_back"]["misses"] == 1 and t["gold_unseen_in_train"]["rows"] == 4
    assert r["by_gold_l1"]["A"]["misses"] == 2
    assert r["examples"]["wrong_branch"][0]["gold"] == "A > B > C"
    assert (out / "misses@2.json").exists()

    assert analyze_misses("t", "shopify_test", 1, s["tax"], eval_dir, processed, write=False)["misses"] == 3
    with pytest.raises(ValueError, match="searched 2 deep"):
        analyze_misses("t", "shopify_test", 20, s["tax"], eval_dir, processed)
