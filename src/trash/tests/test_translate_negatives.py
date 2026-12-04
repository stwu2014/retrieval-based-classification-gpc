"""Joining English titles onto the hard negatives (``rbc translate-negatives``)."""

from __future__ import annotations

import json

import pytest

from retrieval_based_classification.translate import translate_negatives
from retrieval_based_classification.translate.generate import paths_for, title_key


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def test_translate_negatives(tmp_path):
    tr_dir = tmp_path / "translations"
    _write_jsonl(paths_for(tr_dir)["translated"], [
        {"key": title_key(t), "title": t, "lang": lang, "en": en, "model": "m"}
        for t, lang, en in [("Hundebett", "de", "Dog bed"), ("Dog bowl", "en", ""), ("XJ-200", "xx", "")]
    ])
    neg = [
        {"row_id": 1, "title": "Hundebett", "label_id": 3, "neg": {"s": [1], "c": [], "x": []}},
        {"row_id": 2, "title": "Dog bowl", "label_id": 4, "neg": {"s": [], "c": [], "x": []}},
        {"row_id": 3, "title": "XJ-200", "label_id": 5, "neg": {"s": [], "c": [], "x": []}},
        {"row_id": 4, "title": "未翻译", "label_id": 6, "neg": {"s": [], "c": [], "x": []}},
    ]
    src, dst = tmp_path / "neg" / "train_negatives.jsonl", tmp_path / "neg" / "train_negatives_en.jsonl"
    _write_jsonl(src, neg)

    c = translate_negatives(src, dst, tr_dir)
    assert (c["rows"], c["translated"], c["kept"], c["missing"]) == (4, 1, 2, 1)
    assert c["missing_examples"] == ["未翻译"]

    out = [json.loads(x) for x in dst.read_text(encoding="utf-8").splitlines()]
    assert [r["row_id"] for r in out] == [1, 2, 3, 4]  # order kept
    assert [(r["title_en"], r["lang"]) for r in out] == [
        ("Dog bed", "de"), ("Dog bowl", "en"), ("XJ-200", "xx"), ("未翻译", None)  # missing: original kept
    ]
    assert out[0]["title"] == "Hundebett" and out[0]["neg"] == {"s": [1], "c": [], "x": []}  # other fields kept
    assert not dst.with_name(dst.name + ".tmp").exists()


def test_translate_negatives_needs_translations(tmp_path):
    src = tmp_path / "train_negatives.jsonl"
    _write_jsonl(src, [{"row_id": 1, "title": "x"}])
    with pytest.raises(FileNotFoundError, match="translate-run"):
        translate_negatives(src, tmp_path / "out.jsonl", tmp_path / "no-translations")


def test_translate_negatives_levels_dropped(tmp_path):
    tr_dir = tmp_path / "translations"
    _write_jsonl(paths_for(tr_dir)["translated"], [{"key": title_key("a"), "title": "a", "lang": "en", "en": "", "model": "m"}])
    src, dst = tmp_path / "neg.jsonl", tmp_path / "neg_en.jsonl"
    _write_jsonl(src, [{"row_id": 5, "title": "a"}, {"row_id": 6, "title": "a"}])
    c = translate_negatives(src, dst, tr_dir, levels_dropped={5: 0})
    out = [json.loads(x) for x in dst.read_text().splitlines()]
    assert [r["levels_dropped"] for r in out] == [0, None] and c["levels_dropped_known"] == 1
    translate_negatives(src, dst, tr_dir)  # without the map: no field
    assert "levels_dropped" not in json.loads(dst.read_text().splitlines()[0])
