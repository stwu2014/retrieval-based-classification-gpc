"""Title translation: prompt, dynamic batching, validation, splitting/retrying, resume.
Fake client, no API calls."""

from __future__ import annotations

import json
import threading

import polars as pl
import pytest

from retrieval_based_classification.negatives import LabelResult
from retrieval_based_classification.translate import (
    TRANSLATE_CONFIG,
    TranslateConfig,
    export_csv,
    language_stats,
    load_titles,
    pack_rows,
    run,
    translation_map,
)
from retrieval_based_classification.translate.generate import paths_for, rows_from_payload, title_key, user_message_for
from retrieval_based_classification.translate.prompt import SYSTEM_PROMPT, TEXT_FORMAT

GERMAN = {"Herren Wandersocken aus Merinowolle": "Men's merino wool hiking socks",
          "Deumidificatore Splendid 02062": "Splendid 02062 dehumidifier"}


@pytest.fixture
def processed(tmp_path):
    d = tmp_path / "processed"
    d.mkdir(parents=True)
    pl.DataFrame({"product_title": ["Herren Wandersocken aus Merinowolle", "USB-C cable 2m", "  Makita GML01SM "],
                  "gpc_id": [1, 2, 3]}).write_csv(d / "shopify_train_gpc.csv")
    pl.DataFrame({"product_title": ["USB-C cable 2m", "Deumidificatore Splendid 02062", "no label"],
                  "gpc_id": [2, 4, None]}).write_csv(d / "shopify_test_gpc.csv")
    return d


def cfg(**kw) -> TranslateConfig:
    base = dict(model="test-model", max_output_tokens=1000, max_rows_per_request=10, max_chars_per_request=10_000,
                concurrency=2)
    return TranslateConfig(**(base | kw))


class FakeClient:
    """Translates GERMAN titles, marks the rest English / no-language. Optional hooks make
    calls with more than ``fail_above`` rows fail, or drop rows once."""

    def __init__(self, fail_above: int | None = None, drop_once: set[str] = frozenset(), failure="max_tokens"):
        self.fail_above, self.drop_once, self.failure = fail_above, set(drop_once), failure
        self.calls: list[list[str]] = []
        self.lock = threading.Lock()

    def label(self, system_prompt, user_message):
        assert system_prompt == SYSTEM_PROMPT
        rows = [json.loads(line) for line in user_message.splitlines()]
        with self.lock:
            self.calls.append([r["title"] for r in rows])
            if self.fail_above is not None and len(rows) > self.fail_above:
                return LabelResult(None, self.failure)
            out = []
            for r in rows:
                if r["title"] in self.drop_once:
                    self.drop_once.discard(r["title"])
                    continue
                if r["title"] in GERMAN:
                    out.append({"i": r["i"], "lang": "de", "en": GERMAN[r["title"]]})
                elif r["title"].startswith("Makita"):
                    out.append({"i": r["i"], "lang": "xx", "en": ""})
                else:
                    out.append({"i": r["i"], "lang": "en", "en": ""})
        return LabelResult({"rows": out}, None, {"input_tokens": 10, "output_tokens": 5})


def test_prompt_and_schema():
    assert '"en": ""' in SYSTEM_PROMPT and "ISO 639-1" in SYSTEM_PROMPT
    assert TEXT_FORMAT["format"]["strict"] is True
    item = TEXT_FORMAT["format"]["schema"]["properties"]["rows"]["items"]
    assert item["required"] == ["i", "lang", "en"]
    msg = user_message_for([{"key": "k", "title": "Wanduhr"}, {"key": "j", "title": "Lampe"}])
    assert [json.loads(line) for line in msg.splitlines()] == [{"i": 0, "title": "Wanduhr"}, {"i": 1, "title": "Lampe"}]


def test_repo_config_loads():
    c = TranslateConfig.from_yaml(TRANSLATE_CONFIG)
    assert c.max_rows_per_request >= c.min_rows_per_request >= 1 and c.datasets == ("shopify_train", "shopify_test")
    with pytest.raises(ValueError):
        cfg(datasets=("nope",))
    with pytest.raises(ValueError):
        cfg(min_rows_per_request=20)


def test_titles_are_deduplicated_and_cleaned(processed):
    t = load_titles(processed_dir=processed)
    assert sorted(t["title"].to_list()) == sorted(
        ["Herren Wandersocken aus Merinowolle", "USB-C cable 2m", "Makita GML01SM", "Deumidificatore Splendid 02062"]
    )  # stripped, unlabelled row dropped, cable counted once
    assert t.filter(pl.col("title") == "USB-C cable 2m")["n"].item() == 2  # once in train, once in test
    assert t.filter(pl.col("title") == "Makita GML01SM")["key"].item() == title_key("Makita GML01SM")


def test_pack_rows_dynamic():
    rows = [{"title": "x" * n} for n in (10, 10, 10, 50, 5, 5)]
    assert [len(g) for g in pack_rows(rows, max_rows=2, max_chars=1000)] == [2, 2, 2]
    assert [len(g) for g in pack_rows(rows, max_rows=100, max_chars=40)] == [3, 1, 2]  # long title alone
    assert [len(g) for g in pack_rows([{"title": "x" * 99}], 10, 10)] == [1]  # over budget, still sent
    assert pack_rows([], 5, 5) == []


def test_validation():
    rows = [{"key": str(i), "title": t} for i, t in enumerate(["Wanduhr", "Lampe", "USB cable", "Stuhl", "Tisch"])]
    payload = {"rows": [
        {"i": 0, "lang": "de", "en": "Wall clock"},
        {"i": 1, "lang": "DE", "en": ""},             # non-English but empty -> retry
        {"i": 2, "lang": "en", "en": "USB cable"},    # English: stored empty
        {"i": 3, "lang": "german", "en": "Chair"},    # bad code -> retry
        {"i": 3, "lang": "de", "en": "Chair"},        # repeated index ignored
        {"i": 9, "lang": "de", "en": "?"},            # bad index
    ]}  # row 4 missing -> retry
    ok, retry, issues = rows_from_payload(payload, rows)
    assert [(r["title"], r["lang"], r["en"]) for r in ok] == [("Wanduhr", "de", "Wall clock"), ("USB cable", "en", "")]
    assert [r["title"] for r in retry] == ["Lampe", "Stuhl", "Tisch"]
    assert issues == {"missing_translation": 1, "english_not_empty": 1, "bad_lang": 1, "repeated_index": 1,
                      "bad_index": 1, "missing_row": 1}
    ok, retry, issues = rows_from_payload({"rows": [{"i": 0, "lang": "de", "en": "y" * 200}]}, rows[:1])
    assert not ok and retry and issues["too_long"] == 1


def test_run_export_and_resume(tmp_path, processed):
    out = tmp_path / "out"
    client = FakeClient()
    report = run(cfg(), out, processed, client=client)
    assert report["summary"]["rows_written"] == 4 and report["summary"]["rows_remaining"] == 0
    assert report["languages"] == {"de": 2, "en": 1, "xx": 1}
    assert len(client.calls) == 1  # 4 short titles fit one call
    m = translation_map(out)
    assert m["Herren Wandersocken aus Merinowolle"] == "Men's merino wool hiking socks"
    assert m["USB-C cable 2m"] == "USB-C cable 2m" and m["Makita GML01SM"] == "Makita GML01SM"
    csv = pl.read_csv(export_csv(out))
    assert csv.columns == ["title", "lang", "title_en"] and csv.height == 4
    assert language_stats(out) == {"de": 2, "en": 1, "xx": 1}

    again = FakeClient()
    assert run(cfg(), out, processed, client=again)["summary"]["rows_to_do"] == 0 and again.calls == []


def test_failed_calls_are_split_and_dropped_rows_resent(tmp_path, processed):
    out = tmp_path / "out"
    client = FakeClient(fail_above=1, drop_once={"USB-C cable 2m"})
    report = run(cfg(max_rows_per_request=4), out, processed, client=client)
    s = report["summary"]
    assert s["rows_written"] == 4 and s["rows_remaining"] == 0
    assert s["failed_max_tokens"] >= 1 and s["calls_split"] >= 2 and s["calls_retry"] == 1
    assert max(len(c) for c in client.calls[1:]) <= 2  # the 4-row call was split down
    raw = [json.loads(line) for line in paths_for(out)["raw"].read_text().splitlines()]
    assert {r["kind"] for r in raw} == {"first", "split", "retry"}


def test_unsplittable_failures_wait_for_next_run(tmp_path, processed):
    out = tmp_path / "out"
    client = FakeClient(fail_above=0, failure="api_error: APIConnectionError")
    s = run(cfg(), out, processed, client=client)["summary"]
    assert s["rows_written"] == 0 and s["rows_left_for_next_run"] == 4 and len(client.calls) == 1
    assert s["rows_remaining"] == 4
    # Single rows that keep failing in a splittable way stop at min_rows_per_request.
    client = FakeClient(fail_above=0)
    s = run(cfg(max_rows_per_request=4), out, processed, client=client)["summary"]
    assert s["rows_written"] == 0 and s["rows_left_for_next_run"] == 4 and all(len(c) >= 1 for c in client.calls)
