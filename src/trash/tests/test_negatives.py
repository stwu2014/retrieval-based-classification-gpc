"""Hard-negative pipeline: prompt, validation, OpenAI client, runner. No API calls."""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

import polars as pl
import pytest

from retrieval_based_classification.negatives import (
    LabelResult,
    NegativesConfig,
    OpenAINegativesClient,
    TaxonomyLookup,
    build_user_message,
    run,
    validate_negatives,
)
from retrieval_based_classification.negatives.generate import (
    chunk_rows,
    done_row_ids,
    load_system_prompt,
    repair_jsonl_tail,
    rows_from_payload,
    select_rows,
    user_message_for,
)
from retrieval_based_classification.negatives.openai_client import parse_response
from retrieval_based_classification.negatives.prompt import (
    check_tree_matches,
    load_taxonomy_tree,
)
from retrieval_based_classification.taxonomy import format_tree, parse_taxonomy

TAXONOMY = """\
# Google_Product_Taxonomy_Version: test
1 - Animals
2 - Animals > Pet Supplies
3 - Animals > Pet Supplies > Dog Beds
4 - Animals > Pet Supplies > Cat Beds
5 - Animals > Pet Supplies > Leashes
6 - Animals > Pet Supplies > Dog Beds > Orthopedic Dog Beds
7 - Animals > Live Animals
8 - Animals > Live Animals > Fish
10 - Home
11 - Home > Bedding
12 - Home > Bedding > Pillows
"""


@pytest.fixture
def roots(tmp_path):
    path = tmp_path / "taxonomy.txt"
    path.write_text(TAXONOMY, encoding="utf-8")
    return parse_taxonomy(path)


@pytest.fixture
def tree_path(tmp_path, roots):
    path = tmp_path / "taxonomy_tree.txt"
    path.write_text(format_tree(roots), encoding="utf-8")
    return path


@pytest.fixture
def system_prompt(tmp_path, tree_path):
    return load_system_prompt(tmp_path / "taxonomy.txt", tree_path)


@pytest.fixture
def lookup(roots):
    return TaxonomyLookup(roots)


def cfg(**overrides) -> NegativesConfig:
    base = {
        "model": "test-model",
        "max_output_tokens": 32000,
        "rows_per_request": 2,
        "per_type": 3,
        "concurrency": 2,
    }
    return NegativesConfig(**{**base, **overrides})


def test_model_required():
    with pytest.raises(ValueError, match="set `model`"):
        cfg(model="")


# --- prompt -------------------------------------------------------------------------


def test_system_prompt_embeds_tree(system_prompt):
    assert "TAXONOMY (indented tree" in system_prompt
    assert "\n[1] Animals\n  [2] Pet Supplies\n    [3] Dog Beds\n      [6]* Orthopedic Dog Beds\n" in system_prompt
    assert "TAXONOMY:" not in system_prompt  # the tree file's own header is dropped
    assert system_prompt.endswith("[12]* Pillows")
    assert '{"rows": [{"i": 0, "neg": {"s": [id, id, id]' in system_prompt
    assert "{taxonomy}" not in system_prompt and "{{" not in system_prompt


def test_system_prompt_is_deterministic(tmp_path, tree_path, system_prompt):
    assert load_system_prompt(tmp_path / "taxonomy.txt", tree_path) == system_prompt  # needed for caching


def test_stale_or_truncated_tree_rejected(roots, tree_path):
    with pytest.raises(ValueError, match="1 missing"):
        check_tree_matches(format_tree(roots).replace("      [6]* Orthopedic Dog Beds\n", ""), roots)
    with pytest.raises(ValueError, match="doesn't match"):
        check_tree_matches(format_tree(roots, max_depth=1), roots)
    with pytest.raises(ValueError, match="1 extra"):
        check_tree_matches(format_tree(roots) + "  [99] New\n", roots)
    check_tree_matches(load_taxonomy_tree(tree_path), roots)  # the real file passes


def test_user_message_one_json_per_line():
    msg = build_user_message(
        [
            {"i": 0, "title": 'Dog "Bed"', "label_id": 3, "label_path": "A > B", "extra": 1},
            {"i": 1, "title": "Café", "label_id": 4, "label_path": "A > C"},
        ]
    )
    lines = [json.loads(line) for line in msg.splitlines()]
    assert lines[0] == {"i": 0, "title": 'Dog "Bed"', "label_id": 3, "label_path": "A > B"}
    assert "Café" in msg  # not \\u-escaped


# --- validation ---------------------------------------------------------------------


def test_valid_negatives_kept_in_order(lookup):
    clean, issues = validate_negatives(3, {"s": [5, 4], "c": [8, 7], "x": [12, 11, 10]}, lookup)
    assert clean == {"s": [5, 4], "c": [8, 7], "x": [12, 11, 10]}
    # Dog Beds has only two siblings, so short_s is expected (rule 6), not an error.
    assert issues == {"short_s": 1, "short_c": 1}


def test_lineage_dropped(lookup):
    # 3 = label, 2 and 1 = ancestors, 6 = descendant
    clean, issues = validate_negatives(3, {"s": [3, 4], "c": [2, 6], "x": [1, 11]}, lookup)
    assert clean == {"s": [4], "c": [], "x": [11]}
    assert issues["lineage"] == 4


def test_wrong_type_unknown_duplicate_dropped(lookup):
    clean, issues = validate_negatives(3, {"s": [8, 999, 4], "c": [4, 11], "x": [5]}, lookup)
    assert clean == {"s": [4], "c": [], "x": []}
    assert issues["wrong_type_s"] == 1  # 8 is a cousin
    assert issues["unknown_id"] == 1
    assert issues["duplicate"] == 1  # 4 again
    assert issues["wrong_type_c"] == 1  # 11 is cross-branch
    assert issues["wrong_type_x"] == 1  # 5 is a sibling


def test_capped_per_type(lookup):
    clean, issues = validate_negatives(12, {"s": [], "c": [], "x": [3, 4, 5, 8]}, lookup, per_type=3)
    assert clean["x"] == [3, 4, 5]
    assert issues["extra"] == 1


def test_bools_and_strings_rejected(lookup):
    clean, issues = validate_negatives(3, {"s": [True, "4", 4], "c": [], "x": []}, lookup)
    assert clean["s"] == [4]
    assert issues["not_int"] == 2


def test_top_level_label(lookup):
    # Siblings of a root are the other roots; it can have no cousins.
    clean, _ = validate_negatives(1, {"s": [10], "c": [11], "x": [10]}, lookup)
    assert clean == {"s": [10], "c": [], "x": []}  # x's 10 is a duplicate of s's


# --- grouping rows into calls ------------------------------------------------------


def rows_df(n: int) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "row_id": list(range(100, 100 + n)),
            "title": [f"product {i}" for i in range(n)],
            "label_id": [3] * n,
            "label_path": ["Animals > Pet Supplies > Dog Beds"] * n,
        }
    )


def test_chunk_rows_and_local_indices():
    groups = chunk_rows(rows_df(5), 2)
    assert [[r["row_id"] for r in g] for g in groups] == [[100, 101], [102, 103], [104]]
    lines = [json.loads(line) for line in user_message_for(groups[1]).splitlines()]
    assert [(line["i"], line["title"]) for line in lines] == [(0, "product 2"), (1, "product 3")]


# --- OpenAI client ------------------------------------------------------------------


def client(**kw) -> OpenAINegativesClient:
    return OpenAINegativesClient("test-model", 32000, client=object(), **kw)


def test_static_prompt_first_rows_last(system_prompt):
    """The static prompt is the first input message, identical on every call so it caches;
    only the rows vary, in the last message. Nothing goes in top-level `instructions`,
    which GPT-6.2 appends after the input, uncached."""
    calls = [client().request_kwargs(system_prompt, user_message_for(g)) for g in chunk_rows(rows_df(6), 2)]
    assert {json.dumps(c["input"][0]) for c in calls} == {json.dumps(calls[0]["input"][0])}
    assert calls[0]["input"][0] == {"role": "developer", "content": system_prompt}
    assert "product 0" not in system_prompt
    for c in calls:
        assert "instructions" not in c
        assert [m["role"] for m in c["input"]] == ["developer", "user"]
        assert all(line.startswith('{"i":') for line in c["input"][-1]["content"].splitlines())


def test_request_kwargs_options(system_prompt):
    kw = client().request_kwargs(system_prompt, "rows")
    fmt = kw["text"]["format"]
    assert (fmt["type"], fmt["name"], fmt["strict"]) == ("json_schema", "hard_negatives", True)
    assert kw["max_output_tokens"] == 32000
    assert kw["store"] is False
    assert "reasoning" not in kw and "prompt_cache_key" not in kw

    kw = client(reasoning_effort="low", prompt_cache_key="negatives").request_kwargs(system_prompt, "rows")
    assert kw["reasoning"] == {"effort": "low"}
    assert kw["prompt_cache_key"] == "negatives"


def response(text: str | None, status: str = "completed", reason: str | None = None, refusal: bool = False):
    usage = SimpleNamespace(
        input_tokens=100,
        output_tokens=20,
        input_tokens_details=SimpleNamespace(cached_tokens=80, cache_write_tokens=0),
        output_tokens_details=SimpleNamespace(reasoning_tokens=12),
    )
    parts = [SimpleNamespace(type="refusal", refusal="no")] if refusal else []
    if text is not None:
        parts.append(SimpleNamespace(type="output_text", text=text))
    output = [SimpleNamespace(type="reasoning"), SimpleNamespace(type="message", content=parts)]
    return SimpleNamespace(
        status=status,
        incomplete_details=SimpleNamespace(reason=reason) if reason else None,
        output=output,
        output_text=text or "",
        usage=usage,
    )


def test_parse_response():
    ok = parse_response(response('{"rows": []}'))
    assert (ok.payload, ok.failure) == ({"rows": []}, None)
    assert ok.usage == {
        "input_tokens": 100,
        "output_tokens": 20,
        "cached_tokens": 80,
        "cache_write_tokens": 0,
        "reasoning_tokens": 12,
    }
    assert parse_response(response(None, refusal=True)).failure == "refusal"
    assert parse_response(response('{"rows": [', "incomplete", "max_output_tokens")).failure == "max_tokens"
    assert parse_response(response(None, "incomplete", "content_filter")).failure == "incomplete_content_filter"
    assert parse_response(response("not json")).failure == "bad_json"
    assert parse_response(response(None)).failure == "no_text"


def test_label_calls_sdk(system_prompt):
    pytest.importorskip("openai")  # label() catches the SDK's exception types
    seen = {}

    def create(**kwargs):
        seen.update(kwargs)
        return response('{"rows": []}')

    fake_sdk = SimpleNamespace(responses=SimpleNamespace(create=create))
    result = OpenAINegativesClient("test-model", 500, client=fake_sdk).label(system_prompt, "rows")
    assert result.payload == {"rows": []}
    assert seen["model"] == "test-model" and seen["input"][-1]["content"] == "rows"


# --- results ------------------------------------------------------------------------


def test_rows_from_payload_skips_missing_and_bad_indices(lookup):
    rows = [
        {"row_id": 100, "title": "a", "label_id": 3, "label_path": "x"},
        {"row_id": 101, "title": "b", "label_id": 3, "label_path": "x"},
        {"row_id": 102, "title": "c", "label_id": 3, "label_path": "x"},
    ]
    neg = {"s": [4], "c": [8], "x": [11]}
    payload = {"rows": [{"i": 0, "neg": neg}, {"i": 0, "neg": neg}, {"i": 7, "neg": neg}, {"i": 2, "neg": neg}]}
    out, issues = rows_from_payload(payload, rows, lookup, per_type=3)
    assert [r["row_id"] for r in out] == [100, 102]  # 101 missing -> retried later
    assert out[0]["neg"] == neg
    assert issues["repeated_index"] == 1
    assert issues["bad_index"] == 1
    assert issues["missing_row"] == 1


# --- end-to-end run with a fake client ----------------------------------------------


class FakeClient:
    """Answers every row with the same negatives; fails calls containing a chosen title."""

    def __init__(self, fail_title: str | None = None):
        self.fail_title = fail_title
        self.calls: list[list[dict]] = []
        self.lock = threading.Lock()

    def label(self, system_prompt: str, user_message: str) -> LabelResult:
        rows = [json.loads(line) for line in user_message.splitlines()]
        with self.lock:
            self.calls.append(rows)
        if self.fail_title and any(r["title"] == self.fail_title for r in rows):
            return LabelResult(None, "api_error: APITimeoutError")
        payload = {"rows": [{"i": r["i"], "neg": {"s": [4, 5], "c": [8], "x": [11, 12]}} for r in rows]}
        return LabelResult(payload, None, {"input_tokens": 10, "output_tokens": 5, "cached_tokens": 8})


@pytest.fixture
def processed_dir(tmp_path):
    d = tmp_path / "processed"
    d.mkdir()
    pl.DataFrame(
        {
            "product_title": ["bed a", "bed b", "bed c", "unmapped", "bed d", "bed e"],
            "gpc_id": [3, 3, 3, None, 3, 3],
            "gpc_path": ["Animals > Pet Supplies > Dog Beds"] * 3 + [None] + ["Animals > Pet Supplies > Dog Beds"] * 2,
        }
    ).write_csv(d / "shopify_train_gpc.csv")
    return d


def test_run_writes_validated_rows_and_resumes(tmp_path, tree_path, processed_dir):
    out_dir = tmp_path / "out"
    args = {
        "split": "train",
        "taxonomy": tmp_path / "taxonomy.txt",
        "tree": tree_path,
        "out_dir": out_dir,
        "processed_dir": processed_dir,
    }

    first = FakeClient(fail_title="bed c")
    report = run(cfg=cfg(rows_per_request=2), client=first, **args)
    # 5 mapped rows -> 3 calls of <=2; the call with "bed c" fails, so its 2 rows wait.
    assert sorted(len(c) for c in first.calls) == [1, 2, 2]
    assert report["summary"]["calls_ok"] == 2
    assert report["summary"]["calls_api_error"] == 1
    assert report["summary"]["rows_written"] == 3
    assert report["summary"]["rows_remaining"] == 2
    assert report["usage"] == {"input_tokens": 20, "output_tokens": 10, "cached_tokens": 16}

    rows = [json.loads(line) for line in (out_dir / "train_negatives.jsonl").read_text().splitlines()]
    assert all(r["neg"] == {"s": [4, 5], "c": [8], "x": [11, 12]} for r in rows)
    assert 3 not in {r["row_id"] for r in rows}  # the unmapped product is never sent
    raw = (out_dir / "train_raw.jsonl").read_text().splitlines()
    assert len(raw) == 3 and sum(json.loads(r)["failure"] is not None for r in raw) == 1

    # Re-run: only the failed rows go out again.
    second = FakeClient()
    report = run(cfg=cfg(rows_per_request=2), client=second, **args)
    assert sorted(r["title"] for c in second.calls for r in c) == sorted(
        r["title"] for c in first.calls if any(x["title"] == "bed c" for x in c) for r in c
    )
    assert report["summary"]["rows_remaining"] == 0
    assert select_rows("train", out_dir, processed_dir).height == 0


# --- checkpointing: Ctrl-C and cut-off files ----------------------------------------


def run_args(tmp_path, tree_path, processed_dir) -> dict:
    return {
        "split": "train",
        "taxonomy": tmp_path / "taxonomy.txt",
        "tree": tree_path,
        "out_dir": tmp_path / "out",
        "processed_dir": processed_dir,
    }


class SlowClient(FakeClient):
    def label(self, system_prompt: str, user_message: str) -> LabelResult:
        time.sleep(0.2)
        return super().label(system_prompt, user_message)


def test_ctrl_c_cancels_queued_and_saves_in_flight(tmp_path, tree_path, processed_dir):
    args = run_args(tmp_path, tree_path, processed_dir)
    client = SlowClient()

    def press_ctrl_c(done, total):
        if done == 1:
            raise KeyboardInterrupt

    # 5 rows, 1 per call, 1 at a time: call 1 is saved, then Ctrl-C while call 2 runs.
    report = run(cfg=cfg(rows_per_request=1, concurrency=1), client=client, on_progress=press_ctrl_c, **args)
    assert report["summary"]["interrupted"] is True
    assert len(client.calls) < 5  # queued calls were cancelled, not sent

    # Every call that was made (including the one in flight) was saved.
    sent = {r["title"] for c in client.calls for r in c}
    written = [json.loads(line)["title"] for line in (args["out_dir"] / "train_negatives.jsonl").read_text().splitlines()]
    assert sorted(written) == sorted(sent)
    assert report["summary"]["rows_written"] == len(sent)
    assert report["summary"]["rows_remaining"] == 5 - len(sent)

    # Re-running finishes the rest without redoing anything.
    rest = FakeClient()
    run(cfg=cfg(rows_per_request=1, concurrency=1), client=rest, **args)
    assert {r["title"] for c in rest.calls for r in c}.isdisjoint(sent)
    assert select_rows("train", args["out_dir"], processed_dir).height == 0


def test_resume_after_cut_off_line(tmp_path, tree_path, processed_dir):
    args = run_args(tmp_path, tree_path, processed_dir)
    args["out_dir"].mkdir()
    neg = args["out_dir"] / "train_negatives.jsonl"
    good = {"row_id": 0, "title": "bed a", "label_id": 3, "label_path": "x", "neg": {"s": [], "c": [], "x": []}}
    neg.write_text(json.dumps(good) + "\n" + '{"row_id": 1, "title": "bed b", "lab', encoding="utf-8")

    assert done_row_ids(neg) == {0}  # the broken line is skipped, not a crash
    client = FakeClient()
    run(cfg=cfg(rows_per_request=2), client=client, **args)

    # Row 1's cut-off line was dropped and the row redone; every line is valid JSON.
    assert sorted(r["title"] for c in client.calls for r in c) == ["bed b", "bed c", "bed d", "bed e"]
    lines = neg.read_text().splitlines()
    assert sorted(json.loads(line)["row_id"] for line in lines) == [0, 1, 2, 4, 5]


def test_repair_jsonl_tail(tmp_path):
    path = tmp_path / "f.jsonl"
    path.write_text('{"a": 1}\n{"a": 2}\n')
    assert repair_jsonl_tail(path) is False  # already clean

    path.write_text('{"a": 1}\n{"a": 2')
    assert repair_jsonl_tail(path) is True
    assert path.read_text() == '{"a": 1}\n'  # partial line removed

    path.write_text('{"a": 1}\n{"a": 2}')
    assert repair_jsonl_tail(path) is True
    assert path.read_text() == '{"a": 1}\n{"a": 2}\n'  # complete line, just missing its newline

    assert repair_jsonl_tail(tmp_path / "missing.jsonl") is False


def test_reasoning_none_is_sent(system_prompt):
    # "none" turns reasoning off and must reach the API; leaving it out would mean the
    # model's default (medium on gpt-5.6-sol).
    kw = client(reasoning_effort="none").request_kwargs(system_prompt, "rows")
    assert kw["reasoning"] == {"effort": "none"}


def test_store_option(system_prompt):
    assert client().request_kwargs(system_prompt, "rows")["store"] is False
    assert client(store=True).request_kwargs(system_prompt, "rows")["store"] is True
