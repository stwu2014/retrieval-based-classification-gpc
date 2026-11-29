"""Encoder tests.

Fast (pure numpy, no model):   uv run pytest tests/test_encoders.py -m "not slow"
Everything with the real model: uv run pytest tests/test_encoders.py

Device defaults to CPU for deterministic results; override with RBC_TEST_DEVICE=mps.
"""

from __future__ import annotations

import copy
import os
import re
from dataclasses import replace

import numpy as np
import pytest

from retrieval_based_classification.encoders import (
    EncoderConfig,
    l2_normalize,
    load_encoder,
    pool,
)

QWEN_MODEL = "Qwen/Qwen3-Embedding-0.6B"
QWEN_DIM = 1024
# Qwen3-Embedding uses an instruction on queries only; documents get no prefix.
# Format from the model card: "Instruct: {task}\nQuery:{query}"
QWEN_QUERY_PREFIX = (
    "Instruct: Given a product title, retrieve product titles from the same category\nQuery:"
)
TEST_DEVICE = os.environ.get("RBC_TEST_DEVICE", "cpu")

slow = pytest.mark.slow


def qwen_config(**overrides) -> EncoderConfig:
    base = dict(
        model=QWEN_MODEL,
        pooling="last",          # decoder model: the last real token summarizes the sequence
        normalize=True,
        query_prefix=QWEN_QUERY_PREFIX,
        passage_prefix="",
        max_length=128,
        batch_size=2,            # small on purpose so tests cross batch boundaries
        device=TEST_DEVICE,
    )
    base.update(overrides)
    return EncoderConfig(**base)


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity between two (N, D) arrays."""
    a, b = l2_normalize(a), l2_normalize(b)
    return (a * b).sum(axis=1)


# =====================================================================
# Fast tests: pure functions and config, no model download
# =====================================================================


class TestPool:
    def test_mean_ignores_padding(self):
        hidden = np.array([[[1.0], [3.0], [100.0]]], dtype=np.float32)  # last token is padding
        mask = np.array([[1, 1, 0]])
        np.testing.assert_allclose(pool(hidden, mask, "mean"), [[2.0]])

    def test_cls_takes_first_token(self):
        hidden = np.array([[[4.0], [5.0], [6.0]]], dtype=np.float32)
        mask = np.array([[1, 1, 1]])
        np.testing.assert_allclose(pool(hidden, mask, "cls"), [[4.0]])

    def test_last_with_right_padding(self):
        hidden = np.array([[[1.0], [7.0], [0.0]]], dtype=np.float32)
        mask = np.array([[1, 1, 0]])
        np.testing.assert_allclose(pool(hidden, mask, "last"), [[7.0]])

    def test_last_with_left_padding(self):
        # Qwen3-Embedding pads on the left
        hidden = np.array([[[0.0], [5.0], [7.0]]], dtype=np.float32)
        mask = np.array([[0, 1, 1]])
        np.testing.assert_allclose(pool(hidden, mask, "last"), [[7.0]])

    def test_last_mixed_batch(self):
        hidden = np.array(
            [
                [[1.0], [2.0], [3.0]],   # no padding -> 3
                [[0.0], [0.0], [9.0]],   # left padded -> 9
            ],
            dtype=np.float32,
        )
        mask = np.array([[1, 1, 1], [0, 0, 1]])
        np.testing.assert_allclose(pool(hidden, mask, "last"), [[3.0], [9.0]])

    def test_unknown_method_raises(self):
        with pytest.raises(ValueError):
            pool(np.zeros((1, 1, 1), np.float32), np.ones((1, 1)), "max")


def test_l2_normalize_unit_rows():
    x = np.array([[3.0, 4.0], [1.0, 0.0]], dtype=np.float32)
    np.testing.assert_allclose(np.linalg.norm(l2_normalize(x), axis=1), 1.0, atol=1e-6)


def test_l2_normalize_zero_vector_has_no_nan():
    assert not np.isnan(l2_normalize(np.zeros((1, 4), np.float32))).any()


def test_config_rejects_unknown_pooling():
    with pytest.raises(ValueError):
        EncoderConfig(model=QWEN_MODEL, pooling="max")


def test_config_rejects_unknown_dtype():
    with pytest.raises(ValueError):
        EncoderConfig(model=QWEN_MODEL, dtype="int8")


def test_name_ignores_runtime_fields():
    a = qwen_config(batch_size=2, device="cpu")
    b = qwen_config(batch_size=256, device="mps")
    assert a.name == b.name


@pytest.mark.parametrize(
    "field, value",
    [
        ("pooling", "mean"),
        ("normalize", False),
        ("query_prefix", ""),
        ("passage_prefix", "passage: "),
        ("max_length", 64),
        ("dtype", "fp16"),
    ],
)
def test_name_changes_with_output_affecting_fields(field, value):
    assert qwen_config().name != qwen_config(**{field: value}).name


def test_name_is_safe_for_tables_and_paths():
    name = qwen_config().name
    assert name.startswith("Qwen3-Embedding-0.6B_last_")
    assert re.fullmatch(r"[A-Za-z0-9._-]+", name)


# =====================================================================
# Slow tests: real Qwen3-Embedding-0.6B
# =====================================================================


@pytest.fixture(scope="module")
def qwen():
    return load_encoder(qwen_config())


@slow
def test_dim(qwen):
    assert qwen.dim == QWEN_DIM


@slow
def test_shape_and_dtype(qwen):
    v = qwen.encode(["red running shoes", "kitchen knife set"])
    assert v.shape == (2, QWEN_DIM)
    assert v.dtype == np.float32
    assert np.isfinite(v).all()


@slow
def test_empty_input(qwen):
    assert qwen.encode([]).shape == (0, QWEN_DIM)


@slow
def test_rejects_bare_string(qwen):
    with pytest.raises(TypeError):
        qwen.encode("red running shoes")


@slow
def test_rejects_unknown_kind(qwen):
    with pytest.raises(ValueError):
        qwen.encode(["x"], kind="document")


@slow
def test_outputs_are_normalized(qwen):
    v = qwen.encode(["hello", "a longer product title with several words"])
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)


@slow
def test_deterministic(qwen):
    texts = ["wireless mouse", "cotton t-shirt"]
    np.testing.assert_allclose(qwen.encode(texts), qwen.encode(texts), atol=1e-6)


@slow
def test_batching_matches_one_at_a_time(qwen):
    """Covers length-sorting, scatter-back order, and padding across 3 batches (batch_size=2)."""
    texts = [
        "mug",
        "Apple iPhone 15 Pro Max 256GB Natural Titanium Unlocked",
        "dog leash",
        "Samsung 65-inch Class QLED 4K Smart TV with Alexa built-in",
        "yoga mat",
    ]
    batched = qwen.encode(texts)
    single = np.vstack([qwen.encode([t]) for t in texts])
    assert (cosine(batched, single) > 0.999).all()


@slow
def test_padding_does_not_change_embedding(qwen):
    alone = qwen.encode(["red shoes"])
    with_long = qwen.encode(["red shoes", "an extremely long product title " * 10])[:1]
    assert cosine(alone, with_long)[0] > 0.999


@slow
def test_query_prefix_is_applied(qwen):
    """kind='query' must equal encoding the instruction-prefixed text as a passage."""
    text = "bluetooth headphones"
    as_query = qwen.encode([text], kind="query")
    manual = qwen.encode([QWEN_QUERY_PREFIX + text], kind="passage")
    assert cosine(as_query, manual)[0] > 0.9999


@slow
def test_query_and_passage_differ(qwen):
    text = ["bluetooth headphones"]
    assert cosine(qwen.encode(text, kind="query"), qwen.encode(text, kind="passage"))[0] < 0.999


@slow
def test_truncation_respects_max_length(qwen):
    """Texts that only differ after max_length tokens must embed identically."""
    short = copy.copy(qwen)  # shares the loaded model and tokenizer, no reload
    short.config = replace(qwen.config, max_length=16)

    head = "stainless steel insulated water bottle " * 10
    a = short.encode([head + "blue"])
    b = short.encode([head + "completely different ending about lawn mowers"])
    assert cosine(a, b)[0] > 0.9999


@slow
def test_query_retrieves_related_product(qwen):
    q = qwen.encode(["wireless bluetooth headphones"], kind="query")
    passages = [
        "Sony noise cancelling over-ear headphones",
        "stainless steel frying pan 12 inch",
        "rubber dog chew toy",
    ]
    p = qwen.encode(passages, kind="passage")
    sims = (q @ p.T)[0]
    assert sims.argmax() == 0, dict(zip(passages, sims.round(3)))


@slow
def test_nearest_neighbour_shares_category(qwen):
    """Mini retrieval-classification check: each item's nearest other item is in its category."""
    items = [
        ("Electronics", "Logitech wireless optical mouse"),
        ("Electronics", "USB-C laptop charger 65W"),
        ("Kitchen", "nonstick ceramic frying pan"),
        ("Kitchen", "8-piece stainless steel knife block set"),
        ("Pet Supplies", "adjustable nylon dog collar"),
        ("Pet Supplies", "clumping cat litter 20 lb"),
    ]
    labels = [c for c, _ in items]
    v = qwen.encode([t for _, t in items], kind="passage")
    sims = v @ v.T
    np.fill_diagonal(sims, -np.inf)
    for i, j in enumerate(sims.argmax(axis=1)):
        assert labels[j] == labels[i], f"{items[i][1]!r} -> {items[j][1]!r}"
