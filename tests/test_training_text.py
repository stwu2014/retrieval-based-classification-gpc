"""The title / title + description switch: one flag sets every setting that has to agree."""

from __future__ import annotations

import pytest

from retrieval_based_classification.encoders import QWEN3_QUERY_PREFIX_TITLE_DESC
from retrieval_based_classification.reranker import INSTRUCTION_TITLE_DESC
from retrieval_based_classification.training import (
    EmbedTaskConfig,
    ModelConfig,
    RerankTaskConfig,
    description_settings,
    text_mode,
)


def test_off_is_exactly_the_title_only_defaults():
    # Existing title-only runs must resume: their saved configs equal what the flag produces when off.
    m, t = description_settings(False, "embedding")
    assert ModelConfig(kind="embedding", **m) == ModelConfig(kind="embedding")
    assert EmbedTaskConfig(**t) == EmbedTaskConfig()
    m, t = description_settings(False, "reranker")
    assert ModelConfig(kind="reranker", **m) == ModelConfig(kind="reranker")
    assert RerankTaskConfig(**t) == RerankTaskConfig()


def test_on_sets_text_field_files_and_instruction():
    m, t = description_settings(True, "embedding")
    model, task = ModelConfig(kind="embedding", **m), EmbedTaskConfig(**t)
    assert model.query_prefix == QWEN3_QUERY_PREFIX_TITLE_DESC
    assert (task.text, task.description_field) == ("title_desc", "description_en")
    assert task.negatives_file.endswith("train_negatives_desc_en.jsonl")
    assert task.hf_data_path == "negatives/train_negatives_desc_en.jsonl"

    m, t = description_settings(True, "reranker")
    model, task = ModelConfig(kind="reranker", **m), RerankTaskConfig(**t)
    assert model.instruction == INSTRUCTION_TITLE_DESC
    assert (task.text, task.description_field) == ("title_desc", "description_en")
    assert task.train_file == "data/processed/rerank_desc/train_groups.jsonl"
    assert task.hf_val_path == "rerank_desc/val_groups.jsonl"


def test_text_mode_and_bad_kind():
    assert (text_mode(True), text_mode(False)) == ("title_desc", "title")
    with pytest.raises(ValueError, match="kind"):
        description_settings(True, "classifier")
