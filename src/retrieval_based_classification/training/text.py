"""Train on the title only, or on the English title + description: one switch for every
setting that has to agree (``text``, the description field, the data files and the model's
instruction)::

    model_kw, task_kw = description_settings(USE_DESCRIPTION, "embedding")
    cfg = RunConfig(model=ModelConfig(kind="embedding", ..., **model_kw),
                    task=EmbedTaskConfig(..., **task_kw), ...)

Title + description data: the embedder trains on ``train_negatives_desc_en.jsonl``
(notebooks/llm_translate_desc.ipynb section 5), the reranker on groups built from it
(notebooks/rerank_data.ipynb with ``USE_DESCRIPTION = True`` -> ``data/processed/rerank_desc/``).
Evaluate those models with ``text="title_desc"`` (the same instruction and English text).
"""

from __future__ import annotations

from ..encoders import QWEN3_QUERY_PREFIX, QWEN3_QUERY_PREFIX_TITLE_DESC
from ..reranker import DEFAULT_INSTRUCTION, INSTRUCTION_TITLE_DESC

KINDS = ("embedding", "reranker")

# The title + description data files (local path relative to the project, path in the HF dataset repo).
EMBED_DESC_NEGATIVES = ("data/processed/negatives/train_negatives_desc_en.jsonl", "negatives/train_negatives_desc_en.jsonl")
RERANK_DESC_DIR = ("data/processed/rerank_desc", "rerank_desc")


def text_mode(use_description: bool) -> str:
    """``"title_desc"`` or ``"title"``: the ``text`` setting of the tasks and the evaluation."""
    return "title_desc" if use_description else "title"


def description_settings(use_description: bool, kind: str) -> tuple[dict, dict]:
    """``(ModelConfig kwargs, task config kwargs)`` for ``kind`` ("embedding" | "reranker").
    Off: the title-only defaults. On: ``text="title_desc"`` with the English descriptions
    (``description_en``), the title + description data files and the title + description
    instruction."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    text = text_mode(use_description)
    if kind == "embedding":
        model = {"query_prefix": QWEN3_QUERY_PREFIX_TITLE_DESC if use_description else QWEN3_QUERY_PREFIX}
        task = {"text": text}
        if use_description:
            local, remote = EMBED_DESC_NEGATIVES
            task |= {"description_field": "description_en", "negatives_file": local, "hf_data_path": remote}
        return model, task
    model = {"instruction": INSTRUCTION_TITLE_DESC if use_description else DEFAULT_INSTRUCTION}
    task = {"text": text}
    if use_description:
        local, remote = RERANK_DESC_DIR
        task |= {"description_field": "description_en",
                 "train_file": f"{local}/train_groups.jsonl", "val_file": f"{local}/val_groups.jsonl",
                 "hf_train_path": f"{remote}/train_groups.jsonl", "hf_val_path": f"{remote}/val_groups.jsonl"}
    return model, task
