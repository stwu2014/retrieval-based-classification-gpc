"""Cross-encoder reranking with Qwen3-Reranker.

The embedding model shortlists the top-k categories for a title; the reranker reads the
title and each candidate's full path *together* and scores how well the category fits.
Qwen3-Reranker is a causal LM asked to answer "yes" or "no"; the score is P("yes") over
{"no", "yes"} at the last position, in [0, 1]. The prompt format follows the model card
(https://huggingface.co/Qwen/Qwen3-Reranker-0.6B): a fixed system prompt, then
``<Instruct>: ...\\n<Query>: ...\\n<Document>: ...``, then an empty think block.

The instruction is task-specific (the card reports 1-5% from a tailored instruction) and
asks for the *most specific* category, since fine-tuned embedding models tend to rank the
gold's parent first.
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from tqdm.auto import tqdm

from ..paths import CONFIGS_DIR

RERANKER_CONFIG = CONFIGS_DIR / "reranker.yaml"

SYSTEM_PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the "
    'Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
)
ASSISTANT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
DEFAULT_INSTRUCTION = (
    "Given an e-commerce product title, judge whether the Google Product Taxonomy category is the "
    "most specific correct category for the product"
)


# The same judgement when the query is "Title: ...\nDescription: ..." (product_text, mode "title_desc").
INSTRUCTION_TITLE_DESC = (
    "Given an e-commerce product's title and description, judge whether the Google Product Taxonomy "
    "category is the most specific correct category for the product"
)


def format_pair(instruction: str, query: str, document: str) -> str:
    """The user-turn content for one (title, category) pair, as on the model card."""
    return f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {document}"


class PairEncoder:
    """Qwen3-Reranker inputs for (title, category) pairs: system prefix + user turn + empty
    think block, left-padded so the answer position is last. Shared by inference
    (``QwenReranker``) and training (``training.models.TrainableReranker``), so both see
    exactly the same tokens."""

    def __init__(self, tokenizer, instruction: str = DEFAULT_INSTRUCTION, max_length: int = 512):
        self.tokenizer, self.instruction, self.max_length = tokenizer, instruction, max_length
        self.prefix_ids = tokenizer.encode(SYSTEM_PREFIX, add_special_tokens=False)
        self.suffix_ids = tokenizer.encode(ASSISTANT_SUFFIX, add_special_tokens=False)
        self.yes_id = tokenizer.convert_tokens_to_ids("yes")
        self.no_id = tokenizer.convert_tokens_to_ids("no")
        if max_length <= len(self.prefix_ids) + len(self.suffix_ids):
            raise ValueError(f"max_length {max_length} leaves no room for the pair text")

    def texts(self, queries: Sequence[str], documents: Sequence[str]) -> list[str]:
        """Formatted pairs. A pair too long for ``max_length`` has its *query* shortened (e.g.
        a long description), never the category: ``batch`` truncates from the end, which
        would cut the Document. Pairs that fit are left exactly as they were."""
        if len(queries) != len(documents):
            raise ValueError(f"{len(queries)} queries but {len(documents)} documents")
        room = self.max_length - len(self.prefix_ids) - len(self.suffix_ids)
        out = []
        for q, d in zip(queries, documents):
            t = format_pair(self.instruction, q, d)
            # Each token is at least one byte, so a pair within `room` bytes always fits.
            out.append(t if len(t.encode("utf-8")) <= room else self._fit(q, d, room))
        return out

    def _fit(self, query: str, document: str, room: int) -> str:
        t = format_pair(self.instruction, query, document)
        for _ in range(4):
            over = len(self.tokenizer.encode(t, add_special_tokens=False)) - room
            if over <= 0:
                return t
            q_ids = self.tokenizer.encode(query, add_special_tokens=False)
            keep = len(q_ids) - over - 8  # a little slack: re-tokenizing can shift a few tokens
            if keep < 1:
                break
            query = self.tokenizer.decode(q_ids[:keep]).rstrip() + "..."
            t = format_pair(self.instruction, query, document)
        return t  # nothing left to cut: batch() truncates (the instruction + category alone are too long)

    def batch(self, texts: Sequence[str]) -> dict:
        """Tokenized, left-padded torch tensors (on CPU) for already formatted pair texts."""
        room = self.max_length - len(self.prefix_ids) - len(self.suffix_ids)
        enc = self.tokenizer(list(texts), padding=False, truncation="longest_first", max_length=room,
                             add_special_tokens=False, return_attention_mask=False)
        ids = [self.prefix_ids + x + self.suffix_ids for x in enc["input_ids"]]
        return dict(self.tokenizer.pad({"input_ids": ids}, padding=True, return_tensors="pt"))

    def yes_minus_no(self, last_logits):
        """Score s = logit(yes) - logit(no) at the last position; P(yes) = sigmoid(s)."""
        return last_logits[:, self.yes_id].float() - last_logits[:, self.no_id].float()


@dataclass(frozen=True)
class RerankerConfig:
    model: str = "Qwen/Qwen3-Reranker-0.6B"
    instruction: str = DEFAULT_INSTRUCTION
    max_length: int = 512  # titles + category paths are far shorter
    batch_size: int = 16
    device: str = "auto"
    dtype: Literal["fp32", "fp16", "bf16"] = "fp32"

    def __post_init__(self):
        if self.dtype not in ("fp32", "fp16", "bf16"):
            raise ValueError(f"unknown dtype: {self.dtype}")

    @property
    def name(self) -> str:
        """Short fingerprint of everything that changes scores, e.g. ``Qwen3-Reranker-0.6B_1a2b3c4d``."""
        identity = {"model": self.model, "instruction": self.instruction, "max_length": self.max_length,
                    "dtype": self.dtype}
        digest = hashlib.sha1(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:8]
        return f"{self.model.rstrip('/').split('/')[-1]}_{digest}"

    @classmethod
    def from_yaml(cls, path: str | Path = RERANKER_CONFIG) -> RerankerConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls(**(raw.get("reranker") or {}))

    def to_dict(self) -> dict:
        return asdict(self)


class BaseReranker(ABC):
    def __init__(self, config: RerankerConfig):
        self.config = config

    @abstractmethod
    def score(self, queries: Sequence[str], documents: Sequence[str], show_progress: bool = False) -> np.ndarray:
        """One relevance score per (query, document) pair, higher = better; shape (N,)."""


class QwenReranker(BaseReranker):
    """Qwen3-Reranker via transformers (any size: 0.6B / 4B / 8B)."""

    def __init__(self, config: RerankerConfig):
        super().__init__(config)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from ..encoders.torch_backend import _DTYPES, resolve_device

        self.torch = torch
        self.device = resolve_device(config.device)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, padding_side="left")
        self.model = (
            AutoModelForCausalLM.from_pretrained(config.model, dtype=_DTYPES[config.dtype]).to(self.device).eval()
        )
        self.pairs = PairEncoder(self.tokenizer, config.instruction, config.max_length)

    def _batch(self, texts: list[str]) -> dict:
        return {k: v.to(self.device) for k, v in self.pairs.batch(texts).items()}

    def score(self, queries: Sequence[str], documents: Sequence[str], show_progress: bool = False) -> np.ndarray:
        torch = self.torch
        texts = self.pairs.texts(queries, documents)
        order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))  # similar lengths per batch
        out = np.empty(len(texts), dtype=np.float32)
        bs = self.config.batch_size
        with torch.inference_mode():
            for s in tqdm(range(0, len(order), bs), desc="rerank", disable=not show_progress):
                idx = order[s : s + bs]
                # logits_to_keep=1: only the last position's vocab logits (the full
                # batch x length x 151k tensor is most of the time and memory otherwise)
                logits = self.model(**self._batch([texts[i] for i in idx]), logits_to_keep=1).logits[:, -1, :]
                pair = torch.stack([logits[:, self.pairs.no_id], logits[:, self.pairs.yes_id]], dim=1).float()
                out[idx] = torch.log_softmax(pair, dim=1)[:, 1].exp().cpu().numpy()
        return out


def load_reranker(config: RerankerConfig) -> BaseReranker:
    return QwenReranker(config)
