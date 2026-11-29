from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from tqdm.auto import tqdm
from transformers import AutoTokenizer

Kind = Literal["query", "passage"]
Pooling = Literal["mean", "cls", "last"]


@dataclass(frozen=True)
class EncoderConfig:
    model: str
    pooling: Pooling = "mean"
    normalize: bool = True
    query_prefix: str = ""
    passage_prefix: str = ""
    max_length: int = 128
    batch_size: int = 64
    device: str = "auto"
    dtype: Literal["fp32", "fp16", "bf16"] = "fp32"

    def __post_init__(self):
        if self.pooling not in ("mean", "cls", "last"):
            raise ValueError(f"unknown pooling: {self.pooling}")
        if self.dtype not in ("fp32", "fp16", "bf16"):
            raise ValueError(f"unknown dtype: {self.dtype}")

    @property
    def name(self) -> str:
        identity = {
            "model": self.model,
            "pooling": self.pooling,
            "normalize": self.normalize,
            "query_prefix": self.query_prefix,
            "passage_prefix": self.passage_prefix,
            "max_length": self.max_length,
            "dtype": self.dtype,
        }
        digest = hashlib.sha1(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:8]
        short = self.model.rstrip("/").split("/")[-1]
        return f"{short}_{self.pooling}_{digest}"


# Qwen3-Embedding's query instruction for this task (configs/encoder.yaml's query_prefix).
QWEN3_QUERY_PREFIX = ("Instruct: Given an e-commerce product title or shopping search query, retrieve the "
                      "Google Product Taxonomy category that best describes the product\nQuery:")
# The same task when the query is "Title: ...\nDescription: ..." (product_text, mode "title_desc").
QWEN3_QUERY_PREFIX_TITLE_DESC = ("Instruct: Given an e-commerce product's title and description, retrieve the "
                                 "Google Product Taxonomy category that best describes the product\nQuery:")


def pool(hidden: np.ndarray, mask: np.ndarray, method: Pooling) -> np.ndarray:
    """hidden: (B, T, H) token embeddings, mask: (B, T) attention mask -> (B, H)."""
    if method == "cls":
        return hidden[:, 0]

    if method == "mean":
        m = mask[..., None].astype(np.float32)
        summed = (hidden * m).sum(axis=1)
        counts = np.clip(m.sum(axis=1), 1e-9, None)
        return summed / counts

    if method == "last":
        T = mask.shape[1]
        last = T - 1 - np.argmax(mask[:, ::-1], axis=1)
        return hidden[np.arange(hidden.shape[0]), last]

    raise ValueError(method)


def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(norms, 1e-12, None)


class BaseEncoder(ABC):
    def __init__(self, config: EncoderConfig, tokenizer_source: str | Path | None = None):
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_source or config.model))

    @property
    def name(self) -> str:
        return self.config.name

    @property
    @abstractmethod
    def dim(self) -> int: ...

    @abstractmethod
    def _forward(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        """Tokenized batch (numpy int arrays) -> last_hidden_state (B, T, H) as float32 numpy."""

    def encode(
        self,
        texts: Sequence[str],
        kind: Kind = "passage",
        show_progress: bool | None = None,
    ) -> np.ndarray:
        if isinstance(texts, str):
            raise TypeError("encode() takes a list of strings, not a single string")
        if kind not in ("query", "passage"):
            raise ValueError(f"kind must be 'query' or 'passage', got {kind!r}")

        n = len(texts)
        if n == 0:
            return np.empty((0, self.dim), dtype=np.float32)

        cfg = self.config
        prefix = cfg.query_prefix if kind == "query" else cfg.passage_prefix
        texts = [prefix + t for t in texts]

        # Sort longest-first so each batch pads to similar lengths (big speedup),
        # and an out-of-memory error shows up on the first batch, not the last.
        order = np.argsort([-len(t) for t in texts], kind="stable")
        out = np.empty((n, self.dim), dtype=np.float32)

        starts = range(0, n, cfg.batch_size)
        if show_progress is None:
            show_progress = len(starts) > 10

        for start in tqdm(starts, disable=not show_progress, desc=f"encode[{kind}]"):
            idx = order[start : start + cfg.batch_size]
            batch = [texts[i] for i in idx]
            inputs = dict(
                self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=cfg.max_length,
                    return_tensors="np",
                )
            )
            hidden = self._forward(inputs)
            out[idx] = pool(hidden, inputs["attention_mask"], cfg.pooling)  # scatter back to original order

        return l2_normalize(out) if cfg.normalize else out
