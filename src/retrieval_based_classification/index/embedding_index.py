"""LanceDB taxonomy indexes, one per embedding model, from a notebook or script.

Every embedding model gets its own table: the 5,595 Google Product Taxonomy categories
embedded by *that* model (vector width 1024 / 2560 / 4096 for 0.6B / 4B / 8B). Tables use
the project's format (``index.tables.category_table``: id, path, depth, l1, the encoder
fingerprint, vector), so the same table also works with ``evaluation.retrieval``, the L1
routers and two-stage search once a config yaml points at it (``EmbeddingIndex.write_config``).

Two ways to build one:

- ``EmbeddingIndex.build(encoder, ...)``: any encoder with the project's interface
  (``encode(texts, kind)``, ``dim``, ``config``), e.g. a model under training via
  ``TrainableEmbedder.as_encoder(model_ref)`` (the base model before training, a run's best
  weights). ``model_ref`` names the weights: it goes into the fingerprint, so a table can't
  be searched with different weights by mistake.
- ``EmbeddingIndex.build_pretrained(checkpoint, ...)``: weights on the Hub or on disk
  (e.g. ``Qwen/Qwen3-Embedding-4B``, ``swu612/rbc-qwen3-emb-full-en-masking-v1``), loaded
  with the project's inference encoder.

Usage in a notebook::

    idx = EmbeddingIndex.build(model.as_encoder("runs/lora-en-v2@best"), tag="lora-en-v2", db_dir=DB)
    idx.search(["Herren Wandersocken"], k=5)          # LanceDB search, list of hits per title
    ids, scores = idx.topk(idx.encode_queries(titles), k=20)   # exact top-k on GPU, for evaluation
    idx = EmbeddingIndex.open(DB, idx.table, encoder=idx.encoder)   # later / in another session
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import yaml

from ..encoders import QWEN3_QUERY_PREFIX, EncoderConfig, load_encoder
from ..paths import LANCEDB_DIR
from .tables import (
    GPC_TAXONOMY,
    IndexConfig,
    build_taxonomy_index,
    existing_tables,
    search_categories,
)


def table_name(size: str, dim: int, tag: str) -> str:
    """The project's naming scheme, e.g. ``qwen3-embedding-4B-2560D-lora-en-v2``."""
    if not tag or any(c in tag for c in " /\\'\""):
        raise ValueError(f"tag must be a non-empty name without spaces, slashes or quotes: {tag!r}")
    return f"qwen3-embedding-{size}-{dim}D-{tag}"


class EmbeddingIndex:
    """One embedder's taxonomy table, with search helpers."""

    def __init__(self, db_dir: str | Path, table: str, encoder):
        import lancedb

        self.db_dir, self.table, self.encoder = Path(db_dir), table, encoder
        self.config = IndexConfig(encoder=encoder.config, table=table)
        db = lancedb.connect(str(self.db_dir))
        if table not in existing_tables(db):
            raise FileNotFoundError(f"no table {table!r} in {db_dir}; build it first")
        self._table = db.open_table(table)
        head = self._table.head(1).to_pylist()
        built_with = head[0].get("encoder") if head else None
        if built_with != encoder.config.name:
            raise ValueError(f"table {table!r} was built with encoder {built_with!r}, not {encoder.config.name!r} "
                             "(different weights or settings): rebuild it or use the matching encoder")
        self._ids: np.ndarray | None = None
        self._vectors: torch.Tensor | None = None

    # --- building -----------------------------------------------------------------------

    @classmethod
    def build(cls, encoder, tag: str, db_dir: str | Path = LANCEDB_DIR, taxonomy: str | Path = GPC_TAXONOMY,
              overwrite: bool = False, size: str | None = None) -> EmbeddingIndex:
        """Embed every category with ``encoder`` (e.g. ``model.as_encoder(model_ref)``) into
        the table ``qwen3-embedding-<size>-<dim>D-<tag>``. ``size`` defaults to the encoder's."""
        size = size or getattr(encoder, "size", None)
        if size is None:
            raise ValueError("pass size= (0.6B / 4B / 8B): this encoder doesn't say")
        table = table_name(size, encoder.dim, tag)
        build_taxonomy_index(IndexConfig(encoder.config, table), taxonomy, db_dir, overwrite, encoder=encoder)
        return cls(db_dir, table, encoder)

    @classmethod
    def build_pretrained(cls, checkpoint: str, size: str, tag: str, db_dir: str | Path = LANCEDB_DIR,
                         taxonomy: str | Path = GPC_TAXONOMY, overwrite: bool = False, device: str = "auto",
                         dtype: str = "fp32", batch_size: int = 64, max_length: int = 128,
                         query_prefix: str | None = None, passage_prefix: str = "") -> EmbeddingIndex:
        """Embed every category with saved weights (Hub repo or folder) via the project's
        inference encoder, the same one ``evaluation.retrieval`` uses."""
        cfg = EncoderConfig(model=checkpoint, pooling="last", normalize=True,
                            query_prefix=QWEN3_QUERY_PREFIX if query_prefix is None else query_prefix,
                            passage_prefix=passage_prefix, max_length=max_length, batch_size=batch_size,
                            device=device, dtype=dtype)
        encoder = load_encoder(cfg)
        table = table_name(size, encoder.dim, tag)
        build_taxonomy_index(IndexConfig(cfg, table), taxonomy, db_dir, overwrite, encoder=encoder)
        return cls(db_dir, table, encoder)

    @classmethod
    def open(cls, db_dir: str | Path, table: str, encoder) -> EmbeddingIndex:
        """An existing table, with the encoder it was built with (checked)."""
        return cls(db_dir, table, encoder)

    # --- using --------------------------------------------------------------------------

    def __len__(self) -> int:
        return self._table.count_rows()

    def __repr__(self) -> str:
        return f"EmbeddingIndex({self.table!r}, {len(self)} categories, {self.encoder.dim}D, encoder {self.encoder.config.name})"

    def search(self, titles: Sequence[str], k: int = 10, where: str | None = None) -> list[list[dict]]:
        """LanceDB search: top-``k`` categories per title (id, path, name, depth, is_leaf,
        _distance), closest first. ``where`` filters first, e.g. ``sql_in("l1", [...])``."""
        return search_categories(titles, self.config, k, self.db_dir, encoder=self.encoder, where=where)

    def encode_queries(self, titles: Sequence[str]) -> np.ndarray:
        return self.encoder.encode(list(titles), kind="query")

    def category_vectors(self, device: str | torch.device | None = None) -> tuple[np.ndarray, torch.Tensor]:
        """(category ids, unit vectors) of the whole table, cached; on ``device`` if given."""
        if self._ids is None:
            data = self._table.to_arrow().select(["id", "vector"])
            self._ids = np.asarray(data["id"].to_pylist(), dtype=np.int64)
            self._vectors = torch.from_numpy(np.asarray(data["vector"].to_pylist(), dtype=np.float32))
        vec = self._vectors if device is None else self._vectors.to(device)
        return self._ids, vec

    def topk(self, query_vectors: np.ndarray | torch.Tensor, k: int = 20, device: str | torch.device | None = None,
             chunk: int = 4096) -> tuple[np.ndarray, np.ndarray]:
        """Exact cosine top-``k`` for already-embedded queries: (category ids, scores), each
        (n, k), best first. A matrix product over all categories (on GPU if ``device``):
        the same ranking as ``search`` (both are exact), much faster for thousands of titles."""
        ids, cat = self.category_vectors(device)
        q = torch.as_tensor(query_vectors, dtype=torch.float32)
        out_ids, out_scores = [], []
        for s in range(0, len(q), chunk):
            sim = q[s : s + chunk].to(cat.device) @ cat.T
            val, pos = sim.topk(min(k, sim.shape[1]), dim=1)
            out_ids.append(ids[pos.cpu().numpy()])
            out_scores.append(val.cpu().numpy())
        return np.concatenate(out_ids), np.concatenate(out_scores)

    def write_config(self, path: str | Path) -> Path:
        """A config yaml (``table:`` + ``encoder:``) that ``evaluation.retrieval`` and the other
        config-driven tools accept. They load ``model`` with the inference encoder, so
        this is only useful when the encoder's model reference is loadable: a Hub repo or a
        folder with the final weights (``build_pretrained``, or ``build`` with such a
        ``model_ref``)."""
        cfg = self.encoder.config
        raw = {"table": self.table, "encoder": {k: getattr(cfg, k) for k in (
            "model", "pooling", "normalize", "query_prefix", "passage_prefix", "max_length", "batch_size", "dtype")}}
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True, width=1000), encoding="utf-8")
        return p


def list_indexes(db_dir: str | Path = LANCEDB_DIR) -> list[str]:
    """Table names in a LanceDB folder (one per embedder)."""
    import lancedb

    return sorted(existing_tables(lancedb.connect(str(db_dir))))
