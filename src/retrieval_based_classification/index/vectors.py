"""Category and title vectors for an encoder config, cached on disk.

- ``load_index_vectors``: every category's vector from the encoder's LanceDB table.
- ``embed_titles``: query vectors for titles, cached per encoder in
  ``artifacts/embeddings/<encoder>/titles<tag>.npz`` (only uncached titles are embedded).
- ``LazyEncoder``: loads the model on first use, so fully cached runs never load it.

Used by ``data.rerank`` (mining negatives) and notebooks/label_audit.ipynb. Moved out of the parent-level
experiment (``src/trash/parents.py``) when that was retired.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ..paths import EMBEDDINGS_DIR, LANCEDB_DIR
from .tables import IndexConfig, existing_tables


def load_index_vectors(index: IndexConfig, db_dir: str | Path = LANCEDB_DIR) -> tuple[np.ndarray, list[str], np.ndarray]:
    """``(ids, paths, vectors)`` of every category in ``index.table`` (L2-normalised).
    Refuses a table built with a different encoder, like ``search_categories``."""
    import lancedb

    db = lancedb.connect(str(db_dir))
    if index.table not in existing_tables(db):
        raise FileNotFoundError(f"no table {index.table!r} in {db_dir}; build it with index.EmbeddingIndex / evaluation.ensure_index (or index.tables.build_taxonomy_index)")
    t = db.open_table(index.table).to_arrow().select(["id", "path", "vector", "encoder"])
    built_with = set(t["encoder"].to_pylist())
    if built_with != {index.encoder.name}:
        raise ValueError(f"table {index.table!r} was built with encoder {sorted(built_with)}, "
                         f"but the config gives {index.encoder.name!r}")
    vec = t["vector"].combine_chunks()
    dim = vec.type.list_size
    vectors = vec.flatten().to_numpy(zero_copy_only=False).astype(np.float32).reshape(-1, dim)
    return np.asarray(t["id"].to_pylist(), dtype=np.int64), t["path"].to_pylist(), vectors


class LazyEncoder:
    """Loads the model on the first ``encode`` call, so fully cached runs never load it and
    titles and passages share one load."""

    def __init__(self, config):
        self.config = config
        self._enc = None

    def encode(self, *args, **kwargs):
        if self._enc is None:
            from ..encoders import load_encoder

            self._enc = load_encoder(self.config)
        return self._enc.encode(*args, **kwargs)


def embed_titles(
    titles: Sequence[str], index: IndexConfig, encoder=None, cache_dir: Path | None = EMBEDDINGS_DIR, tag: str = ""
) -> np.ndarray:
    """Query vectors for ``titles`` (with the encoder's instruction), cached per encoder
    in ``cache_dir/<encoder>/titles<tag>.npz`` so re-scoring doesn't re-embed."""
    return _embed_cached(titles, index, encoder, cache_dir, f"titles{tag}.npz", "query")


def _embed_cached(
    texts: Sequence[str], index: IndexConfig, encoder, cache_dir: Path | None, filename: str, kind: str
) -> np.ndarray:
    """``encoder.encode(texts, kind)``, cached by text in ``cache_dir/<encoder>/<filename>``.
    The encoder's name covers its prefixes, so a different instruction gets its own cache."""
    titles = list(texts)
    cache, known = None, {}
    if cache_dir is not None:
        cache = cache_dir / index.encoder.name / filename
        if cache.exists():
            z = np.load(cache, allow_pickle=False)
            known = dict(zip(z["titles"].tolist(), z["vectors"]))
    missing = list(dict.fromkeys(t for t in titles if t not in known))  # only embed what the cache lacks
    if missing:
        if encoder is None:
            from ..encoders import load_encoder

            encoder = load_encoder(index.encoder)
        new = np.asarray(encoder.encode(missing, kind=kind, show_progress=True), dtype=np.float32)
        known.update(zip(missing, new))
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, titles=np.array(list(known)), vectors=np.stack(list(known.values())))
    return np.stack([known[t] for t in titles]).astype(np.float32, copy=False)


_LazyEncoder = LazyEncoder  # old name
