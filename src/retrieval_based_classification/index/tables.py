"""Embed the Google Product Taxonomy into LanceDB, and search it with product titles.

Every category (all 5,595, not just leaves, since labels can be any level) is one row,
embedded from its full path ("Home & Garden > Kitchen & Dining > ...") as a passage, with
no instruction. Product titles are embedded as queries, with the encoder's
``query_prefix``. That is Qwen3-Embedding's intended asymmetric setup.

Each encoder config names its table (``table:`` in configs/encoder.yaml, e.g.
``qwen3-embedding-0.6B-1024D-default``), so a base and a fine-tuned model live side by
side. Every row also records the encoder's fingerprint (``EncoderConfig.name``, a hash
of the model and every setting that affects vectors), and search refuses a table built
with a different encoder, so an index is never queried with the wrong one. A ``<N>D``
in the table name is checked against the real vector size when indexing.

5.6k vectors need no ANN index; LanceDB does an exact (flat) search. Each row also has
its top-level category (``l1``), so a search can be limited to some branches
(``where="l1 IN (...)"``, used by two-stage routing); ``ensure_l1_column`` adds it to
tables built before the column existed, without re-embedding.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import yaml

from ..encoders import BaseEncoder, EncoderConfig, load_encoder
from ..paths import CONFIGS_DIR, DATA_RAW, LANCEDB_DIR
from ..taxonomy import SEP, Category, iter_tree, parse_taxonomy

ENCODER_CONFIG = CONFIGS_DIR / "encoder.yaml"
GPC_TAXONOMY = DATA_RAW / "google_product_taxonomy.txt"
RESULT_COLUMNS = ["id", "path", "name", "depth", "is_leaf"]
_DIM_IN_NAME = re.compile(r"(\d+)D(?![A-Za-z])")


@dataclass(frozen=True)
class IndexConfig:
    encoder: EncoderConfig
    table: str


def load_index_config(path: str | Path = ENCODER_CONFIG) -> IndexConfig:
    """Read ``table:`` and the ``encoder:`` block of a YAML config."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    missing = [k for k in ("table", "encoder") if not raw.get(k)]
    if missing:
        raise ValueError(f"{path}: missing {', '.join(missing)}")
    return IndexConfig(encoder=EncoderConfig(**raw["encoder"]), table=str(raw["table"]))


def declared_dim(table: str) -> int | None:
    """The dimension a table name declares, e.g. 1024 for "...-1024D-default"."""
    m = _DIM_IN_NAME.search(table)
    return int(m.group(1)) if m else None


def existing_tables(db) -> set[str]:
    """All table names in a LanceDB connection (``list_tables`` returns pages)."""
    names: set[str] = set()
    token = None
    while True:
        listing = db.list_tables(page_token=token)
        names.update(listing.tables)
        token = listing.page_token
        if not token:
            return names


def category_text(cat: Category) -> str:
    """What gets embedded for a category: its full path, which disambiguates names
    that repeat across branches and matches the label paths used elsewhere."""
    return SEP.join(cat.path)


def taxonomy_version(path: str | Path) -> str | None:
    """The version from the file's header line, e.g. "2021-09-21"."""
    with Path(path).open(encoding="utf-8") as f:
        first = f.readline().strip()
    return first.split(":", 1)[1].strip() if first.startswith("#") and ":" in first else None


def category_table(
    cats: Sequence[Category], vectors: np.ndarray, version: str | None, encoder_name: str
) -> pa.Table:
    if len(cats) != len(vectors):
        raise ValueError(f"{len(cats)} categories but {len(vectors)} vectors")
    by_path = {c.path: c.id for c in cats}
    dim = vectors.shape[1]
    return pa.table(
        {
            "id": pa.array([c.id for c in cats], pa.int64()),
            "path": pa.array([category_text(c) for c in cats], pa.string()),
            "name": pa.array([c.name for c in cats], pa.string()),
            "depth": pa.array([c.depth for c in cats], pa.int32()),
            "is_leaf": pa.array([c.is_leaf for c in cats], pa.bool_()),
            "parent_id": pa.array([by_path.get(c.path[:-1]) for c in cats], pa.int64()),
            "l1": pa.array([c.path[0] for c in cats], pa.string()),
            "taxonomy_version": pa.array([version] * len(cats), pa.string()),
            "encoder": pa.array([encoder_name] * len(cats), pa.string()),
            # Fixed-size list is what LanceDB recognizes as a vector column.
            "vector": pa.FixedSizeListArray.from_arrays(
                pa.array(vectors.astype(np.float32).ravel(), pa.float32()), dim
            ),
        }
    )


def build_taxonomy_index(
    index: IndexConfig,
    taxonomy: str | Path = GPC_TAXONOMY,
    db_dir: str | Path = LANCEDB_DIR,
    overwrite: bool = False,
    encoder: BaseEncoder | None = None,
) -> tuple[str, int]:
    """Embed every category into ``index.table``. Returns ``(table, rows)``.

    Raises if the table already exists, unless ``overwrite``, or if the table name
    declares a dimension (``1024D``) the encoder doesn't produce. ``encoder`` can be
    passed in (tests, or reusing a loaded model); by default it's loaded from the config.
    """
    import lancedb

    db = lancedb.connect(str(db_dir))
    if not overwrite and index.table in existing_tables(db):
        raise FileExistsError(f"table {index.table!r} already exists in {db_dir}; pass overwrite=True to rebuild")

    cats = list(iter_tree(parse_taxonomy(taxonomy)))
    encoder = encoder or load_encoder(index.encoder)
    want = declared_dim(index.table)
    if want is not None and want != encoder.dim:
        raise ValueError(f"table {index.table!r} says {want}D but the encoder produces {encoder.dim}D")
    vectors = encoder.encode([category_text(c) for c in cats], kind="passage", show_progress=True)

    data = category_table(cats, vectors, taxonomy_version(taxonomy), index.encoder.name)
    Path(db_dir).mkdir(parents=True, exist_ok=True)
    db.create_table(index.table, data=data, mode="overwrite" if overwrite else "create")
    return index.table, len(cats)


def ensure_l1_column(index: IndexConfig, db_dir: str | Path = LANCEDB_DIR) -> bool:
    """Add the ``l1`` column (first path segment) to ``index.table`` if it's missing.
    Rewrites the table with the same rows and vectors; no model is loaded. Returns
    whether the column was added."""
    import lancedb
    import pyarrow.compute as pc

    db = lancedb.connect(str(db_dir))
    if index.table not in existing_tables(db):
        raise FileNotFoundError(f"no table {index.table!r} in {db_dir}; build it with index.EmbeddingIndex / evaluation.ensure_index (or index.tables.build_taxonomy_index)")
    table = db.open_table(index.table)
    if "l1" in table.schema.names:
        return False
    data = table.to_arrow()
    l1 = pc.list_element(pc.split_pattern(data["path"], SEP), 0)
    data = data.add_column(data.schema.get_field_index("parent_id") + 1, "l1", l1.cast(pa.string()))
    db.create_table(index.table, data=data, mode="overwrite")
    return True


def sql_in(column: str, values: Sequence[str]) -> str:
    """``column IN ('a', 'b')`` with quotes escaped, for a LanceDB ``where``."""
    quoted = ", ".join("'" + v.replace("'", "''") + "'" for v in values)
    return f"{column} IN ({quoted})"


def search_categories(
    titles: Sequence[str],
    index: IndexConfig,
    k: int = 10,
    db_dir: str | Path = LANCEDB_DIR,
    encoder: BaseEncoder | None = None,
    where: str | None = None,
) -> list[list[dict]]:
    """Top-``k`` categories per title, closest first. Each hit has the category columns
    plus ``_distance`` (cosine distance: 0 = identical direction). ``where`` filters
    before the search, e.g. ``sql_in("l1", ["Home & Garden"])`` (needs the ``l1``
    column; see ``ensure_l1_column``).

    Raises if ``index.table`` was built with a different encoder than ``index.encoder``.
    """
    import lancedb

    if isinstance(titles, str):
        raise TypeError("search_categories() takes a list of titles, not a single string")
    db = lancedb.connect(str(db_dir))
    if index.table not in existing_tables(db):
        raise FileNotFoundError(f"no table {index.table!r} in {db_dir}; build it with index.EmbeddingIndex / evaluation.ensure_index (or index.tables.build_taxonomy_index)")
    table = db.open_table(index.table)

    head = table.head(1).to_pylist()
    built_with = head[0].get("encoder") if head else None
    if built_with != index.encoder.name:
        raise ValueError(
            f"table {index.table!r} was built with encoder {built_with!r}, but the config gives "
            f"{index.encoder.name!r}; rebuild it with --overwrite or give this config its own table name"
        )

    if where is not None and "l1" in where and "l1" not in table.schema.names:
        raise ValueError(f"table {index.table!r} has no l1 column; add it with index.tables.ensure_l1_column "
                         "or rebuild with build_taxonomy_index(..., overwrite=True)")

    encoder = encoder or load_encoder(index.encoder)
    queries = encoder.encode(list(titles), kind="query")
    out = []
    for q in queries:
        s = table.search(q).distance_type("cosine")
        if where is not None:
            s = s.where(where, prefilter=True)
        out.append(s.select([*RESULT_COLUMNS, "_distance"]).limit(k).to_list())
    return out
