"""Taxonomy indexes: one LanceDB table of category vectors per embedding model.

``EmbeddingIndex`` builds, opens and searches them (notebook-friendly); the table format,
the fingerprint check and the CLI's search live in ``index.tables``, re-exported here.
"""

from .embedding_index import EmbeddingIndex, list_indexes, table_name
from .tables import (
    GPC_TAXONOMY,
    IndexConfig,
    build_taxonomy_index,
    load_index_config,
    search_categories,
    sql_in,
)

__all__ = [
    "GPC_TAXONOMY",
    "EmbeddingIndex",
    "IndexConfig",
    "build_taxonomy_index",
    "list_indexes",
    "load_index_config",
    "search_categories",
    "sql_in",
    "table_name",
]
