"""Persistent SQLite storage, FTS5 lexical index, NumPy vector index, and lineage graph."""

from sia.store.db import AssetStore
from sia.store.fts import FTSIndex, sanitize_fts_query
from sia.store.lineage_store import LineageStore
from sia.store.vector_index import EmbeddingDimensionMismatchError, VectorIndex

__all__ = [
    "AssetStore",
    "EmbeddingDimensionMismatchError",
    "FTSIndex",
    "LineageStore",
    "VectorIndex",
    "sanitize_fts_query",
]
