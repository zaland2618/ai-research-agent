"""Vector store backends and their factory."""

from __future__ import annotations

from app.config import Settings
from app.store.base import Chunk, VectorStore
from app.store.memory_store import MemoryVectorStore

__all__ = ["Chunk", "VectorStore", "MemoryVectorStore", "build_vector_store"]


def build_vector_store(settings: Settings) -> VectorStore:
    """pgvector when DATABASE_URL is configured, local JSON otherwise."""
    if settings.resolved_vector_backend == "pgvector":
        from app.store.pgvector_store import PgVectorStore

        if not settings.database_url:
            raise ValueError("vector_backend=pgvector requires DATABASE_URL")
        return PgVectorStore(settings.database_url, settings.embedding_dim)
    return MemoryVectorStore(settings.memory_store_path)
