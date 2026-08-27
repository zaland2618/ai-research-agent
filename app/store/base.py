"""Vector store interface shared by the pgvector and in-memory backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass
class Chunk:
    """A retrieved slice of a document."""

    chunk_id: str
    document_id: str
    document_name: str
    chunk_index: int
    content: str
    score: float = 0.0

    def citation(self) -> str:
        return f"{self.document_name}#chunk{self.chunk_index}"


class VectorStore(Protocol):
    """Storage backend. Embeddings are computed by the caller, not the store."""

    def ensure_schema(self) -> None: ...

    def add_document(
        self,
        name: str,
        chunks: list[str],
        embeddings: list[list[float]],
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Store a document plus its chunk embeddings; returns the document id."""
        ...

    def search(self, embedding: list[float], top_k: int = 5) -> list[Chunk]:
        """Cosine-similarity search over chunk embeddings."""
        ...

    def stats(self) -> dict[str, Any]: ...
