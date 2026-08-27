"""Document index: chunk -> embed -> store -> retrieve.

This is the tool the RAG agent calls. It owns the embedding model and delegates
storage to whichever VectorStore backend is configured.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.config import Settings
from app.llm import LLM
from app.store import build_vector_store
from app.store.base import Chunk, VectorStore
from app.store.chunking import chunk_text

TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".rst"}
EMBED_BATCH_SIZE = 64


class DocumentIndex:
    """Ingestion + retrieval over the configured vector store."""

    def __init__(self, settings: Settings, llm: LLM, store: VectorStore | None = None) -> None:
        self._settings = settings
        self._llm = llm
        self._store = store or build_vector_store(settings)
        self._store.ensure_schema()

    def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH_SIZE):
            vectors.extend(self._llm.embed(texts[start : start + EMBED_BATCH_SIZE]))
        return vectors

    def ingest_text(
        self, name: str, content: str, metadata: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Chunk, embed and store one document."""
        chunks = chunk_text(
            content,
            chunk_size_tokens=self._settings.chunk_size_tokens,
            overlap_tokens=self._settings.chunk_overlap_tokens,
        )
        if not chunks:
            return {"document": name, "chunks": 0, "document_id": None}
        embeddings = self._embed(chunks)
        document_id = self._store.add_document(name, chunks, embeddings, metadata)
        return {"document": name, "chunks": len(chunks), "document_id": document_id}

    def ingest_directory(self, directory: Path | None = None) -> list[dict[str, Any]]:
        """Ingest every plain-text file in a directory (non-recursive)."""
        directory = Path(directory or self._settings.documents_dir)
        results: list[dict[str, Any]] = []
        if not directory.exists():
            return results
        for path in sorted(directory.iterdir()):
            if path.is_file() and path.suffix.lower() in TEXT_SUFFIXES:
                results.append(
                    self.ingest_text(
                        path.name, path.read_text(encoding="utf-8", errors="replace"),
                        {"source_path": str(path)},
                    )
                )
        return results

    def search(self, query: str, top_k: int | None = None) -> list[Chunk]:
        """Embed the query and return the closest chunks."""
        embeddings = self._llm.embed([query])
        if not embeddings:
            return []
        return self._store.search(embeddings[0], top_k or self._settings.rag_top_k)

    def stats(self) -> dict[str, Any]:
        return self._store.stats()
