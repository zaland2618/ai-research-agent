"""Local JSON-backed vector store.

Zero infrastructure: chunks and their embeddings live in one JSON file and
similarity is computed in pure Python. Fine for a few hundred chunks, which is
all a demo corpus needs. Point DATABASE_URL at Postgres to switch to pgvector.
"""

from __future__ import annotations

import json
import math
import uuid
from pathlib import Path
from threading import Lock
from typing import Any

from app.store.base import Chunk


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two equal-length vectors."""
    if len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if not norm_a or not norm_b:
        return 0.0
    return dot / (norm_a * norm_b)


class MemoryVectorStore:
    """In-process store persisted to a JSON file."""

    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        self._lock = Lock()
        self._data: dict[str, list[dict[str, Any]]] = {"documents": [], "chunks": []}
        self._load()

    # -- persistence -------------------------------------------------------
    def _load(self) -> None:
        if self._path.exists():
            try:
                self._data = json.loads(self._path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                self._data = {"documents": [], "chunks": []}
        self._data.setdefault("documents", [])
        self._data.setdefault("chunks", [])

    def _flush(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(json.dumps(self._data), encoding="utf-8")

    # -- VectorStore -------------------------------------------------------
    def ensure_schema(self) -> None:
        self._flush()

    def add_document(
        self,
        name: str,
        chunks: list[str],
        embeddings: list[list[float]],
        metadata: dict[str, Any] | None = None,
    ) -> str:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must be the same length")
        document_id = uuid.uuid4().hex[:12]
        with self._lock:
            # Re-ingesting the same filename replaces the previous version.
            stale = {d["id"] for d in self._data["documents"] if d["name"] == name}
            if stale:
                self._data["documents"] = [d for d in self._data["documents"] if d["id"] not in stale]
                self._data["chunks"] = [c for c in self._data["chunks"] if c["document_id"] not in stale]
            self._data["documents"].append(
                {
                    "id": document_id,
                    "name": name,
                    "chunk_count": len(chunks),
                    "metadata": metadata or {},
                }
            )
            for index, (content, embedding) in enumerate(zip(chunks, embeddings, strict=True)):
                self._data["chunks"].append(
                    {
                        "id": f"{document_id}-{index}",
                        "document_id": document_id,
                        "document_name": name,
                        "chunk_index": index,
                        "content": content,
                        "embedding": embedding,
                    }
                )
            self._flush()
        return document_id

    def search(self, embedding: list[float], top_k: int = 5) -> list[Chunk]:
        with self._lock:
            rows = list(self._data["chunks"])
        scored = [
            Chunk(
                chunk_id=row["id"],
                document_id=row["document_id"],
                document_name=row["document_name"],
                chunk_index=row["chunk_index"],
                content=row["content"],
                score=cosine_similarity(embedding, row["embedding"]),
            )
            for row in rows
        ]
        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:top_k]

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "backend": "memory",
                "path": str(self._path),
                "documents": len(self._data["documents"]),
                "chunks": len(self._data["chunks"]),
                "document_names": [d["name"] for d in self._data["documents"]],
            }
