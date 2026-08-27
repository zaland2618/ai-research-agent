"""Postgres + pgvector backend.

The schema matches the QueryDocs RAG chatbot (documents / chunks, 1536-dim
embeddings, HNSW cosine index), so an existing Neon database works unchanged.
"""

from __future__ import annotations

import json
from typing import Any

from app.store.base import Chunk

SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
  id SERIAL PRIMARY KEY,
  name TEXT NOT NULL,
  file_type TEXT NOT NULL DEFAULT 'txt',
  chunk_count INTEGER DEFAULT 0,
  metadata JSONB DEFAULT '{}'::jsonb,
  created_at TIMESTAMP DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS chunks (
  id SERIAL PRIMARY KEY,
  document_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
  chunk_index INTEGER NOT NULL,
  content TEXT NOT NULL,
  token_count INTEGER,
  embedding vector({dim}),
  metadata JSONB DEFAULT '{{}}'::jsonb,
  created_at TIMESTAMP DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_chunks_embedding ON chunks
  USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
"""


def _to_vector_literal(embedding: list[float]) -> str:
    """pgvector accepts '[0.1,0.2,...]' as a text literal."""
    return "[" + ",".join(f"{value:.8f}" for value in embedding) + "]"


class PgVectorStore:
    """pgvector-backed store using psycopg 3."""

    def __init__(self, database_url: str, embedding_dim: int = 1536) -> None:
        self._url = database_url
        self._dim = embedding_dim

    def _connect(self):
        import psycopg  # imported lazily: only needed for this backend

        return psycopg.connect(self._url)

    def ensure_schema(self) -> None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(SCHEMA_SQL.format(dim=self._dim))
            conn.commit()

    def add_document(
        self,
        name: str,
        chunks: list[str],
        embeddings: list[list[float]],
        metadata: dict[str, Any] | None = None,
    ) -> str:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must be the same length")
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM documents WHERE name = %s", (name,))
            cur.execute(
                "INSERT INTO documents (name, file_type, chunk_count, metadata) "
                "VALUES (%s, %s, %s, %s::jsonb) RETURNING id",
                (name, "txt", len(chunks), json.dumps(metadata or {})),
            )
            row = cur.fetchone()
            assert row is not None
            document_id = row[0]
            cur.executemany(
                "INSERT INTO chunks (document_id, chunk_index, content, token_count, embedding) "
                "VALUES (%s, %s, %s, %s, %s::vector)",
                [
                    (document_id, index, content, len(content) // 4, _to_vector_literal(embedding))
                    for index, (content, embedding) in enumerate(zip(chunks, embeddings, strict=True))
                ],
            )
            conn.commit()
        return str(document_id)

    def search(self, embedding: list[float], top_k: int = 5) -> list[Chunk]:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT c.id, c.document_id, d.name, c.chunk_index, c.content,
                       1 - (c.embedding <=> %s::vector) AS score
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE c.embedding IS NOT NULL
                ORDER BY c.embedding <=> %s::vector
                LIMIT %s
                """,
                (_to_vector_literal(embedding), _to_vector_literal(embedding), top_k),
            )
            rows = cur.fetchall()
        return [
            Chunk(
                chunk_id=str(row[0]),
                document_id=str(row[1]),
                document_name=row[2],
                chunk_index=row[3],
                content=row[4],
                score=float(row[5]),
            )
            for row in rows
        ]

    def stats(self) -> dict[str, Any]:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM documents")
            documents = cur.fetchone()[0]  # type: ignore[index]
            cur.execute("SELECT COUNT(*) FROM chunks")
            chunks = cur.fetchone()[0]  # type: ignore[index]
            cur.execute("SELECT name FROM documents ORDER BY created_at DESC LIMIT 25")
            names = [r[0] for r in cur.fetchall()]
        return {"backend": "pgvector", "documents": documents, "chunks": chunks, "document_names": names}
