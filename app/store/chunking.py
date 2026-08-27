"""Text chunking.

Mirrors the strategy used in the QueryDocs RAG chatbot: fixed-size chunks with
overlap, snapped to sentence boundaries where possible, sized in approximate
tokens (~4 characters per token for English).
"""

from __future__ import annotations

import re

CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    """Rough token count -- good enough for sizing chunks."""
    return max(1, len(text) // CHARS_PER_TOKEN)


def chunk_text(text: str, chunk_size_tokens: int = 500, overlap_tokens: int = 50) -> list[str]:
    """Split text into overlapping chunks, preferring sentence boundaries."""
    chunk_chars = chunk_size_tokens * CHARS_PER_TOKEN
    overlap_chars = min(overlap_tokens * CHARS_PER_TOKEN, chunk_chars - 1)

    cleaned = re.sub(r"\n{3,}", "\n\n", text.replace("\r\n", "\n")).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_chars:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(start + chunk_chars, len(cleaned))
        if end < len(cleaned):
            window = cleaned[start:end]
            boundary = max(
                window.rfind(". "), window.rfind("? "), window.rfind("! "), window.rfind("\n\n")
            )
            # Only snap back if it does not shrink the chunk too much.
            if boundary > chunk_chars // 2:
                end = start + boundary + 2
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(cleaned):
            break
        start = max(end - overlap_chars, start + 1)
    return chunks
