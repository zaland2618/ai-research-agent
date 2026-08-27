"""Chunking behaviour -- the part of RAG that quietly decides retrieval quality."""

from app.store.chunking import chunk_text, estimate_tokens


def test_short_text_is_one_chunk():
    assert chunk_text("A short note.", chunk_size_tokens=500) == ["A short note."]


def test_empty_text_yields_no_chunks():
    assert chunk_text("   \n\n  ") == []


def test_long_text_splits_with_overlap():
    text = " ".join(f"Sentence number {i} about vector search." for i in range(400))
    chunks = chunk_text(text, chunk_size_tokens=100, overlap_tokens=20)

    assert len(chunks) > 1
    assert all(chunks)
    # Overlap means the chunks together are longer than the original.
    assert sum(len(c) for c in chunks) > len(text)


def test_chunking_terminates_when_overlap_exceeds_chunk_size():
    text = "word " * 2000
    chunks = chunk_text(text, chunk_size_tokens=50, overlap_tokens=500)
    assert len(chunks) > 1


def test_token_estimate_is_positive():
    assert estimate_tokens("hello world") >= 1
