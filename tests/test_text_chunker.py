import pytest

import schemas
from services.text_chunker import TextChunkerService


def test_text_chunker_invalid_parameters_raise() -> None:
    """Verifies invalid chunk_size or chunk_overlap raises ValueError."""
    with pytest.raises(ValueError, match="chunk_size must be greater than 0"):
        TextChunkerService(chunk_size=0, chunk_overlap=0)

    with pytest.raises(ValueError, match="chunk_overlap must be in"):
        TextChunkerService(chunk_size=100, chunk_overlap=-1)

    with pytest.raises(ValueError, match="chunk_overlap must be in"):
        TextChunkerService(chunk_size=100, chunk_overlap=100)


def test_split_text_empty_and_short_text() -> None:
    """Verifies blank text returns [] and short text returns a single chunk."""
    chunker = TextChunkerService(chunk_size=500, chunk_overlap=50)

    assert chunker.split_text("   \n\t  ") == []

    short_text = "FastAPI and asynchronous SQLAlchemy 2.0."
    assert chunker.split_text(short_text) == [short_text]


def test_split_text_respects_size_and_preserves_overlap() -> None:
    """Verifies long text splits under chunk_size with trailing overlap continuity."""
    chunker = TextChunkerService(chunk_size=120, chunk_overlap=30)
    paragraphs = [
        "First paragraph introduces asynchronous FastAPI architecture and event loops.",
        "Second paragraph explains PostgreSQL connection pooling"
        "and SQLAlchemy sessions.",
        "Third paragraph covers Redis caching, TTL invalidation, and rate limiting.",
        "Fourth paragraph details Qdrant vector embeddings"
        "and semantic similarity search.",
    ]
    full_text = "\n\n".join(paragraphs)

    chunks = chunker.split_text(full_text)

    assert len(chunks) >= 3
    for chunk in chunks:
        assert len(chunk) <= 120

    # Verify consecutive chunks share overlapping content
    for prev_chunk, next_chunk in zip(chunks, chunks[1:], strict=False):
        overlap_Found = any(
            word in next_chunk for word in prev_chunk.split()[-3:] if len(word) > 3
        )
        assert overlap_Found


def test_split_text_long_unbroken_string_fallback() -> None:
    """Verifies continuous text without spaces splits cleanly at chunk_size."""
    chunker = TextChunkerService(chunk_size=50, chunk_overlap=10)
    continuous = "a" * 130

    chunks = chunker.split_text(continuous)

    assert len(chunks) == 3
    assert all(len(c) <= 50 for c in chunks)


def test_chunk_pages_preserves_metadata_and_indices() -> None:
    """Verifies chunk_pages assigns sequential chunk_index and keeps page metadata."""
    chunker = TextChunkerService(chunk_size=60, chunk_overlap=10)
    pages = [
        schemas.ParsedDocumentPage(
            source="architecture.pdf",
            page_number=1,
            content=(
                "Page one first sentence here. "
                "Page one second sentence is slightly longer."
            ),
        ),
        schemas.ParsedDocumentPage(
            source="architecture.pdf",
            page_number=2,
            content="Page two content block.",
        ),
    ]

    result = chunker.chunk_pages(pages)

    assert len(result) == 3
    assert [item.chunk_index for item in result] == [0, 1, 2]
    assert result[0].source == "architecture.pdf"
    assert result[0].page_number == 1
    assert result[1].page_number == 1
    assert result[2].page_number == 2
    assert result[2].content == "Page two content block."
