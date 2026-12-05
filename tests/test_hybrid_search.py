import math

import pytest

import schemas
from services.hybrid_search import (
    BM25Retriever,
    reciprocal_rank_fusion,
    tokenize,
)


def test_tokenize_preserves_codes_and_normalizes_case() -> None:
    """Verifies tokenize keeps hyphen/underscore identifiers intact in lowercase."""
    text = "Error ORA-00942 occurred during pg_dump for item SKU-94821!"
    tokens = tokenize(text)
    assert tokens == [
        "error",
        "ora-00942",
        "occurred",
        "during",
        "pg_dump",
        "for",
        "item",
        "sku-94821",
    ]


def test_bm25_exact_code_match_ranks_first() -> None:
    """Verifies BM25 prioritizes rare exact product codes over common terms."""
    candidates = [
        schemas.SemanticSearchResult(
            id="doc-1",
            score=0.80,
            payload={
                "content": "Standard hardware inventory guide for warehouse devices."
            },
        ),
        schemas.SemanticSearchResult(
            id="doc-2",
            score=0.75,
            payload={
                "content": (
                    "Hardware inventory specification for SKU-94821 power module."
                )
            },
        ),
        schemas.SemanticSearchResult(
            id="doc-3",
            score=0.78,
            payload={
                "content": "Hardware inventory policy and general maintenance rules."
            },
        ),
    ]

    retriever = BM25Retriever()
    results = retriever.search(
        query="What are the specs for SKU-94821?",
        documents=candidates,
        limit=2,
    )

    assert len(results) == 2
    assert results[0].id == "doc-2"
    assert results[0].score > results[1].score


def test_bm25_empty_and_invalid_inputs() -> None:
    """Verifies parameter validation and empty edge cases in BM25Retriever."""
    with pytest.raises(ValueError, match="k1 must be greater than 0"):
        BM25Retriever(k1=0.0)

    with pytest.raises(ValueError, match="b must be between"):
        BM25Retriever(b=1.5)

    retriever = BM25Retriever()
    doc = schemas.SemanticSearchResult(
        id="doc-1",
        score=0.5,
        payload={"content": "FastAPI asynchronous endpoint."},
    )

    assert retriever.search(query="FastAPI", documents=[], limit=3) == []
    assert retriever.search(query="!!!", documents=[doc], limit=3) == []
    assert retriever.search(query="Qdrant", documents=[doc], limit=3) == []


def test_reciprocal_rank_fusion_combines_and_rewards_overlap() -> None:
    """Verifies RRF fuses two ranked lists and boosts documents appearing in both."""
    doc_a = schemas.SemanticSearchResult(
        id="doc-a", score=0.92, payload={"content": "Doc A"}
    )
    doc_b = schemas.SemanticSearchResult(
        id="doc-b", score=0.88, payload={"content": "Doc B"}
    )
    doc_c = schemas.SemanticSearchResult(
        id="doc-c", score=12.4, payload={"content": "Doc C"}
    )

    dense_results = [doc_a, doc_b]
    bm25_results = [doc_c, doc_b]

    fused = reciprocal_rank_fusion([dense_results, bm25_results], k=60)

    assert [item.id for item in fused] == ["doc-b", "doc-a", "doc-c"]

    expected_b_score = (1.0 / 62) + (1.0 / 62)
    expected_a_score = 1.0 / 61
    expected_c_score = 1.0 / 61

    assert math.isclose(fused[0].score, expected_b_score)
    assert math.isclose(fused[1].score, expected_a_score)
    assert math.isclose(fused[2].score, expected_c_score)


def test_reciprocal_rank_fusion_invalid_k_raises() -> None:
    """Verifies non-positive smoothing constant k raises ValueError."""
    with pytest.raises(ValueError, match="k must be greater than 0"):
        reciprocal_rank_fusion([], k=0)
