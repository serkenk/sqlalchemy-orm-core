from unittest.mock import MagicMock

import pytest

import schemas
from services.reranker_service import RerankerService


@pytest.mark.asyncio
async def test_rerank_reorders_documents_and_updates_scores() -> None:
    """Verifies RerankerService reorders candidates by Cross-Encoder score."""
    docs = [
        schemas.SemanticSearchResult(
            id="uuid-10",
            score=0.91,
            payload={"source": "doc.md", "content": "Unrelated introductory text."},
        ),
        schemas.SemanticSearchResult(
            id="uuid-20",
            score=0.74,
            payload={"source": "doc.md", "content": "Exact answer to the query."},
        ),
        schemas.SemanticSearchResult(
            id="uuid-30",
            score=0.82,
            payload={"source": "doc.md", "content": "Partially relevant note."},
        ),
    ]

    mock_ranker = MagicMock()
    mock_ranker.rerank.return_value = [
        {"id": 1, "text": "Exact answer to the query.", "score": 0.964},
        {"id": 2, "text": "Partially relevant note.", "score": 0.612},
        {"id": 0, "text": "Unrelated introductory text.", "score": 0.105},
    ]

    service = RerankerService(ranker=mock_ranker)
    results = await service.rerank(
        query="What is the exact answer?",
        documents=docs,
        top_k=2,
    )

    assert len(results) == 2
    assert results[0].id == "uuid-20"
    assert results[0].score == 0.964
    assert results[0].payload["source"] == "doc.md"
    assert results[1].id == "uuid-30"
    assert results[1].score == 0.612

    mock_ranker.rerank.assert_called_once()
    rerank_req = mock_ranker.rerank.call_args.args[0]
    assert rerank_req.query == "What is the exact answer?"
    assert len(rerank_req.passages) == 3


@pytest.mark.asyncio
async def test_rerank_empty_or_non_positive_top_k_returns_empty() -> None:
    """Verifies empty documents or top_k <= 0 short-circuits without calling ranker."""
    mock_ranker = MagicMock()
    service = RerankerService(ranker=mock_ranker)

    doc = schemas.SemanticSearchResult(
        id="uuid-1",
        score=0.8,
        payload={"content": "Sample text."},
    )

    assert await service.rerank(query="test", documents=[], top_k=3) == []
    assert await service.rerank(query="test", documents=[doc], top_k=0) == []
    mock_ranker.rerank.assert_not_called()
