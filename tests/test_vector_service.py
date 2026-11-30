from unittest.mock import AsyncMock, MagicMock

import pytest
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from services.vector_service import VectorService


@pytest.mark.asyncio
async def test_ensure_collection_creates_when_missing() -> None:
    """Verifies ensure_collection creates a Cosine collection if it does not exist."""
    mock_client = AsyncMock()
    mock_client.collection_exists.return_value = False

    service = VectorService(client=mock_client, vector_size=768)
    created = await service.ensure_collection("test_collection")

    assert created is True
    mock_client.collection_exists.assert_awaited_once_with(
        collection_name="test_collection"
    )
    mock_client.create_collection.assert_awaited_once_with(
        collection_name="test_collection",
        vectors_config=VectorParams(size=768, distance=Distance.COSINE),
    )


@pytest.mark.asyncio
async def test_ensure_collection_skips_when_exists() -> None:
    """Verifies ensure_collection returns False
    without recreating existing collection."""
    mock_client = AsyncMock()
    mock_client.collection_exists.return_value = True

    service = VectorService(client=mock_client)
    created = await service.ensure_collection("existing_collection")

    assert created is False
    mock_client.create_collection.assert_not_awaited()


@pytest.mark.asyncio
async def test_upsert_and_count_points() -> None:
    """Verifies upsert_documents forwards points and count_points returns integer."""
    mock_client = AsyncMock()
    mock_count_result = MagicMock()
    mock_count_result.count = 2
    mock_client.count.return_value = mock_count_result

    service = VectorService(client=mock_client)
    points = [
        PointStruct(id=1, vector=[0.1, 0.2], payload={"title": "Doc 1"}),
        PointStruct(id=2, vector=[0.3, 0.4], payload={"title": "Doc 2"}),
    ]

    await service.upsert_documents(collection_name="docs", points=points)
    total = await service.count_points(collection_name="docs")

    mock_client.upsert.assert_awaited_once_with(
        collection_name="docs",
        points=points,
        wait=True,
    )
    assert total == 2


@pytest.mark.asyncio
async def test_search_similar_returns_scored_results() -> None:
    """Verifies search_similar calls query_points and maps ScoredPoints cleanly."""
    mock_point = MagicMock()
    mock_point.id = 3
    mock_point.score = 0.875
    mock_point.payload = {"title": "HNSW Indexing", "author": "Ahmet"}

    mock_query_response = MagicMock()
    mock_query_response.points = [mock_point]

    mock_client = AsyncMock()
    mock_client.query_points.return_value = mock_query_response

    service = VectorService(client=mock_client)
    results = await service.search_similar(
        collection_name="tech_articles",
        query_vector=[0.1, 0.2, 0.3],
        limit=3,
        score_threshold=0.5,
    )

    mock_client.query_points.assert_awaited_once_with(
        collection_name="tech_articles",
        query=[0.1, 0.2, 0.3],
        query_filter=None,
        limit=3,
        score_threshold=0.5,
        with_payload=True,
    )
    assert len(results) == 1
    assert results[0].id == 3
    assert results[0].score == 0.875
    assert results[0].payload["author"] == "Ahmet"


@pytest.mark.asyncio
async def test_create_payload_index_calls_client() -> None:
    """Verifies create_payload_index creates a keyword payload index."""
    mock_client = AsyncMock()
    service = VectorService(client=mock_client)

    await service.create_payload_index(
        collection_name="tech_articles",
        field_name="author",
    )

    mock_client.create_payload_index.assert_awaited_once_with(
        collection_name="tech_articles",
        field_name="author",
        field_schema=PayloadSchemaType.KEYWORD,
        wait=True,
    )


@pytest.mark.asyncio
async def test_search_similar_with_metadata_filters() -> None:
    """Verifies metadata_filters builds a Qdrant Filter with FieldCondition."""
    mock_query_response = MagicMock()
    mock_query_response.points = []

    mock_client = AsyncMock()
    mock_client.query_points.return_value = mock_query_response

    service = VectorService(client=mock_client)
    await service.search_similar(
        collection_name="tech_articles",
        query_vector=[0.5, 0.5],
        limit=2,
        metadata_filters={"author": "Ahmet"},
    )

    expected_filter = Filter(
        must=[FieldCondition(key="author", match=MatchValue(value="Ahmet"))]
    )
    mock_client.query_points.assert_awaited_once_with(
        collection_name="tech_articles",
        query=[0.5, 0.5],
        query_filter=expected_filter,
        limit=2,
        score_threshold=None,
        with_payload=True,
    )
