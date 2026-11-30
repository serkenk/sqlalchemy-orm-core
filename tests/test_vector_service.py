from unittest.mock import AsyncMock, MagicMock

import pytest
from qdrant_client.models import Distance, PointStruct, VectorParams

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
