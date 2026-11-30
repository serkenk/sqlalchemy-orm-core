from typing import Any

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

import schemas
from config import settings


class VectorService:
    """Asynchronous wrapper service for Qdrant vector database operations."""

    def __init__(
        self,
        client: AsyncQdrantClient | None = None,
        url: str | None = None,
        vector_size: int = 768,
    ) -> None:
        self._client = client
        self.url = url or settings.QDRANT_URL
        self.vector_size = vector_size

    @property
    def client(self) -> AsyncQdrantClient:
        """Returns injected client or lazily initializes AsyncQdrantClient."""
        if self._client is None:
            self._client = AsyncQdrantClient(url=self.url)
        return self._client

    async def ensure_collection(self, collection_name: str) -> bool:
        """Creates the Qdrant collection with Cosine distance if it does not exist."""
        exists = await self.client.collection_exists(collection_name=collection_name)
        if not exists:
            await self.client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=self.vector_size,
                    distance=Distance.COSINE,
                ),
            )
            return True
        return False

    async def upsert_documents(
        self,
        collection_name: str,
        points: list[PointStruct],
    ) -> None:
        """Inserts or updates vector points with metadata payloads into Qdrant."""
        if not points:
            return
        await self.client.upsert(
            collection_name=collection_name,
            points=points,
            wait=True,
        )

    async def count_points(self, collection_name: str) -> int:
        """Returns the exact number of indexed points in a collection."""
        result: Any = await self.client.count(
            collection_name=collection_name,
            exact=True,
        )
        return int(result.count)

    async def create_payload_index(
        self,
        collection_name: str,
        field_name: str,
        field_schema: PayloadSchemaType = PayloadSchemaType.KEYWORD,
    ) -> None:
        """Creates a payload index on a metadata field to accelerate filtered search."""
        await self.client.create_payload_index(
            collection_name=collection_name,
            field_name=field_name,
            field_schema=field_schema,
            wait=True,
        )

    async def search_similar(
        self,
        collection_name: str,
        query_vector: list[float],
        limit: int = 3,
        score_threshold: float | None = None,
        metadata_filters: dict[str, str | int | bool] | None = None,
    ) -> list[schemas.SemanticSearchResult]:
        """Searches for top-K similar points with optional exact-match filters."""
        query_filter: Filter | None = None
        if metadata_filters:
            conditions = [
                FieldCondition(key=field, match=MatchValue(value=value))
                for field, value in metadata_filters.items()
            ]
            query_filter = Filter(must=conditions)  # type: ignore[arg-type]

        response = await self.client.query_points(
            collection_name=collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=limit,
            score_threshold=score_threshold,
            with_payload=True,
        )
        return [
            schemas.SemanticSearchResult(
                id=point.id,
                score=float(point.score),
                payload=dict(point.payload) if point.payload else {},
            )
            for point in response.points
        ]
