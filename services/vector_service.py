from typing import Any

from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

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
