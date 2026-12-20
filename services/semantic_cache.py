import json
from typing import Any

import redis.asyncio as aioredis

from services.vector_math import cosine_similarity

DEFAULT_SIMILARITY_THRESHOLD = 0.95
DEFAULT_CACHE_TTL_SECONDS = 3600
MAX_CACHE_ENTRIES_PER_SCOPE = 100


class SemanticCacheService:
    """Tenant-scoped Redis semantic cache using cosine similarity."""

    def __init__(
        self,
        redis_client: aioredis.Redis,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS,
        max_entries: int = MAX_CACHE_ENTRIES_PER_SCOPE,
    ) -> None:
        if not 0.0 < similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be in (0.0, 1.0].")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be greater than 0.")
        self.redis = redis_client
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries

    @staticmethod
    def _build_key(organization_id: int, collection_name: str) -> str:
        """Builds a tenant- and collection-scoped Redis key."""
        return f"semantic_cache:{organization_id}:{collection_name}"

    async def get(
        self,
        organization_id: int,
        collection_name: str,
        query_vector: list[float],
    ) -> dict[str, Any] | None:
        """Returns the best matching cached payload if similarity meets threshold."""
        cache_key = self._build_key(organization_id, collection_name)
        raw_entries = await self.redis.lrange(cache_key, 0, self.max_entries - 1)
        if not raw_entries:
            return None

        best_score = -1.0
        best_payload: dict[str, Any] | None = None

        for raw in raw_entries:
            entry: dict[str, Any] = json.loads(raw)
            cached_vector: list[float] | None = entry.get("vector")
            if not cached_vector or len(cached_vector) != len(query_vector):
                continue

            score = cosine_similarity(query_vector, cached_vector)
            if score >= self.similarity_threshold and score > best_score:
                best_score = score
                best_payload = {
                    "answer": entry["answer"],
                    "sources": entry.get("sources", []),
                    "cited_sources": entry.get("cited_sources", []),
                    "similarity_score": score,
                }

        return best_payload

    async def set(
        self,
        organization_id: int,
        collection_name: str,
        query_vector: list[float],
        answer: str,
        sources: list[dict[str, Any]],
        cited_sources: list[dict[str, Any]],
    ) -> None:
        """Stores a query embedding and response payload in the tenant cache."""
        cache_key = self._build_key(organization_id, collection_name)
        payload = json.dumps(
            {
                "vector": query_vector,
                "answer": answer,
                "sources": sources,
                "cited_sources": cited_sources,
            },
            ensure_ascii=False,
        )
        await self.redis.lpush(cache_key, payload)
        await self.redis.ltrim(cache_key, 0, self.max_entries - 1)
        await self.redis.expire(cache_key, self.ttl_seconds)
