import pytest
import redis.asyncio as aioredis

from services.semantic_cache import SemanticCacheService


@pytest.mark.asyncio
async def test_semantic_cache_hit_miss_and_tenant_isolation(
    redis_client: aioredis.Redis,
) -> None:
    """Verifies cosine threshold matching and strict organization_id isolation."""
    cache = SemanticCacheService(
        redis_client=redis_client,
        similarity_threshold=0.95,
        ttl_seconds=60,
    )

    stored_vec = [1.0, 0.0, 0.0]
    similar_vec = [0.99, 0.1, 0.0]  # cosine ~ 0.9949 >= 0.95
    different_vec = [0.0, 1.0, 0.0]  # cosine = 0.0 < 0.95

    await cache.set(
        organization_id=1,
        collection_name="hr_docs",
        query_vector=stored_vec,
        answer="Employees receive 20 days of annual leave.",
        sources=[{"id": "c1", "score": 0.9, "payload": {"source": "hr.pdf"}}],
        cited_sources=[{"id": "c1", "score": 0.9, "payload": {"source": "hr.pdf"}}],
    )

    # 1. Cache HIT for high-similarity vector in same tenant
    hit = await cache.get(
        organization_id=1,
        collection_name="hr_docs",
        query_vector=similar_vec,
    )
    assert hit is not None
    assert hit["answer"] == "Employees receive 20 days of annual leave."
    assert hit["similarity_score"] >= 0.95

    # 2. Cache MISS for unrelated vector
    miss = await cache.get(
        organization_id=1,
        collection_name="hr_docs",
        query_vector=different_vec,
    )
    assert miss is None

    # 3. Tenant isolation: Org 2 must NOT hit Org 1's cached answer
    cross_tenant_hit = await cache.get(
        organization_id=2,
        collection_name="hr_docs",
        query_vector=stored_vec,
    )
    assert cross_tenant_hit is None


def test_semantic_cache_invalid_parameters_raise() -> None:
    """Verifies invalid threshold or TTL raises ValueError."""
    with pytest.raises(ValueError, match="similarity_threshold"):
        SemanticCacheService(redis_client=None, similarity_threshold=0.0)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="ttl_seconds"):
        SemanticCacheService(redis_client=None, ttl_seconds=0)  # type: ignore[arg-type]
