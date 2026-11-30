import asyncio
from typing import Any

from qdrant_client.models import PointStruct

from services.llm_service import LLMService
from services.vector_service import VectorService

COLLECTION_NAME = "tech_articles"

SAMPLE_ARTICLES: list[dict[str, Any]] = [
    {
        "id": 1,
        "title": "Asynchronous SQLAlchemy 2.0 Patterns",
        "author": "Ahmet",
        "year": 2026,
        "summary": (
            "Deep dive into asyncpg drivers, AsyncSession lifecycle, "
            "and avoiding N+1 queries with selectinload in FastAPI."
        ),
    },
    {
        "id": 2,
        "title": "Redis Cache-Aside and Rate Limiting",
        "author": "Zeynep",
        "year": 2025,
        "summary": (
            "Implementing distributed fixed-window rate limiters with "
            "atomic INCR/EXPIRE commands and TTL cache invalidation."
        ),
    },
    {
        "id": 3,
        "title": "HNSW Indexing in Vector Databases",
        "author": "Ahmet",
        "year": 2026,
        "summary": (
            "How Hierarchical Navigable Small World graphs enable "
            "logarithmic approximate nearest neighbor search in Qdrant."
        ),
    },
    {
        "id": 4,
        "title": "JWT Security and Refresh Token Rotation",
        "author": "Mehmet",
        "year": 2024,
        "summary": (
            "Securing REST APIs using stateless HS256 access tokens, "
            "bcrypt password hashing, and short-lived token rotation."
        ),
    },
    {
        "id": 5,
        "title": "Docker Multi-Stage Builds for Python",
        "author": "Zeynep",
        "year": 2025,
        "summary": (
            "Optimizing container image layers with python:3.11-slim, "
            "healthchecks, and persistent volumes in Docker Compose."
        ),
    },
    {
        "id": 6,
        "title": "Prompt Injection Defense with XML Delimiters",
        "author": "Ahmet",
        "year": 2026,
        "summary": (
            "Isolating untrusted user input inside XML tags and enforcing "
            "strict system prompt guardrails for SQL generation."
        ),
    },
    {
        "id": 7,
        "title": "Deterministic JSON Outputs with Pydantic v2",
        "author": "Elif",
        "year": 2026,
        "summary": (
            "Forcing LLM responses into validated domain models using "
            "JSON mode and strict Literal schema constraints."
        ),
    },
    {
        "id": 8,
        "title": "PostgreSQL Query Tuning and B-Tree Indexes",
        "author": "Mehmet",
        "year": 2024,
        "summary": (
            "Analyzing EXPLAIN ANALYZE execution plans, composite indexes, "
            "and connection pooling strategies under heavy load."
        ),
    },
    {
        "id": 9,
        "title": "CI/CD Pipelines with GitHub Actions and Ruff",
        "author": "Elif",
        "year": 2025,
        "summary": (
            "Automating static type checks with Mypy, linting with Ruff, "
            "and isolated integration testing with Pytest."
        ),
    },
    {
        "id": 10,
        "title": "Understanding Tokenization and Context Windows",
        "author": "Zeynep",
        "year": 2026,
        "summary": (
            "Comparing sub-word BPE token density across English and "
            "Turkish text using tiktoken to optimize LLM latency."
        ),
    },
]


async def main() -> None:
    llm_service = LLMService()
    vector_service = VectorService()

    created = await vector_service.ensure_collection(COLLECTION_NAME)
    print(f"Collection '{COLLECTION_NAME}' created: {created}")

    points: list[PointStruct] = []
    for article in SAMPLE_ARTICLES:
        text_to_embed = f"{article['title']}: {article['summary']}"
        embedding = await llm_service.create_embedding(text_to_embed)
        points.append(
            PointStruct(
                id=article["id"],
                vector=embedding,
                payload={
                    "title": article["title"],
                    "author": article["author"],
                    "year": article["year"],
                    "summary": article["summary"],
                },
            )
        )

    await vector_service.upsert_documents(
        collection_name=COLLECTION_NAME,
        points=points,
    )
    total = await vector_service.count_points(COLLECTION_NAME)
    print(f"Successfully indexed {total} points into '{COLLECTION_NAME}'.")


if __name__ == "__main__":
    asyncio.run(main())
