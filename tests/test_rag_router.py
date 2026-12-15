from collections.abc import AsyncGenerator
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import pytest_asyncio
from fastapi import status
from httpx import AsyncClient
from openai import APIConnectionError

import schemas
from dependencies import get_rag_service
from main import app
from security import create_access_token
from services.rag_service import RAGService


@pytest_asyncio.fixture
async def auth_headers(client: AsyncClient) -> dict[str, str]:
    """Registers a test user and returns Bearer authorization headers."""
    reg_res = await client.post(
        "/register",
        json={
            "username": "rag_tester",
            "email": "rag_tester@example.com",
            "password": "password123",
        },
    )
    user_id = reg_res.json()["id"]
    token = create_access_token(subject=user_id)
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def mock_rag_service() -> MagicMock:
    """Provides a mocked RAGService instance."""
    return MagicMock(spec=RAGService)


@pytest_asyncio.fixture
async def override_rag_dep(
    mock_rag_service: MagicMock,
) -> AsyncGenerator[MagicMock, None]:
    """Overrides get_rag_service dependency for isolated router testing."""
    app.dependency_overrides[get_rag_service] = lambda: mock_rag_service
    yield mock_rag_service
    app.dependency_overrides.pop(get_rag_service, None)


@pytest.mark.asyncio
async def test_upload_document_success(
    client: AsyncClient,
    auth_headers: dict[str, str],
    override_rag_dep: MagicMock,
) -> None:
    """Verifies authenticated multipart upload returns HTTP 201 with ingest stats."""
    override_rag_dep.ingest_document = AsyncMock(
        return_value=schemas.RAGIngestResponse(
            collection_name="engineering_docs",
            source="architecture.md",
            chunks_indexed=4,
        )
    )

    file_content = b"# Architecture\n\nAsync FastAPI with Qdrant vector store."
    response = await client.post(
        "/rag/upload",
        files={"file": ("architecture.md", file_content, "text/markdown")},
        data={"collection_name": "engineering_docs"},
        headers=auth_headers,
    )

    assert response.status_code == status.HTTP_201_CREATED
    assert response.json() == {
        "collection_name": "engineering_docs",
        "source": "architecture.md",
        "chunks_indexed": 4,
    }
    override_rag_dep.ingest_document.assert_awaited_once_with(
        file_bytes=file_content,
        filename="architecture.md",
        collection_name="engineering_docs",
    )


@pytest.mark.asyncio
async def test_upload_document_unauthorized(client: AsyncClient) -> None:
    """Verifies unauthenticated POST /rag/upload is rejected with HTTP 401."""
    response = await client.post(
        "/rag/upload",
        files={"file": ("notes.txt", b"Sample text", "text/plain")},
    )
    assert response.status_code == status.HTTP_401_UNAUTHORIZED


@pytest.mark.asyncio
async def test_upload_document_unsupported_format(
    client: AsyncClient,
    auth_headers: dict[str, str],
    override_rag_dep: MagicMock,
) -> None:
    """Verifies ValueError during document parsing maps to HTTP 400 Bad Request."""
    override_rag_dep.ingest_document = AsyncMock(
        side_effect=ValueError("Unsupported file format: .csv")
    )

    response = await client.post(
        "/rag/upload",
        files={"file": ("records.csv", b"id,name\n1,test", "text/csv")},
        headers=auth_headers,
    )

    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert response.json()["detail"] == "Unsupported file format: .csv"


@pytest.mark.asyncio
async def test_upload_document_upstream_error(
    client: AsyncClient,
    auth_headers: dict[str, str],
    override_rag_dep: MagicMock,
) -> None:
    """Verifies upstream embedding/vector connection failures map to HTTP 502."""
    mock_request = httpx.Request("POST", "http://localhost:11434/v1/embeddings")
    override_rag_dep.ingest_document = AsyncMock(
        side_effect=APIConnectionError(request=mock_request)
    )

    response = await client.post(
        "/rag/upload",
        files={"file": ("guide.md", b"# Guide\n\nContent", "text/markdown")},
        headers=auth_headers,
    )

    assert response.status_code == status.HTTP_502_BAD_GATEWAY
    assert (
        response.json()["detail"]
        == "RAG ingestion upstream service is currently unavailable."
    )


@pytest.mark.asyncio
async def test_ask_rag_success(
    client: AsyncClient,
    auth_headers: dict[str, str],
    override_rag_dep: MagicMock,
) -> None:
    """Verifies authenticated POST /rag/ask returns grounded answer and citations."""
    hit = schemas.SemanticSearchResult(
        id="chunk-uuid-1",
        score=0.91,
        payload={
            "source": "handbook.md",
            "page_number": 1,
            "chunk_index": 0,
            "content": "Core hours are 10:00 to 15:00 TRT.",
        },
    )
    override_rag_dep.ask_question = AsyncMock(
        return_value=schemas.RAGQueryResponse(
            question="What are the core hours?",
            answer="Core hours are 10:00 to 15:00 TRT [1].",
            sources=[hit],
            cited_sources=[hit],
        )
    )

    response = await client.post(
        "/rag/ask",
        json={
            "question": "What are the core hours?",
            "collection_name": "handbook_docs",
            "top_k": 3,
            "score_threshold": 0.6,
        },
        headers=auth_headers,
    )

    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert data["question"] == "What are the core hours?"
    assert data["answer"] == "Core hours are 10:00 to 15:00 TRT [1]."
    assert len(data["sources"]) == 1
    assert len(data["cited_sources"]) == 1
    assert data["cited_sources"][0]["id"] == "chunk-uuid-1"
    override_rag_dep.ask_question.assert_awaited_once_with(
        question="What are the core hours?",
        collection_name="handbook_docs",
        top_k=3,
        score_threshold=0.6,
        use_hybrid=True,
        use_reranker=True,
        use_hyde=False,
    )


@pytest.mark.asyncio
async def test_ask_rag_upstream_error(
    client: AsyncClient,
    auth_headers: dict[str, str],
    override_rag_dep: MagicMock,
) -> None:
    """Verifies upstream LLM/Qdrant errors during /rag/ask map to HTTP 502."""
    mock_request = httpx.Request("POST", "http://localhost:11434/v1/chat/completions")
    override_rag_dep.ask_question = AsyncMock(
        side_effect=APIConnectionError(request=mock_request)
    )

    response = await client.post(
        "/rag/ask",
        json={"question": "What is the backup retention policy?"},
        headers=auth_headers,
    )

    assert response.status_code == status.HTTP_502_BAD_GATEWAY
    assert (
        response.json()["detail"]
        == "RAG retrieval or generation service is currently unavailable."
    )
