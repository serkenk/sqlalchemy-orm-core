from collections.abc import AsyncGenerator
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import pytest_asyncio
from fastapi import status
from httpx import AsyncClient
from openai import APIConnectionError
from sqlalchemy.ext.asyncio import AsyncSession

import database
import schemas
from conftest import AsyncTestingSessionFactory
from dependencies import get_rag_service
from main import app
from repositories.conversation_repository import ConversationRepository
from repositories.organization_repository import OrganizationRepository
from repositories.user_repository import UserRepository
from security import create_access_token
from services.llm_service import LLMService
from services.rag_service import NO_CONTEXT_ANSWER, RAGService


@pytest_asyncio.fixture
async def tenant_user_context(
    client: AsyncClient,
    db_session: AsyncSession,
) -> dict[str, object]:
    """Creates Organization 1, assigns a registered user, and returns auth headers."""
    org_repo = OrganizationRepository(db_session)
    user_repo = UserRepository(db_session)

    org = await org_repo.create(
        schemas.OrganizationCreate(name="Acme Corp", slug="acme-corp")
    )
    reg_res = await client.post(
        "/register",
        json={
            "username": "rag_tester",
            "email": "rag_tester@example.com",
            "password": "password123",
        },
    )
    user_id = reg_res.json()["id"]
    user = await user_repo.get_by_id(user_id=user_id)
    assert user is not None
    await org_repo.assign_user(user=user, org_id=org.id)
    await db_session.commit()

    token = create_access_token(subject=user_id)
    return {
        "org_id": org.id,
        "user_id": user_id,
        "headers": {"Authorization": f"Bearer {token}"},
    }


@pytest_asyncio.fixture
async def second_tenant_headers(
    client: AsyncClient,
    db_session: AsyncSession,
) -> dict[str, str]:
    """Creates Organization 2 and returns auth headers for cross-tenant isolation."""
    org_repo = OrganizationRepository(db_session)
    user_repo = UserRepository(db_session)

    org_b = await org_repo.create(
        schemas.OrganizationCreate(name="Beta Labs", slug="beta-labs")
    )
    reg_res = await client.post(
        "/register",
        json={
            "username": "beta_tester",
            "email": "beta_tester@example.com",
            "password": "password123",
        },
    )
    user_id = reg_res.json()["id"]
    user = await user_repo.get_by_id(user_id=user_id)
    assert user is not None
    await org_repo.assign_user(user=user, org_id=org_b.id)
    await db_session.commit()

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
async def test_upload_document_queues_background_job_and_marks_ready(
    client: AsyncClient,
    tenant_user_context: dict[str, object],
    second_tenant_headers: dict[str, str],
    override_rag_dep: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies HTTP 202 queuing, PROCESSING ->
    READY transition, and tenant isolation."""
    monkeypatch.setattr(database, "AsyncSessionFactory", AsyncTestingSessionFactory)
    override_rag_dep.ingest_document = AsyncMock(
        return_value=schemas.RAGIngestResponse(
            collection_name="engineering_docs",
            source="architecture.md",
            chunks_indexed=4,
        )
    )

    headers = tenant_user_context["headers"]
    assert isinstance(headers, dict)
    org_id = tenant_user_context["org_id"]
    assert isinstance(org_id, int)

    file_content = b"# Architecture\n\nAsync FastAPI with Qdrant vector store."
    response = await client.post(
        "/rag/upload",
        files={"file": ("architecture.md", file_content, "text/markdown")},
        data={"collection_name": "engineering_docs"},
        headers=headers,
    )

    assert response.status_code == status.HTTP_202_ACCEPTED
    queued_data = response.json()
    doc_id = queued_data["id"]
    assert queued_data["organization_id"] == org_id
    assert queued_data["filename"] == "architecture.md"
    assert queued_data["status"] == "PROCESSING"
    assert queued_data["chunk_count"] == 0

    override_rag_dep.ingest_document.assert_awaited_once_with(
        file_bytes=file_content,
        filename="architecture.md",
        organization_id=org_id,
        document_id=doc_id,
        collection_name="engineering_docs",
    )

    # Verify background task updated document status to READY
    status_res = await client.get(f"/rag/documents/{doc_id}", headers=headers)
    assert status_res.status_code == status.HTTP_200_OK
    status_data = status_res.json()
    assert status_data["status"] == "READY"
    assert status_data["chunk_count"] == 4
    assert status_data["error_message"] is None

    # Cross-tenant isolation: Organization 2 must receive 404 for Organization 1's doc
    cross_res = await client.get(
        f"/rag/documents/{doc_id}", headers=second_tenant_headers
    )
    assert cross_res.status_code == status.HTTP_404_NOT_FOUND


@pytest.mark.asyncio
async def test_upload_document_background_failure_marks_failed(
    client: AsyncClient,
    tenant_user_context: dict[str, object],
    override_rag_dep: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies background ingestion exception updates document status to FAILED."""
    monkeypatch.setattr(database, "AsyncSessionFactory", AsyncTestingSessionFactory)
    mock_request = httpx.Request("POST", "http://localhost:11434/v1/embeddings")
    override_rag_dep.ingest_document = AsyncMock(
        side_effect=APIConnectionError(request=mock_request)
    )

    headers = tenant_user_context["headers"]
    assert isinstance(headers, dict)

    response = await client.post(
        "/rag/upload",
        files={"file": ("guide.md", b"# Guide\n\nContent", "text/markdown")},
        headers=headers,
    )
    assert response.status_code == status.HTTP_202_ACCEPTED
    doc_id = response.json()["id"]

    status_res = await client.get(f"/rag/documents/{doc_id}", headers=headers)
    assert status_res.status_code == status.HTTP_200_OK
    status_data = status_res.json()
    assert status_data["status"] == "FAILED"
    assert status_data["chunk_count"] == 0
    assert status_data["error_message"] is not None


@pytest.mark.asyncio
async def test_rag_endpoints_forbidden_without_organization(
    client: AsyncClient,
) -> None:
    """Verifies users without an organization receive HTTP 403 Forbidden."""
    reg_res = await client.post(
        "/register",
        json={
            "username": "no_org_user",
            "email": "noorg@example.com",
            "password": "password123",
        },
    )
    token = create_access_token(subject=reg_res.json()["id"])
    headers = {"Authorization": f"Bearer {token}"}

    upload_res = await client.post(
        "/rag/upload",
        files={"file": ("notes.txt", b"Sample text", "text/plain")},
        headers=headers,
    )
    assert upload_res.status_code == status.HTTP_403_FORBIDDEN

    ask_res = await client.post(
        "/rag/ask",
        json={"question": "What are the core hours?"},
        headers=headers,
    )
    assert ask_res.status_code == status.HTTP_403_FORBIDDEN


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
    tenant_user_context: dict[str, object],
) -> None:
    """Verifies unsupported file extensions are rejected synchronously with HTTP 400."""
    headers = tenant_user_context["headers"]
    assert isinstance(headers, dict)

    response = await client.post(
        "/rag/upload",
        files={"file": ("records.csv", b"id,name\n1,test", "text/csv")},
        headers=headers,
    )

    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert response.json()["detail"] == "Unsupported file format: .csv"


@pytest.mark.asyncio
async def test_ask_rag_success_passes_organization_id(
    client: AsyncClient,
    tenant_user_context: dict[str, object],
    override_rag_dep: MagicMock,
) -> None:
    """Verifies authenticated POST /rag/ask passes user's organization_id to service."""
    headers = tenant_user_context["headers"]
    assert isinstance(headers, dict)
    org_id = tenant_user_context["org_id"]
    assert isinstance(org_id, int)

    hit = schemas.SemanticSearchResult(
        id="chunk-uuid-1",
        score=0.91,
        payload={
            "organization_id": org_id,
            "source": "handbook.md",
            "page_number": 1,
            "chunk_index": 0,
            "content": "Core hours are 10:00 to 15:00 TRT.",
        },
    )
    mock_llm = MagicMock(spec=LLMService)
    mock_llm.create_embedding = AsyncMock(return_value=[1.0, 0.0, 0.0])
    override_rag_dep.llm = mock_llm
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
        headers=headers,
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
        organization_id=org_id,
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
    tenant_user_context: dict[str, object],
    override_rag_dep: MagicMock,
) -> None:
    """Verifies upstream LLM/Qdrant errors during /rag/ask map to HTTP 502."""
    headers = tenant_user_context["headers"]
    assert isinstance(headers, dict)

    mock_llm = MagicMock(spec=LLMService)
    mock_llm.create_embedding = AsyncMock(return_value=[0.0, 1.0, 0.0])
    override_rag_dep.llm = mock_llm
    mock_request = httpx.Request("POST", "http://localhost:11434/v1/chat/completions")
    override_rag_dep.ask_question = AsyncMock(
        side_effect=APIConnectionError(request=mock_request)
    )

    response = await client.post(
        "/rag/ask",
        json={"question": "What is the backup retention policy?"},
        headers=headers,
    )

    assert response.status_code == status.HTTP_502_BAD_GATEWAY
    assert (
        response.json()["detail"]
        == "RAG retrieval or generation service is currently unavailable."
    )


@pytest.mark.asyncio
async def test_ask_rag_stream_persists_conversation_and_emits_sse(
    client: AsyncClient,
    db_session: AsyncSession,
    tenant_user_context: dict[str, object],
    second_tenant_headers: dict[str, str],
    override_rag_dep: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies SSE token streaming, DB message persistence, and cross-tenant 404."""
    monkeypatch.setattr(database, "AsyncSessionFactory", AsyncTestingSessionFactory)

    headers = tenant_user_context["headers"]
    assert isinstance(headers, dict)
    org_id = tenant_user_context["org_id"]
    assert isinstance(org_id, int)

    hit = schemas.SemanticSearchResult(
        id="chunk-stream-1",
        score=0.94,
        payload={
            "organization_id": org_id,
            "source": "handbook.md",
            "page_number": 1,
            "chunk_index": 0,
            "content": "Core hours are 10:00 to 15:00 TRT.",
        },
    )

    async def fake_token_stream(
        prompt: str,
        system_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 500,
    ) -> AsyncGenerator[str, None]:
        yield "Core hours "
        yield "are 10:00 to 15:00 TRT [1]."

    mock_llm = MagicMock(spec=LLMService)
    mock_llm.generate_completion_stream = fake_token_stream
    override_rag_dep.llm = mock_llm
    override_rag_dep.retrieve_context = AsyncMock(return_value=[hit])
    override_rag_dep.build_context_prompt = MagicMock(
        return_value="<context>...</context>"
    )

    response = await client.post(
        "/rag/ask/stream",
        json={"question": "What are the core hours?"},
        headers=headers,
    )

    assert response.status_code == status.HTTP_200_OK
    assert response.headers["content-type"].startswith("text/event-stream")
    body = response.text
    assert "event: sources" in body
    assert "event: token" in body
    assert "Core hours " in body
    assert "are 10:00 to 15:00 TRT [1]." in body
    assert "event: done" in body

    conv_repo = ConversationRepository(db_session)
    user_id = tenant_user_context["user_id"]
    assert isinstance(user_id, int)
    conversations = await conv_repo.list_by_user_and_org(
        user_id=user_id,
        organization_id=org_id,
    )
    assert len(conversations) == 1
    conv = conversations[0]
    assert len(conv.messages) == 2
    assert conv.messages[0].role == "user"
    assert conv.messages[0].content == "What are the core hours?"
    assert conv.messages[1].role == "assistant"
    assert conv.messages[1].content == "Core hours are 10:00 to 15:00 TRT [1]."
    assert conv.messages[1].citations_json is not None

    # Cross-tenant isolation: Org 2 must receive 404 for Org 1's conversation_id
    cross_res = await client.post(
        "/rag/ask/stream",
        json={
            "question": "Can I read Org 1 conversation?",
            "conversation_id": conv.id,
        },
        headers=second_tenant_headers,
    )
    assert cross_res.status_code == status.HTTP_404_NOT_FOUND


@pytest.mark.asyncio
async def test_ask_rag_stream_no_context_short_circuit(
    client: AsyncClient,
    tenant_user_context: dict[str, object],
    override_rag_dep: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies empty retrieval short-circuits streaming without calling LLM."""
    monkeypatch.setattr(database, "AsyncSessionFactory", AsyncTestingSessionFactory)

    headers = tenant_user_context["headers"]
    assert isinstance(headers, dict)

    mock_llm = MagicMock(spec=LLMService)
    override_rag_dep.llm = mock_llm
    override_rag_dep.retrieve_context = AsyncMock(return_value=[])

    response = await client.post(
        "/rag/ask/stream",
        json={"question": "What is the travel budget?"},
        headers=headers,
    )

    assert response.status_code == status.HTTP_200_OK
    assert NO_CONTEXT_ANSWER in response.text
    assert "event: done" in response.text


@pytest.mark.asyncio
async def test_ask_rag_semantic_cache_hit_skips_ask_question(
    client: AsyncClient,
    tenant_user_context: dict[str, object],
    override_rag_dep: MagicMock,
) -> None:
    """Verifies a semantic cache HIT returns cached answer without calling RAG/LLM."""
    headers = tenant_user_context["headers"]
    assert isinstance(headers, dict)
    org_id = tenant_user_context["org_id"]
    assert isinstance(org_id, int)

    hit = schemas.SemanticSearchResult(
        id="chunk-cache-1",
        score=0.92,
        payload={
            "organization_id": org_id,
            "source": "hr_policy.md",
            "page_number": 1,
            "chunk_index": 0,
            "content": "Annual leave is 20 business days.",
        },
    )

    mock_llm = MagicMock(spec=LLMService)
    # First call stores vector [1.0, 0.0, 0.0]; second call uses cosine ~ 0.995
    mock_llm.create_embedding = AsyncMock(
        side_effect=[[1.0, 0.0, 0.0], [0.99, 0.1, 0.0]]
    )
    override_rag_dep.llm = mock_llm
    override_rag_dep.ask_question = AsyncMock(
        return_value=schemas.RAGQueryResponse(
            question="What is the annual leave policy?",
            answer="Employees receive 20 business days of annual leave [1].",
            sources=[hit],
            cited_sources=[hit],
        )
    )

    # 1. Cache MISS -> calls ask_question and populates Redis
    res_miss = await client.post(
        "/rag/ask",
        json={
            "question": "What is the annual leave policy?",
            "collection_name": "hr_cache_test",
        },
        headers=headers,
    )
    assert res_miss.status_code == status.HTTP_200_OK
    assert override_rag_dep.ask_question.await_count == 1

    # 2. Cache HIT -> semantically equivalent question skips ask_question
    res_hit = await client.post(
        "/rag/ask",
        json={
            "question": "How many annual leave days do we get?",
            "collection_name": "hr_cache_test",
        },
        headers=headers,
    )
    assert res_hit.status_code == status.HTTP_200_OK
    assert (
        res_hit.json()["answer"]
        == "Employees receive 20 business days of annual leave [1]."
    )
    assert override_rag_dep.ask_question.await_count == 1
