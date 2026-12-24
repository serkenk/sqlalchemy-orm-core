from collections.abc import AsyncGenerator
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import status
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

import database
import schemas
from conftest import AsyncTestingSessionFactory
from dependencies import get_rag_service
from main import app
from repositories.conversation_repository import ConversationRepository
from repositories.organization_repository import OrganizationRepository
from repositories.user_repository import UserRepository
from services.llm_service import LLMService
from services.rag_service import RAGService


async def _register_login_and_assign_org(
    client: AsyncClient,
    db_session: AsyncSession,
    org_name: str,
    org_slug: str,
    username: str,
    email: str,
    password: str = "password123",
) -> tuple[int, int, dict[str, str]]:
    """Creates an organization, registers/logs in a user, and returns auth headers."""
    org_repo = OrganizationRepository(db_session)
    user_repo = UserRepository(db_session)

    org = await org_repo.create(
        schemas.OrganizationCreate(name=org_name, slug=org_slug)
    )
    reg_res = await client.post(
        "/register",
        json={"username": username, "email": email, "password": password},
    )
    assert reg_res.status_code == status.HTTP_201_CREATED
    user_id: int = reg_res.json()["id"]

    user = await user_repo.get_by_id(user_id=user_id)
    assert user is not None
    await org_repo.assign_user(user=user, org_id=org.id)
    await db_session.commit()

    login_res = await client.post(
        "/login",
        data={"username": username, "password": password},
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    assert login_res.status_code == status.HTTP_200_OK
    access_token = login_res.json()["access_token"]
    return org.id, user_id, {"Authorization": f"Bearer {access_token}"}


@pytest.mark.asyncio
async def test_e2e_multi_tenant_rag_upload_stream_and_semantic_cache(
    client: AsyncClient,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Runs full Auth -> Upload -> Polling -> SSE Stream -> Semantic Cache flow."""
    monkeypatch.setattr(database, "AsyncSessionFactory", AsyncTestingSessionFactory)

    # 1. Multi-Tenant Auth (Org A & Org B via real /register and /login)
    org_a_id, user_a_id, headers_a = await _register_login_and_assign_org(
        client=client,
        db_session=db_session,
        org_name="Acme Corp",
        org_slug="acme-e2e",
        username="acme_user",
        email="acme@e2e.com",
    )
    org_b_id, _, headers_b = await _register_login_and_assign_org(
        client=client,
        db_session=db_session,
        org_name="Beta Labs",
        org_slug="beta-e2e",
        username="beta_user",
        email="beta@e2e.com",
    )

    mock_rag = MagicMock(spec=RAGService)
    mock_rag.ingest_document = AsyncMock(
        return_value=schemas.RAGIngestResponse(
            collection_name="e2e_docs",
            source="leave_policy.md",
            chunks_indexed=3,
        )
    )

    hit = schemas.SemanticSearchResult(
        id="e2e-chunk-1",
        score=0.95,
        payload={
            "organization_id": org_a_id,
            "source": "leave_policy.md",
            "page_number": 1,
            "chunk_index": 0,
            "content": "Employees receive 20 business days of annual leave.",
        },
    )

    async def fake_stream(
        prompt: str,
        system_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 500,
    ) -> AsyncGenerator[str, None]:
        yield "Employees receive "
        yield "20 business days of annual leave [1]."

    mock_llm = MagicMock(spec=LLMService)
    mock_llm.generate_completion_stream = fake_stream
    # Call 1 (Org A MISS), Call 2 (Org A HIT, cosine ~0.995), Call 3 (Org B MISS)
    mock_llm.create_embedding = AsyncMock(
        side_effect=[[1.0, 0.0, 0.0], [0.99, 0.1, 0.0], [1.0, 0.0, 0.0]]
    )

    mock_rag.llm = mock_llm
    mock_rag.retrieve_context = AsyncMock(return_value=[hit])
    mock_rag.build_context_prompt = MagicMock(return_value="<context>...</context>")
    mock_rag.ask_question = AsyncMock(
        side_effect=[
            schemas.RAGQueryResponse(
                question="What is the annual leave policy?",
                answer="Employees receive 20 business days of annual leave [1].",
                sources=[hit],
                cited_sources=[hit],
            ),
            schemas.RAGQueryResponse(
                question="What is the annual leave policy?",
                answer="I cannot find the answer in the provided documents.",
                sources=[],
                cited_sources=[],
            ),
        ]
    )

    app.dependency_overrides[get_rag_service] = lambda: mock_rag
    try:
        # 2. Async Document Upload (HTTP 202 PROCESSING -> Background READY)
        upload_res = await client.post(
            "/rag/upload",
            files={
                "file": (
                    "leave_policy.md",
                    b"# Leave Policy\n\n20 business days annual leave.",
                    "text/markdown",
                )
            },
            data={"collection_name": "e2e_docs"},
            headers=headers_a,
        )
        assert upload_res.status_code == status.HTTP_202_ACCEPTED
        doc_id = upload_res.json()["id"]
        assert upload_res.json()["status"] == "PROCESSING"

        status_res = await client.get(f"/rag/documents/{doc_id}", headers=headers_a)
        assert status_res.status_code == status.HTTP_200_OK
        assert status_res.json()["status"] == "READY"
        assert status_res.json()["chunk_count"] == 3

        # 3. Cross-Tenant Isolation: Org B cannot view Org A's document
        cross_doc_res = await client.get(f"/rag/documents/{doc_id}", headers=headers_b)
        assert cross_doc_res.status_code == status.HTTP_404_NOT_FOUND

        # 4. SSE Streaming Chat & Conversation Persistence
        stream_res = await client.post(
            "/rag/ask/stream",
            json={
                "question": "How many annual leave days do we get?",
                "collection_name": "e2e_docs",
            },
            headers=headers_a,
        )
        assert stream_res.status_code == status.HTTP_200_OK
        assert "event: sources" in stream_res.text
        assert "event: token" in stream_res.text
        assert "20 business days of annual leave [1]." in stream_res.text
        assert "event: done" in stream_res.text

        conv_repo = ConversationRepository(db_session)
        convs = await conv_repo.list_by_user_and_org(
            user_id=user_a_id, organization_id=org_a_id
        )
        assert len(convs) == 1
        assert len(convs[0].messages) == 2

        # Cross-tenant isolation: Org B cannot append to Org A's conversation
        cross_conv_res = await client.post(
            "/rag/ask/stream",
            json={
                "question": "Leak test",
                "collection_name": "e2e_docs",
                "conversation_id": convs[0].id,
            },
            headers=headers_b,
        )
        assert cross_conv_res.status_code == status.HTTP_404_NOT_FOUND

        # 5. Semantic Cache: Org A MISS -> Org A HIT -> Org B MISS (isolated)
        miss_a = await client.post(
            "/rag/ask",
            json={
                "question": "What is the annual leave policy?",
                "collection_name": "e2e_docs",
            },
            headers=headers_a,
        )
        assert miss_a.status_code == status.HTTP_200_OK
        assert mock_rag.ask_question.await_count == 1

        hit_a = await client.post(
            "/rag/ask",
            json={
                "question": "How many days of annual leave do employees receive?",
                "collection_name": "e2e_docs",
            },
            headers=headers_a,
        )
        assert hit_a.status_code == status.HTTP_200_OK
        assert (
            hit_a.json()["answer"]
            == "Employees receive 20 business days of annual leave [1]."
        )
        assert mock_rag.ask_question.await_count == 1

        miss_b = await client.post(
            "/rag/ask",
            json={
                "question": "What is the annual leave policy?",
                "collection_name": "e2e_docs",
            },
            headers=headers_b,
        )
        assert miss_b.status_code == status.HTTP_200_OK
        assert mock_rag.ask_question.await_count == 2
        assert mock_rag.ask_question.call_args.kwargs["organization_id"] == org_b_id
    finally:
        app.dependency_overrides.pop(get_rag_service, None)
