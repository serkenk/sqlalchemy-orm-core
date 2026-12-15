import pytest
from sqlalchemy.ext.asyncio import AsyncSession

import schemas
from repositories.conversation_repository import ConversationRepository
from repositories.document_repository import DocumentRepository
from repositories.organization_repository import OrganizationRepository
from repositories.user_repository import UserRepository


@pytest.mark.asyncio
async def test_multi_tenant_isolation_for_documents_and_conversations(
    db_session: AsyncSession,
) -> None:
    """Verifies organizations cannot access each other's documents or chats."""
    org_repo = OrganizationRepository(db_session)
    user_repo = UserRepository(db_session)
    doc_repo = DocumentRepository(db_session)
    conv_repo = ConversationRepository(db_session)

    org_a = await org_repo.create(
        schemas.OrganizationCreate(name="Acme Corp", slug="acme-corp")
    )
    org_b = await org_repo.create(
        schemas.OrganizationCreate(name="Beta Labs", slug="beta-labs")
    )

    user_a = await user_repo.create(
        schemas.UserCreate(
            username="alice",
            email="alice@acme.com",
            password="password123",
        )
    )
    await org_repo.assign_user(user_a, org_a.id)
    assert user_a.organization_id == org_a.id

    doc_a = await doc_repo.create(
        organization_id=org_a.id,
        uploaded_by=user_a.id,
        filename="secret_roadmap.pdf",
        content_type="application/pdf",
    )
    assert doc_a.status == "PROCESSING"

    updated_doc = await doc_repo.update_status(
        document=doc_a,
        status="READY",
        chunk_count=12,
    )
    assert updated_doc.status == "READY"
    assert updated_doc.chunk_count == 12

    # Tenant isolation check: Org B must not see Org A's document
    assert await doc_repo.get_by_id_for_org(doc_a.id, org_b.id) is None
    assert await doc_repo.get_by_id_for_org(doc_a.id, org_a.id) is not None

    conv_a = await conv_repo.create(
        organization_id=org_a.id,
        user_id=user_a.id,
        title="Roadmap Q&A",
    )
    await conv_repo.add_message(
        conversation_id=conv_a.id,
        role="user",
        content="What is the Q4 target?",
    )
    await conv_repo.add_message(
        conversation_id=conv_a.id,
        role="assistant",
        content="Launch multi-tenant RAG [1].",
        citations_json='[{"source": "secret_roadmap.pdf", "page": 1}]',
    )

    loaded_conv = await conv_repo.get_by_id_for_org(conv_a.id, org_a.id)
    assert loaded_conv is not None
    assert len(loaded_conv.messages) == 2
    assert loaded_conv.messages[0].role == "user"
    assert loaded_conv.messages[1].citations_json is not None

    # Tenant isolation check: Org B must not see Org A's conversation
    assert await conv_repo.get_by_id_for_org(conv_a.id, org_b.id) is None
