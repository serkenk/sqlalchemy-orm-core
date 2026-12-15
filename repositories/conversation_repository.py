from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

import models


class ConversationRepository:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def create(
        self, organization_id: int, user_id: int, title: str
    ) -> models.Conversation:
        conv = models.Conversation(
            organization_id=organization_id,
            user_id=user_id,
            title=title,
        )
        self.db.add(conv)
        await self.db.flush()
        await self.db.refresh(conv)

        stmt = (
            select(models.Conversation)
            .where(models.Conversation.id == conv.id)
            .options(selectinload(models.Conversation.messages))
        )
        result = await self.db.execute(stmt)
        return result.scalar_one()

    async def get_by_id_for_org(
        self, conversation_id: int, organization_id: int
    ) -> models.Conversation | None:
        stmt = (
            select(models.Conversation)
            .where(
                models.Conversation.id == conversation_id,
                models.Conversation.organization_id == organization_id,
            )
            .options(selectinload(models.Conversation.messages))
            .execution_options(populate_existing=True)
        )
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def list_by_user_and_org(
        self, user_id: int, organization_id: int, skip: int = 0, limit: int = 50
    ) -> list[models.Conversation]:
        stmt = (
            select(models.Conversation)
            .where(
                models.Conversation.user_id == user_id,
                models.Conversation.organization_id == organization_id,
            )
            .options(selectinload(models.Conversation.messages))
            .execution_options(populate_existing=True)
            .order_by(models.Conversation.id.desc())
            .offset(skip)
            .limit(limit)
        )
        result = await self.db.execute(stmt)
        return list(result.scalars().all())

    async def add_message(
        self,
        conversation_id: int,
        role: str,
        content: str,
        citations_json: str | None = None,
    ) -> models.Message:
        msg = models.Message(
            conversation_id=conversation_id,
            role=role,
            content=content,
            citations_json=citations_json,
        )
        self.db.add(msg)
        await self.db.flush()
        await self.db.refresh(msg)
        return msg
