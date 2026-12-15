from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

import models


class DocumentRepository:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def create(
        self,
        organization_id: int,
        uploaded_by: int | None,
        filename: str,
        content_type: str,
        collection_name: str = "rag_documents",
    ) -> models.Document:
        doc = models.Document(
            organization_id=organization_id,
            uploaded_by=uploaded_by,
            filename=filename,
            content_type=content_type,
            collection_name=collection_name,
            status="PROCESSING",
            chunk_count=0,
        )
        self.db.add(doc)
        await self.db.flush()
        await self.db.refresh(doc)
        return doc

    async def get_by_id_for_org(
        self, document_id: int, organization_id: int
    ) -> models.Document | None:
        stmt = select(models.Document).where(
            models.Document.id == document_id,
            models.Document.organization_id == organization_id,
        )
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def list_by_org(
        self, organization_id: int, skip: int = 0, limit: int = 50
    ) -> list[models.Document]:
        stmt = (
            select(models.Document)
            .where(models.Document.organization_id == organization_id)
            .order_by(models.Document.id.desc())
            .offset(skip)
            .limit(limit)
        )
        result = await self.db.execute(stmt)
        return list(result.scalars().all())

    async def update_status(
        self,
        document: models.Document,
        status: str,
        chunk_count: int | None = None,
        error_message: str | None = None,
    ) -> models.Document:
        document.status = status
        if chunk_count is not None:
            document.chunk_count = chunk_count
        document.error_message = error_message
        await self.db.flush()
        await self.db.refresh(document)
        return document
