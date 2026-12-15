from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

import models
import schemas


class OrganizationRepository:
    def __init__(self, db: AsyncSession) -> None:
        self.db = db

    async def create(self, org_in: schemas.OrganizationCreate) -> models.Organization:
        org = models.Organization(name=org_in.name, slug=org_in.slug)
        self.db.add(org)
        await self.db.flush()
        await self.db.refresh(org)
        return org

    async def get_by_id(self, org_id: int) -> models.Organization | None:
        stmt = select(models.Organization).where(models.Organization.id == org_id)
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_slug(self, slug: str) -> models.Organization | None:
        stmt = select(models.Organization).where(models.Organization.slug == slug)
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def assign_user(self, user: models.User, org_id: int) -> models.User:
        user.organization_id = org_id
        await self.db.flush()
        await self.db.refresh(user)
        return user
