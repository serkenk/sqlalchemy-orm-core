from pathlib import Path
from typing import Annotated

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    UploadFile,
    status,
)
from openai import APIConnectionError, APIStatusError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import database
import models
import schemas
from dependencies import CurrentUser, DbSession, RAGServiceDep, RateLimiter
from repositories.document_repository import DocumentRepository
from services.document_parser import DocumentParserService
from services.rag_service import RAGService

router = APIRouter(
    prefix="/rag",
    tags=["RAG"],
)


def _require_organization_id(user: models.User) -> int:
    """Ensures the authenticated user belongs to an active organization."""
    if user.organization_id is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User must belong to an organization to access RAG resources.",
        )
    return user.organization_id


async def process_document_background(
    document_id: int,
    organization_id: int,
    file_bytes: bytes,
    filename: str,
    collection_name: str,
    rag_service: RAGService,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> None:
    """Runs chunking, embedding, and Qdrant indexing in an isolated DB session."""
    active_factory = session_factory or database.AsyncSessionFactory
    async with active_factory() as session:
        doc_repo = DocumentRepository(session)
        stmt = select(models.Document).where(
            models.Document.id == document_id,
            models.Document.organization_id == organization_id,
        )
        result = await session.execute(stmt)
        document = result.scalar_one_or_none()
        if document is None:
            return

        try:
            ingest_res = await rag_service.ingest_document(
                file_bytes=file_bytes,
                filename=filename,
                organization_id=organization_id,
                document_id=document_id,
                collection_name=collection_name,
            )
            await doc_repo.update_status(
                document=document,
                status="READY",
                chunk_count=ingest_res.chunks_indexed,
                error_message=None,
            )
        except Exception as exc:
            await doc_repo.update_status(
                document=document,
                status="FAILED",
                error_message=str(exc),
            )
        await session.commit()


@router.post(
    "/upload",
    response_model=schemas.DocumentRecordResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(RateLimiter(times=5, seconds=60))],
)
async def upload_document_endpoint(
    background_tasks: BackgroundTasks,
    db: DbSession,
    current_user: CurrentUser,
    rag_service: RAGServiceDep,
    file: Annotated[UploadFile, File(...)],
    collection_name: Annotated[
        str, Form(min_length=1, max_length=100)
    ] = "rag_documents",
) -> models.Document:
    """Validates file format, creates a PROCESSING record, and queues indexing."""
    org_id = _require_organization_id(current_user)
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must have a valid filename.",
        )

    extension = Path(file.filename).suffix.lower()
    if extension not in DocumentParserService.SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format: {extension}",
        )

    file_bytes = await file.read()
    doc_repo = DocumentRepository(db)
    document = await doc_repo.create(
        organization_id=org_id,
        uploaded_by=current_user.id,
        filename=file.filename,
        content_type=file.content_type or "application/octet-stream",
        collection_name=collection_name,
    )
    await db.commit()

    background_tasks.add_task(
        process_document_background,
        document_id=document.id,
        organization_id=org_id,
        file_bytes=file_bytes,
        filename=file.filename,
        collection_name=collection_name,
        rag_service=rag_service,
    )
    return document


@router.get(
    "/documents/{document_id}",
    response_model=schemas.DocumentRecordResponse,
)
async def get_document_status_endpoint(
    document_id: int,
    db: DbSession,
    current_user: CurrentUser,
) -> models.Document:
    """Returns processing status and metadata for an organization-scoped document."""
    org_id = _require_organization_id(current_user)
    doc_repo = DocumentRepository(db)
    document = await doc_repo.get_by_id_for_org(
        document_id=document_id,
        organization_id=org_id,
    )
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )
    return document


@router.post(
    "/ask",
    response_model=schemas.RAGQueryResponse,
    dependencies=[Depends(RateLimiter(times=10, seconds=60))],
)
async def ask_rag_endpoint(
    request: schemas.RAGQueryRequest,
    current_user: CurrentUser,
    rag_service: RAGServiceDep,
) -> schemas.RAGQueryResponse:
    """Retrieves tenant-scoped document chunks and generates a grounded answer."""
    org_id = _require_organization_id(current_user)
    try:
        return await rag_service.ask_question(
            question=request.question,
            organization_id=org_id,
            collection_name=request.collection_name,
            top_k=request.top_k,
            score_threshold=request.score_threshold,
            use_hybrid=request.use_hybrid,
            use_reranker=request.use_reranker,
            use_hyde=request.use_hyde,
        )
    except (APIConnectionError, APIStatusError, Exception) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="RAG retrieval or generation service is currently unavailable.",
        ) from exc
