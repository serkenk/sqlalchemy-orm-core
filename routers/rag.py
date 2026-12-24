import json
from collections.abc import AsyncGenerator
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
from fastapi.responses import StreamingResponse
from openai import APIConnectionError, APIStatusError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import database
import models
import schemas
from dependencies import (
    CurrentUser,
    DbSession,
    RAGServiceDep,
    RateLimiter,
    SemanticCacheDep,
)
from repositories.conversation_repository import ConversationRepository
from repositories.document_repository import DocumentRepository
from services.document_parser import DocumentParserService
from services.observability import log_telemetry_event, trace_span
from services.rag_service import (
    NO_CONTEXT_ANSWER,
    RAG_STREAM_SYSTEM_PROMPT,
    RAGService,
)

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
    semantic_cache: SemanticCacheDep,
) -> schemas.RAGQueryResponse:
    """Retrieves tenant-scoped chunks with Redis semantic caching and answers."""
    org_id = _require_organization_id(current_user)
    try:
        query_vector = await rag_service.llm.create_embedding(request.question)
        cached = await semantic_cache.get(
            organization_id=org_id,
            collection_name=request.collection_name,
            query_vector=query_vector,
        )
        if cached is not None:
            log_telemetry_event(
                event="rag.cache",
                cache_status="HIT",
                organization_id=org_id,
                collection_name=request.collection_name,
            )
            return schemas.RAGQueryResponse(
                question=request.question,
                answer=cached["answer"],
                sources=[
                    schemas.SemanticSearchResult.model_validate(item)
                    for item in cached["sources"]
                ],
                cited_sources=[
                    schemas.SemanticSearchResult.model_validate(item)
                    for item in cached["cited_sources"]
                ],
            )

        log_telemetry_event(
            event="rag.cache",
            cache_status="MISS",
            organization_id=org_id,
            collection_name=request.collection_name,
        )
        async with trace_span(
            "rag.ask_question",
            organization_id=org_id,
            collection_name=request.collection_name,
            use_hybrid=request.use_hybrid,
            use_reranker=request.use_reranker,
            use_hyde=request.use_hyde,
        ) as span:
            response = await rag_service.ask_question(
                question=request.question,
                organization_id=org_id,
                collection_name=request.collection_name,
                top_k=request.top_k,
                score_threshold=request.score_threshold,
                use_hybrid=request.use_hybrid,
                use_reranker=request.use_reranker,
                use_hyde=request.use_hyde,
            )
            span["source_count"] = len(response.sources)
        if response.sources and response.answer != NO_CONTEXT_ANSWER:
            await semantic_cache.set(
                organization_id=org_id,
                collection_name=request.collection_name,
                query_vector=query_vector,
                answer=response.answer,
                sources=[item.model_dump(mode="json") for item in response.sources],
                cited_sources=[
                    item.model_dump(mode="json") for item in response.cited_sources
                ],
            )
        return response
    except (APIConnectionError, APIStatusError, Exception) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="RAG retrieval or generation service is currently unavailable.",
        ) from exc


def _format_sse(event: str, data: dict[str, object]) -> str:
    """Formats a single Server-Sent Event frame."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post(
    "/ask/stream",
    dependencies=[Depends(RateLimiter(times=10, seconds=60))],
)
async def ask_rag_stream_endpoint(
    request: schemas.RAGQueryRequest,
    db: DbSession,
    current_user: CurrentUser,
    rag_service: RAGServiceDep,
) -> StreamingResponse:
    """Streams grounded RAG tokens via SSE and persists conversation history."""
    org_id = _require_organization_id(current_user)
    conv_repo = ConversationRepository(db)

    if request.conversation_id is not None:
        conversation = await conv_repo.get_by_id_for_org(
            conversation_id=request.conversation_id,
            organization_id=org_id,
        )
        if conversation is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Conversation not found.",
            )
    else:
        title = request.question[:80]
        conversation = await conv_repo.create(
            organization_id=org_id,
            user_id=current_user.id,
            title=title,
        )

    await conv_repo.add_message(
        conversation_id=conversation.id,
        role="user",
        content=request.question,
    )
    conversation_id = conversation.id
    await db.commit()

    async def event_generator() -> AsyncGenerator[str, None]:
        full_answer_parts: list[str] = []
        serialized_sources: list[dict[str, object]] = []

        try:
            async with trace_span(
                "rag.stream_retrieve",
                organization_id=org_id,
                collection_name=request.collection_name,
                conversation_id=conversation_id,
            ) as span:
                results = await rag_service.retrieve_context(
                    question=request.question,
                    organization_id=org_id,
                    collection_name=request.collection_name,
                    top_k=request.top_k,
                    score_threshold=request.score_threshold,
                    use_hybrid=request.use_hybrid,
                    use_reranker=request.use_reranker,
                    use_hyde=request.use_hyde,
                )
                span["source_count"] = len(results)

            serialized_sources = [item.model_dump(mode="json") for item in results]
            yield _format_sse(
                "sources",
                {"conversation_id": conversation_id, "sources": serialized_sources},
            )

            if not results:
                full_answer_parts.append(NO_CONTEXT_ANSWER)
                yield _format_sse("token", {"text": NO_CONTEXT_ANSWER})
            else:
                user_prompt = rag_service.build_context_prompt(
                    question=request.question,
                    results=results,
                )
                async for token in rag_service.llm.generate_completion_stream(
                    prompt=user_prompt,
                    system_prompt=RAG_STREAM_SYSTEM_PROMPT,
                    temperature=0.0,
                    max_tokens=500,
                ):
                    full_answer_parts.append(token)
                    yield _format_sse("token", {"text": token})

            final_answer = "".join(full_answer_parts).strip()
            citations_json = (
                json.dumps(serialized_sources, ensure_ascii=False)
                if serialized_sources
                else None
            )

            async with database.AsyncSessionFactory() as session:
                stream_conv_repo = ConversationRepository(session)
                await stream_conv_repo.add_message(
                    conversation_id=conversation_id,
                    role="assistant",
                    content=final_answer,
                    citations_json=citations_json,
                )
                await session.commit()

            yield _format_sse("done", {"conversation_id": conversation_id})
        except (APIConnectionError, APIStatusError, Exception) as exc:
            yield _format_sse("error", {"detail": str(exc)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
