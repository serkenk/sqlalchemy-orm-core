from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from openai import APIConnectionError, APIStatusError
from pypdf.errors import PdfReadError

import schemas
from dependencies import CurrentUser, RAGServiceDep, RateLimiter

router = APIRouter(
    prefix="/rag",
    tags=["RAG"],
)


@router.post(
    "/upload",
    response_model=schemas.RAGIngestResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(RateLimiter(times=5, seconds=60))],
)
async def upload_document_endpoint(
    current_user: CurrentUser,
    rag_service: RAGServiceDep,
    file: Annotated[UploadFile, File(...)],
    collection_name: Annotated[
        str, Form(min_length=1, max_length=100)
    ] = "rag_documents",
) -> schemas.RAGIngestResponse:
    """Parses, chunks, embeds, and indexes an uploaded TXT, MD, or PDF file."""
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must have a valid filename.",
        )

    file_bytes = await file.read()
    try:
        return await rag_service.ingest_document(
            file_bytes=file_bytes,
            filename=file.filename,
            collection_name=collection_name,
        )
    except (ValueError, UnicodeDecodeError, PdfReadError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except (APIConnectionError, APIStatusError, Exception) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="RAG ingestion upstream service is currently unavailable.",
        ) from exc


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
    """Retrieves relevant document chunks and generates a grounded answer."""
    try:
        return await rag_service.ask_question(
            question=request.question,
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
