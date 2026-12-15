from unittest.mock import AsyncMock, MagicMock

import pytest
from qdrant_client.models import PayloadSchemaType

import schemas
from services.document_parser import DocumentParserService
from services.llm_service import LLMService
from services.rag_service import (
    NO_CONTEXT_ANSWER,
    RAG_SYSTEM_PROMPT,
    RAGService,
)
from services.text_chunker import TextChunkerService
from services.vector_service import VectorService


@pytest.mark.asyncio
async def test_ingest_document_success() -> None:
    """Verifies tenant-scoped chunks are embedded, indexed, and upserted to Qdrant."""
    mock_llm = MagicMock(spec=LLMService)
    mock_llm.create_embedding = AsyncMock(
        side_effect=[
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
        ]
    )

    mock_vector = MagicMock(spec=VectorService)
    mock_vector.ensure_collection = AsyncMock(return_value=True)
    mock_vector.create_payload_index = AsyncMock()
    mock_vector.upsert_documents = AsyncMock()

    rag_service = RAGService(
        parser_service=DocumentParserService(),
        chunker_service=TextChunkerService(chunk_size=55, chunk_overlap=10),
        llm_service=mock_llm,
        vector_service=mock_vector,
    )

    raw_bytes = (
        b"First section explains FastAPI async architecture.\n\n"
        b"Second section covers Qdrant vector search."
    )
    response = await rag_service.ingest_document(
        file_bytes=raw_bytes,
        filename="guide.md",
        organization_id=1,
        document_id=42,
        collection_name="test_rag",
    )

    assert response.collection_name == "test_rag"
    assert response.source == "guide.md"
    assert response.chunks_indexed == 2

    mock_vector.ensure_collection.assert_awaited_once_with(collection_name="test_rag")
    mock_vector.create_payload_index.assert_awaited_once_with(
        collection_name="test_rag",
        field_name="organization_id",
        field_schema=PayloadSchemaType.INTEGER,
    )
    assert mock_llm.create_embedding.await_count == 2
    mock_vector.upsert_documents.assert_awaited_once()

    upsert_kwargs = mock_vector.upsert_documents.call_args.kwargs
    assert upsert_kwargs["collection_name"] == "test_rag"
    points = upsert_kwargs["points"]
    assert len(points) == 2
    assert points[0].vector == [0.1, 0.2, 0.3]
    assert points[0].payload["organization_id"] == 1
    assert points[0].payload["document_id"] == 42
    assert points[0].payload["source"] == "guide.md"
    assert points[0].payload["page_number"] == 1
    assert points[0].payload["chunk_index"] == 0
    assert "FastAPI async architecture" in points[0].payload["content"]


@pytest.mark.asyncio
async def test_ingest_document_empty_content_skips_vector_operations() -> None:
    """Verifies blank files return 0 chunks without calling embedding or Qdrant."""
    mock_llm = MagicMock(spec=LLMService)
    mock_llm.create_embedding = AsyncMock()

    mock_vector = MagicMock(spec=VectorService)
    mock_vector.ensure_collection = AsyncMock()
    mock_vector.upsert_documents = AsyncMock()

    rag_service = RAGService(
        llm_service=mock_llm,
        vector_service=mock_vector,
    )

    response = await rag_service.ingest_document(
        file_bytes=b"   \n\t  ",
        filename="blank.txt",
        organization_id=1,
        collection_name="test_rag",
    )

    assert response.chunks_indexed == 0
    mock_vector.ensure_collection.assert_not_awaited()
    mock_llm.create_embedding.assert_not_awaited()
    mock_vector.upsert_documents.assert_not_awaited()


@pytest.mark.asyncio
async def test_ask_question_short_circuits_and_enforces_tenant_filter() -> None:
    """Verifies Qdrant receives organization_id filter and short-circuits on empty."""
    mock_llm = MagicMock(spec=LLMService)
    mock_llm.create_embedding = AsyncMock(return_value=[0.1, 0.2, 0.3])
    mock_llm.generate_completion = AsyncMock()

    mock_vector = MagicMock(spec=VectorService)
    mock_vector.search_similar = AsyncMock(return_value=[])

    rag_service = RAGService(
        llm_service=mock_llm,
        vector_service=mock_vector,
    )

    result = await rag_service.ask_question(
        question="What is the company vacation policy?",
        organization_id=2,
        collection_name="test_rag",
        top_k=3,
        score_threshold=0.6,
    )

    assert result.question == "What is the company vacation policy?"
    assert result.answer == NO_CONTEXT_ANSWER
    assert result.sources == []
    mock_vector.search_similar.assert_awaited_once_with(
        collection_name="test_rag",
        query_vector=[0.1, 0.2, 0.3],
        limit=15,
        score_threshold=0.6,
        metadata_filters={"organization_id": 2},
    )
    mock_llm.generate_completion.assert_not_awaited()


@pytest.mark.asyncio
async def test_ask_question_injects_context_and_returns_grounded_answer() -> None:
    """Verifies retrieved chunks are formatted into XML context tags for the LLM."""
    search_hits = [
        schemas.SemanticSearchResult(
            id="point-1",
            score=0.89,
            payload={
                "organization_id": 1,
                "source": "handbook.pdf",
                "page_number": 4,
                "chunk_index": 0,
                "content": "Employees receive 20 days of paid annual leave.",
            },
        ),
        schemas.SemanticSearchResult(
            id="point-2",
            score=0.76,
            payload={
                "organization_id": 1,
                "source": "handbook.pdf",
                "page_number": 5,
                "chunk_index": 1,
                "content": "Unused leave can carry over up to 5 days.",
            },
        ),
    ]

    mock_llm = MagicMock(spec=LLMService)
    mock_llm.create_embedding = AsyncMock(return_value=[0.5, 0.6, 0.7])
    mock_llm.generate_completion = AsyncMock(
        return_value=(
            '{"answer": "Employees receive 20 days of paid annual leave [1].", '
            '"cited_indices": [1, 99]}'
        )
    )

    mock_vector = MagicMock(spec=VectorService)
    mock_vector.search_similar = AsyncMock(return_value=search_hits)

    rag_service = RAGService(
        llm_service=mock_llm,
        vector_service=mock_vector,
    )

    result = await rag_service.ask_question(
        question="How many days of annual leave do employees get?",
        organization_id=1,
        collection_name="hr_docs",
        use_reranker=False,
    )

    assert result.answer == "Employees receive 20 days of paid annual leave [1]."
    assert len(result.sources) == 2
    assert len(result.cited_sources) == 1
    assert result.cited_sources[0].id == "point-1"

    mock_vector.search_similar.assert_awaited_once_with(
        collection_name="hr_docs",
        query_vector=[0.5, 0.6, 0.7],
        limit=15,
        score_threshold=0.5,
        metadata_filters={"organization_id": 1},
    )

    gen_kwargs = mock_llm.generate_completion.call_args.kwargs
    assert gen_kwargs["system_prompt"] == RAG_SYSTEM_PROMPT
    assert gen_kwargs["temperature"] == 0.0
    assert gen_kwargs["max_tokens"] == 500
    assert gen_kwargs["response_format"] == {"type": "json_object"}
    assert "[1] (Source: handbook.pdf, Page: 4, Chunk: 0)" in gen_kwargs["prompt"]
    assert "Employees receive 20 days of paid annual leave." in gen_kwargs["prompt"]
    assert (
        "<question>\nHow many days of annual leave do employees get?\n</question>"
        in gen_kwargs["prompt"]
    )


@pytest.mark.asyncio
async def test_ask_question_fallback_on_malformed_json() -> None:
    """Verifies non-JSON LLM output falls back safely and retains all sources."""
    search_hits = [
        schemas.SemanticSearchResult(
            id="point-1",
            score=0.85,
            payload={
                "organization_id": 1,
                "source": "policy.md",
                "page_number": 1,
                "chunk_index": 0,
                "content": "Deployment freezes occur every Friday.",
            },
        )
    ]

    mock_llm = MagicMock(spec=LLMService)
    mock_llm.create_embedding = AsyncMock(return_value=[0.2, 0.3])
    mock_llm.generate_completion = AsyncMock(
        return_value="Deployment freezes occur every Friday."
    )

    mock_vector = MagicMock(spec=VectorService)
    mock_vector.search_similar = AsyncMock(return_value=search_hits)

    rag_service = RAGService(
        llm_service=mock_llm,
        vector_service=mock_vector,
    )

    result = await rag_service.ask_question(
        question="When do deployment freezes happen?",
        organization_id=1,
        collection_name="ops_docs",
        use_hybrid=False,
        use_reranker=False,
    )

    assert result.answer == "Deployment freezes occur every Friday."
    assert result.sources == search_hits
    assert result.cited_sources == search_hits


@pytest.mark.asyncio
async def test_ask_question_hybrid_rrf_boosts_exact_keyword_match() -> None:
    """Verifies Hybrid Search + RRF promotes exact SKU matches over dense-only hits."""
    dense_hits = [
        schemas.SemanticSearchResult(
            id="chunk-generic-1",
            score=0.91,
            payload={
                "organization_id": 1,
                "source": "catalog.pdf",
                "page_number": 1,
                "chunk_index": 0,
                "content": "Power supply specifications for standard server racks.",
            },
        ),
        schemas.SemanticSearchResult(
            id="chunk-generic-2",
            score=0.88,
            payload={
                "organization_id": 1,
                "source": "catalog.pdf",
                "page_number": 2,
                "chunk_index": 1,
                "content": "General power supply installation and safety guidelines.",
            },
        ),
        schemas.SemanticSearchResult(
            id="chunk-sku-target",
            score=0.84,
            payload={
                "organization_id": 1,
                "source": "catalog.pdf",
                "page_number": 3,
                "chunk_index": 2,
                "content": (
                    "Model SKU-94821 power supply delivers 1200W Platinum efficiency."
                ),
            },
        ),
    ]

    mock_llm = MagicMock(spec=LLMService)
    mock_llm.create_embedding = AsyncMock(return_value=[0.3, 0.4, 0.5])
    mock_llm.generate_completion = AsyncMock(
        return_value='{"answer": "SKU-94821 delivers 1200W [1].", "cited_indices": [1]}'
    )

    mock_vector = MagicMock(spec=VectorService)
    mock_vector.search_similar = AsyncMock(return_value=dense_hits)

    rag_service = RAGService(llm_service=mock_llm, vector_service=mock_vector)
    result = await rag_service.ask_question(
        question="What is the wattage of SKU-94821?",
        organization_id=1,
        collection_name="catalog_docs",
        top_k=2,
        use_hybrid=True,
        use_reranker=False,
    )

    assert len(result.sources) == 2
    assert result.sources[0].id == "chunk-sku-target"
    assert result.cited_sources[0].id == "chunk-sku-target"


@pytest.mark.asyncio
async def test_ask_question_reranker_reorders_and_trims_candidates() -> None:
    """Verifies RerankerService reorders hybrid candidates and selects top_k."""
    candidate_1 = schemas.SemanticSearchResult(
        id="chunk-1",
        score=0.88,
        payload={
            "organization_id": 1,
            "source": "guide.md",
            "page_number": 1,
            "chunk_index": 0,
            "content": "General overview of database backups.",
        },
    )
    candidate_2 = schemas.SemanticSearchResult(
        id="chunk-2",
        score=0.81,
        payload={
            "organization_id": 1,
            "source": "guide.md",
            "page_number": 2,
            "chunk_index": 1,
            "content": "WAL archiving runs every 15 minutes to S3.",
        },
    )

    reranked_top = [
        schemas.SemanticSearchResult(
            id="chunk-2",
            score=0.985,
            payload=candidate_2.payload,
        )
    ]

    mock_llm = MagicMock(spec=LLMService)
    mock_llm.create_embedding = AsyncMock(return_value=[0.1, 0.2])
    mock_llm.generate_completion = AsyncMock(
        return_value=(
            '{"answer": "WAL archiving runs every 15 minutes [1].", '
            '"cited_indices": [1]}'
        )
    )

    mock_vector = MagicMock(spec=VectorService)
    mock_vector.search_similar = AsyncMock(return_value=[candidate_1, candidate_2])

    mock_reranker = MagicMock()
    mock_reranker.rerank = AsyncMock(return_value=reranked_top)

    rag_service = RAGService(
        llm_service=mock_llm,
        vector_service=mock_vector,
        reranker_service=mock_reranker,
    )

    result = await rag_service.ask_question(
        question="How frequently does WAL archiving run?",
        organization_id=1,
        collection_name="ops_docs",
        top_k=1,
        use_hybrid=False,
        use_reranker=True,
    )

    mock_reranker.rerank.assert_awaited_once_with(
        query="How frequently does WAL archiving run?",
        documents=[candidate_1, candidate_2],
        top_k=1,
    )
    assert len(result.sources) == 1
    assert result.sources[0].id == "chunk-2"
    assert result.sources[0].score == 0.985
    assert result.cited_sources[0].id == "chunk-2"


@pytest.mark.asyncio
async def test_ask_question_hyde_embeds_hypothetical_doc_but_keeps_original_query() -> (
    None
):
    """Verifies HyDE embeds hypothetical text while preserving original query."""
    hit = schemas.SemanticSearchResult(
        id="chunk-wal",
        score=0.92,
        payload={
            "organization_id": 1,
            "source": "handbook.md",
            "page_number": 1,
            "chunk_index": 0,
            "content": "WAL archiving runs every 15 minutes.",
        },
    )

    mock_llm = MagicMock(spec=LLMService)
    mock_llm.generate_hypothetical_document = AsyncMock(
        return_value="PostgreSQL WAL archiving runs continuously every 15 minutes."
    )
    mock_llm.create_embedding = AsyncMock(return_value=[0.7, 0.8, 0.9])
    mock_llm.generate_completion = AsyncMock(
        return_value=(
            '{"answer": "WAL archiving runs every 15 minutes [1].", '
            '"cited_indices": [1]}'
        )
    )

    mock_vector = MagicMock(spec=VectorService)
    mock_vector.search_similar = AsyncMock(return_value=[hit])

    mock_reranker = MagicMock()
    mock_reranker.rerank = AsyncMock(return_value=[hit])

    rag_service = RAGService(
        llm_service=mock_llm,
        vector_service=mock_vector,
        reranker_service=mock_reranker,
    )

    result = await rag_service.ask_question(
        question="wal backup frequency?",
        organization_id=1,
        collection_name="ops_docs",
        top_k=1,
        use_hybrid=False,
        use_reranker=True,
        use_hyde=True,
    )

    mock_llm.generate_hypothetical_document.assert_awaited_once_with(
        "wal backup frequency?"
    )
    mock_llm.create_embedding.assert_awaited_once_with(
        "PostgreSQL WAL archiving runs continuously every 15 minutes."
    )
    mock_reranker.rerank.assert_awaited_once_with(
        query="wal backup frequency?",
        documents=[hit],
        top_k=1,
    )
    gen_prompt = mock_llm.generate_completion.call_args.kwargs["prompt"]
    assert "<question>\nwal backup frequency?\n</question>" in gen_prompt
    assert result.answer == "WAL archiving runs every 15 minutes [1]."
