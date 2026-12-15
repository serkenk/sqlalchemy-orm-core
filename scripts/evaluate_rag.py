import asyncio

from services.rag_evaluator import RAGEvaluatorService
from services.rag_service import RAGService
from services.text_chunker import TextChunkerService

COLLECTION_NAME = "rag_eval_demo"

SAMPLE_POLICY_DOC = """# Cloud Infrastructure & Security Standard 2026

## 1. API Rate Limiting & DDoS Protection
Public authentication endpoints (/login, /register) enforce a strict Redis
fixed-window rate limit of 5 requests per 60 seconds per client IP.
Exceeding the threshold returns HTTP 429 with a Retry-After header.

## 2. Database Backup & Recovery SLA
Production PostgreSQL 17 instances execute automated WAL archiving every
15 minutes to encrypted S3 buckets. Full logical snapshots run daily at
03:00 UTC with a 30-day retention window and a 4-hour RTO SLA.

## 3. Secrets & Token Rotation Policy
JWT access tokens expire after 30 minutes and refresh tokens after 7 days.
All production API keys must be rotated every 90 days via Vault.
"""

EVAL_QUESTIONS: list[str] = [
    "How many requests per minute are allowed on /login before rate limiting?",
    "How often are PostgreSQL WAL archives pushed to S3?",
    "What is the expiration lifetime of JWT access and refresh tokens?",
    "api keys rotate schedule?",
    "What is the reimbursement limit for home office monitors?",
]


async def main() -> None:
    rag_service = RAGService(
        chunker_service=TextChunkerService(chunk_size=260, chunk_overlap=40),
    )
    evaluator = RAGEvaluatorService(rag_service=rag_service)

    if await rag_service.vector.client.collection_exists(COLLECTION_NAME):
        await rag_service.vector.client.delete_collection(COLLECTION_NAME)

    ingest_res = await rag_service.ingest_document(
        file_bytes=SAMPLE_POLICY_DOC.encode("utf-8"),
        filename="cloud_security_standard_2026.md",
        organization_id=1,
        collection_name=COLLECTION_NAME,
    )
    print(
        f"[INGEST] Indexed {ingest_res.chunks_indexed} chunks into "
        f"'{ingest_res.collection_name}'.\n"
    )

    report = await evaluator.evaluate_dataset(
        questions=EVAL_QUESTIONS,
        collection_name=COLLECTION_NAME,
        top_k=2,
        score_threshold=0.5,
        use_hybrid=True,
        use_reranker=True,
        use_hyde=True,
    )

    for idx, item in enumerate(report.results, start=1):
        print(f"Sample {idx}: {item.question}")
        print(f"  Answer       : {item.answer}")
        print(
            f"  Scores       : Faithfulness={item.faithfulness_score:.2f} | "
            f"Relevance={item.relevance_score:.2f}"
        )
        print(f"  Reasoning    : {item.reasoning}")
        print("-" * 65)

    print(
        f"\n[EVALUATION SUMMARY] Total: {report.total_samples} | "
        f"Avg Faithfulness: {report.avg_faithfulness:.4f} | "
        f"Avg Relevance: {report.avg_relevance:.4f}"
    )


if __name__ == "__main__":
    asyncio.run(main())
