import asyncio

from services.rag_service import RAGService
from services.text_chunker import TextChunkerService

COLLECTION_NAME = "naive_rag_demo"

SAMPLE_HANDBOOK = """# Engineering & Operations Handbook 2026

## 1. Remote Work & Core Hours
All backend and AI engineers operate under
a hybrid model with up to 3 remote days per week.
Core collaboration hours are strictly between 10:00 and 15:00 TRT (UTC+3).
Engineers must remain reachable on Slack during core hours for incident triage.

## 2. Production Database & Backup Policy
Primary PostgreSQL 17 clusters run automated WAL archiving
every 15 minutes to encrypted object storage.
Full logical backups (pg_dump) are executed daily at 03:00 UTC and retained for 30 days.
Direct manual DDL migrations on production databases
without Alembic review are strictly prohibited.

## 3. Incident Response SLA
Severity-1 (SEV-1) production outages require initial acknowledgment within 10 minutes.
Post-mortem root cause analysis documents must be published
within 48 hours of incident resolution.
"""


async def main() -> None:
    rag_service = RAGService(
        chunker_service=TextChunkerService(chunk_size=280, chunk_overlap=40),
    )

    # Reset collection for clean deterministic runs
    if await rag_service.vector.client.collection_exists(COLLECTION_NAME):
        await rag_service.vector.client.delete_collection(COLLECTION_NAME)

    ingest_res = await rag_service.ingest_document(
        file_bytes=SAMPLE_HANDBOOK.encode("utf-8"),
        filename="engineering_handbook_2026.md",
        organization_id=1,
        collection_name=COLLECTION_NAME,
    )
    print(
        f"[INGEST] Source: '{ingest_res.source}' | "
        f"Collection: '{ingest_res.collection_name}' | "
        f"Chunks Indexed: {ingest_res.chunks_indexed}\n"
    )

    queries = [
        "What are the core collaboration hours for engineers?",
        "How often do PostgreSQL WAL backups run and how long are full backups kept?",
        "What is the company budget for conference travel?",
    ]

    for query in queries:
        print(f"Question: {query}")
        response = await rag_service.ask_question(
            question=query,
            organization_id=1,
            collection_name=COLLECTION_NAME,
            top_k=2,
            score_threshold=0.55,
        )
        print(f"Answer  : {response.answer}")
        if response.cited_sources:
            print(
                f"  -> Cited Sources ({len(response.cited_sources)}/"
                f"{len(response.sources)} retrieved):"
            )
            for src in response.cited_sources:
                print(
                    f"     * {src.payload.get('source')} "
                    f"(Page {src.payload.get('page_number')}, "
                    f"Chunk {src.payload.get('chunk_index')}, "
                    f"Score: {src.score:.4f})"
                )
        elif response.sources:
            print("  -> Sources retrieved, but none explicitly cited by LLM.")
        else:
            print("  -> No sources exceeded similarity threshold (Short-circuited).")
        print("-" * 60)


if __name__ == "__main__":
    asyncio.run(main())
