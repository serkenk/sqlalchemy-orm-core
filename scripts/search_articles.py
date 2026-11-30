import asyncio

from services.llm_service import LLMService
from services.vector_service import VectorService

COLLECTION_NAME = "tech_articles"


async def run_search(
    llm_service: LLMService,
    vector_service: VectorService,
    query: str,
    limit: int = 3,
    score_threshold: float | None = None,
    metadata_filters: dict[str, str | int | bool] | None = None,
) -> None:
    print(
        f"\nQuery: '{query}' "
        f"(limit={limit}, threshold={score_threshold}, filters={metadata_filters})"
    )
    query_vector = await llm_service.create_embedding(query)
    results = await vector_service.search_similar(
        collection_name=COLLECTION_NAME,
        query_vector=query_vector,
        limit=limit,
        score_threshold=score_threshold,
        metadata_filters=metadata_filters,
    )

    if not results:
        print("  -> No matching articles found above the similarity threshold.")
        return

    for rank, item in enumerate(results, start=1):
        title = item.payload.get("title", "Unknown")
        author = item.payload.get("author", "Unknown")
        print(f"  {rank}. [Score: {item.score:.4f}] {title} (Author: {author})")


async def main() -> None:
    llm_service = LLMService()
    vector_service = VectorService()

    # 1. Anahtar kelime geçmese de anlamsal eşleşme (brute force -> Rate Limiting & JWT)
    await run_search(
        llm_service,
        vector_service,
        query="How do I stop brute force attacks and secure user sessions?",
        limit=3,
    )

    # 2. Veritabanı performansı sorgusu
    await run_search(
        llm_service,
        vector_service,
        query="Making slow database queries run faster",
        limit=3,
    )

    # 3. Alakasız sorguda score_threshold koruması
    await run_search(
        llm_service,
        vector_service,
        query="What is the best recipe for homemade pizza dough?",
        limit=3,
        score_threshold=0.55,
    )

    # 4. Payload index oluşturma ve Metadata Filtering (author == "Ahmet")
    await vector_service.create_payload_index(
        collection_name=COLLECTION_NAME,
        field_name="author",
    )
    await run_search(
        llm_service,
        vector_service,
        query="Database optimization and security",
        limit=3,
        metadata_filters={"author": "Ahmet"},
    )


if __name__ == "__main__":
    asyncio.run(main())
