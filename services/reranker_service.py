import asyncio
from typing import Any

from flashrank import Ranker, RerankRequest

import schemas

DEFAULT_RERANKER_MODEL = "ms-marco-MiniLM-L-12-v2"


class RerankerService:
    """Two-stage Cross-Encoder reranker service powered by FlashRank."""

    def __init__(
        self,
        ranker: Any | None = None,
        model_name: str = DEFAULT_RERANKER_MODEL,
        cache_dir: str = ".flashrank_cache",
    ) -> None:
        self._ranker = ranker
        self.model_name = model_name
        self.cache_dir = cache_dir

    @property
    def ranker(self) -> Any:
        """Returns injected ranker or lazily initializes the FlashRank ONNX model."""
        if self._ranker is None:
            self._ranker = Ranker(
                model_name=self.model_name,
                cache_dir=self.cache_dir,
            )
        return self._ranker

    async def rerank(
        self,
        query: str,
        documents: list[schemas.SemanticSearchResult],
        top_k: int = 3,
    ) -> list[schemas.SemanticSearchResult]:
        """Scores and reorders candidate documents
        against the query via Cross-Encoder."""
        if not documents or top_k <= 0:
            return []

        docs_by_index: dict[int, schemas.SemanticSearchResult] = {}
        passages: list[dict[str, Any]] = []

        for idx, doc in enumerate(documents):
            docs_by_index[idx] = doc
            passages.append(
                {
                    "id": idx,
                    "text": str(doc.payload.get("content", "")),
                }
            )

        rerank_request = RerankRequest(query=query, passages=passages)
        ranked_outputs: list[dict[str, Any]] = await asyncio.to_thread(
            self.ranker.rerank,
            rerank_request,
        )

        reranked_results: list[schemas.SemanticSearchResult] = []
        for item in ranked_outputs[:top_k]:
            original_idx = int(item["id"])
            original_doc = docs_by_index[original_idx]
            reranked_results.append(
                schemas.SemanticSearchResult(
                    id=original_doc.id,
                    score=float(item["score"]),
                    payload=original_doc.payload,
                )
            )

        return reranked_results
