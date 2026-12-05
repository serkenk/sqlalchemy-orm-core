import math
import re
from collections import Counter

import schemas

TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Tokenizes text into lowercase alphanumeric and hyphen/underscore terms."""
    return TOKEN_PATTERN.findall(text.lower())


class BM25Retriever:
    """In-memory Okapi BM25 sparse keyword retriever over candidate documents."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 <= 0:
            raise ValueError("k1 must be greater than 0.")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be between 0.0 and 1.0.")
        self.k1 = k1
        self.b = b

    def search(
        self,
        query: str,
        documents: list[schemas.SemanticSearchResult],
        limit: int = 5,
    ) -> list[schemas.SemanticSearchResult]:
        """Ranks candidate documents against the query using Okapi BM25."""
        if not documents or limit <= 0:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        tokenized_docs: list[list[str]] = []
        doc_freqs: Counter[str] = Counter()

        for doc in documents:
            content = str(doc.payload.get("content", ""))
            tokens = tokenize(content)
            tokenized_docs.append(tokens)
            for unique_token in set(tokens):
                doc_freqs[unique_token] += 1

        num_docs = len(documents)
        avg_doc_len = sum(len(t) for t in tokenized_docs) / num_docs
        if avg_doc_len == 0.0:
            return []

        scored_results: list[schemas.SemanticSearchResult] = []
        for doc, doc_tokens in zip(documents, tokenized_docs, strict=True):
            if not doc_tokens:
                continue

            term_counts = Counter(doc_tokens)
            doc_len = len(doc_tokens)
            score = 0.0

            for q_token in query_tokens:
                tf = term_counts.get(q_token, 0)
                if tf == 0:
                    continue
                df = doc_freqs[q_token]
                idf = math.log((num_docs - df + 0.5) / (df + 0.5) + 1.0)
                numerator = tf * (self.k1 + 1.0)
                denominator = tf + self.k1 * (
                    1.0 - self.b + self.b * (doc_len / avg_doc_len)
                )
                score += idf * (numerator / denominator)

            if score > 0.0:
                scored_results.append(
                    schemas.SemanticSearchResult(
                        id=doc.id,
                        score=score,
                        payload=doc.payload,
                    )
                )

        scored_results.sort(key=lambda item: item.score, reverse=True)
        return scored_results[:limit]


def reciprocal_rank_fusion(
    ranked_lists: list[list[schemas.SemanticSearchResult]],
    k: int = 60,
    limit: int | None = None,
) -> list[schemas.SemanticSearchResult]:
    """Fuses multiple ranked result lists using Reciprocal Rank Fusion (RRF)."""
    if k <= 0:
        raise ValueError("RRF smoothing constant k must be greater than 0.")

    rrf_scores: dict[str, float] = {}
    docs_by_key: dict[str, schemas.SemanticSearchResult] = {}

    for result_list in ranked_lists:
        for rank, item in enumerate(result_list, start=1):
            doc_key = str(item.id)
            rrf_scores[doc_key] = rrf_scores.get(doc_key, 0.0) + (1.0 / (k + rank))
            if doc_key not in docs_by_key:
                docs_by_key[doc_key] = item

    sorted_keys = sorted(
        rrf_scores.keys(),
        key=lambda key: (-rrf_scores[key], key),
    )

    fused: list[schemas.SemanticSearchResult] = [
        schemas.SemanticSearchResult(
            id=docs_by_key[key].id,
            score=rrf_scores[key],
            payload=docs_by_key[key].payload,
        )
        for key in sorted_keys
    ]

    return fused[:limit] if limit is not None else fused
