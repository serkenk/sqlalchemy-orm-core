from unittest.mock import AsyncMock, MagicMock

import pytest

import schemas
from services.llm_service import LLMService
from services.rag_evaluator import RAG_JUDGE_SYSTEM_PROMPT, RAGEvaluatorService
from services.rag_service import NO_CONTEXT_ANSWER, RAGService


@pytest.mark.asyncio
async def test_evaluate_sample_grounded_answer() -> None:
    """Verifies evaluate_sample formats XML tags and parses judge JSON scores."""
    mock_llm = MagicMock(spec=LLMService)
    mock_llm.generate_completion = AsyncMock(
        return_value=(
            '{"faithfulness_score": 0.95, "relevance_score": 1.0, '
            '"reasoning": "Answer accurately reflects the WAL interval in context."}'
        )
    )

    evaluator = RAGEvaluatorService(llm_service=mock_llm)
    result = await evaluator.evaluate_sample(
        question="How often does WAL archiving run?",
        answer="WAL archiving runs every 15 minutes [1].",
        contexts=["Primary PostgreSQL 17 runs WAL archiving every 15 minutes."],
    )

    assert result.faithfulness_score == 0.95
    assert result.relevance_score == 1.0
    assert "WAL interval" in result.reasoning

    gen_kwargs = mock_llm.generate_completion.call_args.kwargs
    assert gen_kwargs["system_prompt"] == RAG_JUDGE_SYSTEM_PROMPT
    assert gen_kwargs["temperature"] == 0.0
    assert gen_kwargs["response_format"] == {"type": "json_object"}
    assert (
        "<question>\nHow often does WAL archiving run?\n</question>"
        in (gen_kwargs["prompt"])
    )
    assert (
        "[1] Primary PostgreSQL 17 runs WAL archiving every 15 minutes."
        in (gen_kwargs["prompt"])
    )


@pytest.mark.asyncio
async def test_evaluate_sample_empty_context_short_circuit() -> None:
    """Verifies empty contexts short-circuit without calling the judge LLM."""
    mock_llm = MagicMock(spec=LLMService)
    mock_llm.generate_completion = AsyncMock()

    evaluator = RAGEvaluatorService(llm_service=mock_llm)

    abstained = await evaluator.evaluate_sample(
        question="What is the travel budget?",
        answer=NO_CONTEXT_ANSWER,
        contexts=[],
    )
    assert abstained.faithfulness_score == 1.0
    assert abstained.relevance_score == 0.0

    hallucinated = await evaluator.evaluate_sample(
        question="What is the travel budget?",
        answer="The travel budget is $5,000 per year.",
        contexts=["   "],
    )
    assert hallucinated.faithfulness_score == 0.0
    assert hallucinated.relevance_score == 0.0
    mock_llm.generate_completion.assert_not_awaited()


@pytest.mark.asyncio
async def test_evaluate_sample_invalid_json_raises_value_error() -> None:
    """Verifies malformed judge LLM JSON output raises ValueError."""
    mock_llm = MagicMock(spec=LLMService)
    mock_llm.generate_completion = AsyncMock(return_value='{"faithfulness_score": 2.5}')

    evaluator = RAGEvaluatorService(llm_service=mock_llm)
    with pytest.raises(ValueError, match="invalid JSON schema"):
        await evaluator.evaluate_sample(
            question="Sample question?",
            answer="Sample answer.",
            contexts=["Sample context."],
        )


@pytest.mark.asyncio
async def test_evaluate_dataset_aggregates_metrics() -> None:
    """Verifies evaluate_dataset runs RAG queries and computes mean scores."""
    mock_rag = MagicMock(spec=RAGService)
    mock_rag.ask_question = AsyncMock(
        side_effect=[
            schemas.RAGQueryResponse(
                question="Q1",
                answer="A1",
                sources=[
                    schemas.SemanticSearchResult(
                        id="1", score=0.9, payload={"content": "Context 1"}
                    )
                ],
            ),
            schemas.RAGQueryResponse(
                question="Q2",
                answer=NO_CONTEXT_ANSWER,
                sources=[],
            ),
        ]
    )

    mock_llm = MagicMock(spec=LLMService)
    mock_llm.generate_completion = AsyncMock(
        return_value=(
            '{"faithfulness_score": 0.8, "relevance_score": 0.9, '
            '"reasoning": "Well grounded."}'
        )
    )

    evaluator = RAGEvaluatorService(llm_service=mock_llm, rag_service=mock_rag)
    report = await evaluator.evaluate_dataset(
        questions=["Q1", "Q2"],
        collection_name="eval_docs",
        top_k=2,
        score_threshold=0.55,
        use_hybrid=True,
        use_reranker=True,
        use_hyde=True,
    )

    assert report.total_samples == 2
    assert report.avg_faithfulness == 0.9
    assert report.avg_relevance == 0.45
    assert len(report.results) == 2
