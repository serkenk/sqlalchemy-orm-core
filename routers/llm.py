from fastapi import APIRouter, Depends, HTTPException, status
from openai import APIConnectionError, APIStatusError

import schemas
from dependencies import CurrentUser, LLMServiceDep, RateLimiter

router = APIRouter(
    prefix="/llm",
    tags=["LLM"],
)


@router.post(
    "/generate",
    response_model=schemas.LLMGenerateResponse,
    dependencies=[Depends(RateLimiter(times=5, seconds=60))],
)
async def generate_text_endpoint(
    request: schemas.LLMGenerateRequest,
    current_user: CurrentUser,
    llm_service: LLMServiceDep,
) -> schemas.LLMGenerateResponse:
    """Generates a text completion using the configured local or remote LLM."""
    try:
        generated_text = await llm_service.generate_completion(
            prompt=request.prompt,
            system_prompt=request.system_prompt,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        )
    except (APIConnectionError, APIStatusError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="LLM service is currently unavailable.",
        ) from exc

    return schemas.LLMGenerateResponse(
        model=llm_service.model,
        response=generated_text,
    )


@router.post(
    "/sql",
    response_model=schemas.LLMSQLResponse,
    dependencies=[Depends(RateLimiter(times=5, seconds=60))],
)
async def generate_sql_endpoint(
    request: schemas.LLMSQLRequest,
    current_user: CurrentUser,
    llm_service: LLMServiceDep,
) -> schemas.LLMSQLResponse:
    """Translates natural language into a read-only SQL query with strict guardrails."""
    try:
        sql_output = await llm_service.generate_sql_query(user_query=request.query)
    except (APIConnectionError, APIStatusError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="LLM service is currently unavailable.",
        ) from exc

    return schemas.LLMSQLResponse(
        model=llm_service.model,
        sql=sql_output,
    )


@router.post(
    "/extract-invoice",
    response_model=schemas.ExtractedInvoiceData,
    dependencies=[Depends(RateLimiter(times=5, seconds=60))],
)
async def extract_invoice_endpoint(
    request: schemas.EmailExtractRequest,
    current_user: CurrentUser,
    llm_service: LLMServiceDep,
) -> schemas.ExtractedInvoiceData:
    """Extracts structured invoice fields from raw email text."""
    try:
        return await llm_service.extract_invoice_data(email_text=request.email_text)
    except (APIConnectionError, APIStatusError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="LLM service is currently unavailable.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc


@router.post(
    "/analyze-review",
    response_model=schemas.ReviewAnalysisResponse,
    dependencies=[Depends(RateLimiter(times=5, seconds=60))],
)
async def analyze_review_endpoint(
    request: schemas.ReviewAnalysisRequest,
    current_user: CurrentUser,
    llm_service: LLMServiceDep,
) -> schemas.ReviewAnalysisResponse:
    """Analyzes a product review into sentiment, keywords, and summary."""
    try:
        return await llm_service.analyze_product_review(review_text=request.review_text)
    except (APIConnectionError, APIStatusError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="LLM service is currently unavailable.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
