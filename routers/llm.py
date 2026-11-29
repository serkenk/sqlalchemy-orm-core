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
