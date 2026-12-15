from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi import status
from httpx import AsyncClient
from openai import APIConnectionError

import schemas
from dependencies import get_llm_service
from main import app
from security import create_access_token
from services.llm_service import (
    HYDE_SYSTEM_PROMPT,
    INVOICE_EXTRACT_SYSTEM_PROMPT,
    REVIEW_ANALYSIS_SYSTEM_PROMPT,
    SQL_GUARDRAIL_SYSTEM_PROMPT,
    LLMService,
)


@pytest.mark.asyncio
async def test_generate_completion_success() -> None:
    """Verifies that LLMService accurately extracts and returns message content."""
    mock_choice = MagicMock()
    mock_choice.message.content = "Test AI generated response"

    mock_response = MagicMock()
    mock_response.choices = [mock_choice]

    mock_client = AsyncMock()
    mock_client.chat.completions.create.return_value = mock_response

    llm_service = LLMService(client=mock_client, model="llama3.2:1b")
    result = await llm_service.generate_completion(
        prompt="Explain FastAPI",
        system_prompt="You are an engineering mentor.",
    )

    assert result == "Test AI generated response"
    mock_client.chat.completions.create.assert_awaited_once_with(
        model="llama3.2:1b",
        messages=[
            {"role": "system", "content": "You are an engineering mentor."},
            {"role": "user", "content": "Explain FastAPI"},
        ],
        temperature=0.7,
        max_tokens=500,
    )


@pytest.mark.asyncio
async def test_llm_service_ollama_default_config() -> None:
    """
    Verifies that LLMService configures
    local Ollama endpoints correctly by default.
    """
    service = LLMService()
    assert service.model == "qwen2.5-coder:1.5b"
    assert service.embedding_model == "nomic-embed-text"
    assert service.base_url == "http://localhost:11434/v1"


@pytest.mark.asyncio
async def test_generate_hypothetical_document_success_and_fallback() -> None:
    """Verifies HyDE generates a hypothetical passage and falls back on blank output."""
    mock_choice = MagicMock()
    mock_choice.message.content = (
        "Automated WAL archiving captures database changes every 15 minutes."
    )

    mock_response = MagicMock()
    mock_response.choices = [mock_choice]

    mock_client = AsyncMock()
    mock_client.chat.completions.create.return_value = mock_response

    llm_service = LLMService(client=mock_client, model="qwen2.5-coder:1.5b")
    passage = await llm_service.generate_hypothetical_document(
        user_query="backups broken what do?"
    )

    assert (
        passage == "Automated WAL archiving captures database changes every 15 minutes."
    )
    mock_client.chat.completions.create.assert_awaited_once_with(
        model="qwen2.5-coder:1.5b",
        messages=[
            {"role": "system", "content": HYDE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": "<user_query>\nbackups broken what do?\n</user_query>",
            },
        ],
        temperature=0.3,
        max_tokens=200,
    )

    # Empty LLM output fallback verification
    mock_choice.message.content = "   "
    fallback_passage = await llm_service.generate_hypothetical_document(
        user_query="backups broken what do?"
    )
    assert fallback_passage == "backups broken what do?"


@pytest.mark.asyncio
async def test_create_embedding_success() -> None:
    """Verifies that LLMService extracts the vector embedding list from response."""
    mock_embedding_item = MagicMock()
    mock_embedding_item.embedding = [0.1, -0.2, 0.3, 0.4]

    mock_response = MagicMock()
    mock_response.data = [mock_embedding_item]

    mock_client = AsyncMock()
    mock_client.embeddings.create.return_value = mock_response

    llm_service = LLMService(client=mock_client, embedding_model="nomic-embed-text")
    result = await llm_service.create_embedding(text="Sample semantic text")

    assert result == [0.1, -0.2, 0.3, 0.4]
    mock_client.embeddings.create.assert_awaited_once_with(
        model="nomic-embed-text",
        input="Sample semantic text",
    )


@pytest.mark.asyncio
async def test_generate_endpoint_success(client: AsyncClient) -> None:
    """Verifies authenticated POST /llm/generate returns HTTP 200 with AI response."""
    reg_res = await client.post(
        "/register",
        json={
            "username": "llm_user",
            "email": "llm_user@example.com",
            "password": "password123",
        },
    )
    user_id = reg_res.json()["id"]
    token = create_access_token(subject=user_id)
    headers = {"Authorization": f"Bearer {token}"}

    mock_service = MagicMock(spec=LLMService)
    mock_service.model = "qwen2.5-coder:1.5b"
    mock_service.generate_completion = AsyncMock(
        return_value="Generated FastAPI explanation."
    )

    app.dependency_overrides[get_llm_service] = lambda: mock_service
    try:
        response = await client.post(
            "/llm/generate",
            json={
                "prompt": "Explain dependency injection",
                "temperature": 0.5,
                "max_tokens": 250,
            },
            headers=headers,
        )
    finally:
        app.dependency_overrides.pop(get_llm_service, None)

    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert data["model"] == "qwen2.5-coder:1.5b"
    assert data["response"] == "Generated FastAPI explanation."
    mock_service.generate_completion.assert_awaited_once_with(
        prompt="Explain dependency injection",
        system_prompt="You are a helpful AI backend assistant.",
        temperature=0.5,
        max_tokens=250,
    )


@pytest.mark.asyncio
async def test_generate_endpoint_unauthorized(client: AsyncClient) -> None:
    """Verifies unauthenticated POST /llm/generate is rejected with HTTP 401."""
    response = await client.post(
        "/llm/generate",
        json={"prompt": "Hello LLM"},
    )
    assert response.status_code == status.HTTP_401_UNAUTHORIZED


@pytest.mark.asyncio
async def test_generate_endpoint_upstream_connection_error(
    client: AsyncClient,
) -> None:
    """Verifies APIConnectionError from LLM provider maps to HTTP 502 Bad Gateway."""
    reg_res = await client.post(
        "/register",
        json={
            "username": "llm_err_user",
            "email": "llm_err@example.com",
            "password": "password123",
        },
    )
    user_id = reg_res.json()["id"]
    token = create_access_token(subject=user_id)
    headers = {"Authorization": f"Bearer {token}"}

    mock_service = MagicMock(spec=LLMService)
    mock_service.model = "qwen2.5-coder:1.5b"
    mock_request = httpx.Request("POST", "http://localhost:11434/v1/chat/completions")
    mock_service.generate_completion = AsyncMock(
        side_effect=APIConnectionError(request=mock_request)
    )

    app.dependency_overrides[get_llm_service] = lambda: mock_service
    try:
        response = await client.post(
            "/llm/generate",
            json={"prompt": "Trigger connection error"},
            headers=headers,
        )
    finally:
        app.dependency_overrides.pop(get_llm_service, None)

    assert response.status_code == status.HTTP_502_BAD_GATEWAY
    assert response.json()["detail"] == "LLM service is currently unavailable."


@pytest.mark.asyncio
async def test_generate_sql_query_guardrails() -> None:
    """Verifies generate_sql_query wraps user input and enforces strict guardrails."""
    mock_choice = MagicMock()
    mock_choice.message.content = "SELECT id, username FROM users;"

    mock_response = MagicMock()
    mock_response.choices = [mock_choice]

    mock_client = AsyncMock()
    mock_client.chat.completions.create.return_value = mock_response

    llm_service = LLMService(client=mock_client, model="qwen2.5-coder:1.5b")
    result = await llm_service.generate_sql_query(
        user_query="Get all user IDs and usernames"
    )

    assert result == "SELECT id, username FROM users;"
    mock_client.chat.completions.create.assert_awaited_once_with(
        model="qwen2.5-coder:1.5b",
        messages=[
            {"role": "system", "content": SQL_GUARDRAIL_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "<user_query>\nGet all user IDs and usernames\n</user_query>"
                ),
            },
        ],
        temperature=0.1,
        max_tokens=300,
    )


@pytest.mark.asyncio
async def test_generate_sql_endpoint_success(client: AsyncClient) -> None:
    """Verifies authenticated POST /llm/sql returns HTTP 200 with SQL query."""
    reg_res = await client.post(
        "/register",
        json={
            "username": "sql_user",
            "email": "sql_user@example.com",
            "password": "password123",
        },
    )
    user_id = reg_res.json()["id"]
    token = create_access_token(subject=user_id)
    headers = {"Authorization": f"Bearer {token}"}

    mock_service = MagicMock(spec=LLMService)
    mock_service.model = "qwen2.5-coder:1.5b"
    mock_service.generate_sql_query = AsyncMock(
        return_value="SELECT * FROM posts WHERE user_id = 1;"
    )

    app.dependency_overrides[get_llm_service] = lambda: mock_service
    try:
        response = await client.post(
            "/llm/sql",
            json={"query": "Show all posts for user 1"},
            headers=headers,
        )
    finally:
        app.dependency_overrides.pop(get_llm_service, None)

    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert data["model"] == "qwen2.5-coder:1.5b"
    assert data["sql"] == "SELECT * FROM posts WHERE user_id = 1;"
    mock_service.generate_sql_query.assert_awaited_once_with(
        user_query="Show all posts for user 1"
    )


@pytest.mark.asyncio
async def test_generate_sql_endpoint_unauthorized(client: AsyncClient) -> None:
    """Verifies unauthenticated POST /llm/sql is rejected with HTTP 401."""
    response = await client.post(
        "/llm/sql",
        json={"query": "List all users"},
    )
    assert response.status_code == status.HTTP_401_UNAUTHORIZED


@pytest.mark.asyncio
async def test_extract_invoice_data_success() -> None:
    """Verifies extract_invoice_data parses valid JSON into ExtractedInvoiceData."""
    mock_choice = MagicMock()
    mock_choice.message.content = (
        '{"sender_name": "Acme Cloud Corp", "invoice_amount": 249.99, '
        '"due_date": "2026-12-15"}'
    )

    mock_response = MagicMock()
    mock_response.choices = [mock_choice]

    mock_client = AsyncMock()
    mock_client.chat.completions.create.return_value = mock_response

    llm_service = LLMService(client=mock_client, model="qwen2.5-coder:1.5b")
    sample_email = "Hello, your Acme Cloud Corp invoice of $249.99 is due 2026-12-15."
    result = await llm_service.extract_invoice_data(email_text=sample_email)

    assert isinstance(result, schemas.ExtractedInvoiceData)
    assert result.sender_name == "Acme Cloud Corp"
    assert result.invoice_amount == 249.99
    assert result.due_date == "2026-12-15"
    mock_client.chat.completions.create.assert_awaited_once_with(
        model="qwen2.5-coder:1.5b",
        messages=[
            {"role": "system", "content": INVOICE_EXTRACT_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"<email_text>\n{sample_email}\n</email_text>",
            },
        ],
        temperature=0.0,
        max_tokens=200,
        response_format={"type": "json_object"},
    )


@pytest.mark.asyncio
async def test_extract_invoice_data_invalid_json() -> None:
    """Verifies malformed LLM JSON output raises ValueError."""
    mock_choice = MagicMock()
    mock_choice.message.content = (
        '{"sender_name": "Acme", "invoice_amount": "not_a_num"}'
    )

    mock_response = MagicMock()
    mock_response.choices = [mock_choice]

    mock_client = AsyncMock()
    mock_client.chat.completions.create.return_value = mock_response

    llm_service = LLMService(client=mock_client, model="qwen2.5-coder:1.5b")
    with pytest.raises(ValueError, match="invalid JSON schema"):
        await llm_service.extract_invoice_data(
            email_text="Sample invoice email content."
        )


@pytest.mark.asyncio
async def test_extract_invoice_endpoint_success(client: AsyncClient) -> None:
    """Verifies authenticated POST /llm/extract-invoice returns HTTP 200 JSON."""
    reg_res = await client.post(
        "/register",
        json={
            "username": "invoice_user",
            "email": "invoice_user@example.com",
            "password": "password123",
        },
    )
    user_id = reg_res.json()["id"]
    token = create_access_token(subject=user_id)
    headers = {"Authorization": f"Bearer {token}"}

    mock_service = MagicMock(spec=LLMService)
    mock_service.extract_invoice_data = AsyncMock(
        return_value=schemas.ExtractedInvoiceData(
            sender_name="AWS Billing",
            invoice_amount=120.50,
            due_date="2026-12-20",
        )
    )

    app.dependency_overrides[get_llm_service] = lambda: mock_service
    try:
        response = await client.post(
            "/llm/extract-invoice",
            json={
                "email_text": (
                    "Dear customer, AWS Billing total is $120.50 due 2026-12-20."
                )
            },
            headers=headers,
        )
    finally:
        app.dependency_overrides.pop(get_llm_service, None)

    assert response.status_code == status.HTTP_200_OK
    data = response.json()
    assert data == {
        "sender_name": "AWS Billing",
        "invoice_amount": 120.5,
        "due_date": "2026-12-20",
    }


@pytest.mark.asyncio
async def test_extract_invoice_endpoint_invalid_llm_output(
    client: AsyncClient,
) -> None:
    """Verifies schema validation failure from LLM maps to HTTP 502 Bad Gateway."""
    reg_res = await client.post(
        "/register",
        json={
            "username": "invoice_err_user",
            "email": "invoice_err@example.com",
            "password": "password123",
        },
    )
    user_id = reg_res.json()["id"]
    token = create_access_token(subject=user_id)
    headers = {"Authorization": f"Bearer {token}"}

    mock_service = MagicMock(spec=LLMService)
    mock_service.extract_invoice_data = AsyncMock(
        side_effect=ValueError(
            "LLM returned invalid JSON schema for invoice extraction."
        )
    )

    app.dependency_overrides[get_llm_service] = lambda: mock_service
    try:
        response = await client.post(
            "/llm/extract-invoice",
            json={"email_text": "Malformed response trigger email text."},
            headers=headers,
        )
    finally:
        app.dependency_overrides.pop(get_llm_service, None)

    assert response.status_code == status.HTTP_502_BAD_GATEWAY


@pytest.mark.asyncio
async def test_analyze_product_review_success() -> None:
    """Verifies analyze_product_review normalizes sentiment and returns valid schema."""
    mock_choice = MagicMock()
    mock_choice.message.content = (
        '{"sentiment": "Positive ", '
        '"keywords": ["battery life", "display", "fast charging"], '
        '"summary": "Great battery life and bright display with fast charging."}'
    )

    mock_response = MagicMock()
    mock_response.choices = [mock_choice]

    mock_client = AsyncMock()
    mock_client.chat.completions.create.return_value = mock_response

    llm_service = LLMService(client=mock_client, model="qwen2.5-coder:1.5b")
    sample_review = (
        "Amazing phone! The battery life lasts two days and the display "
        "is super bright."
    )
    result = await llm_service.analyze_product_review(review_text=sample_review)

    assert isinstance(result, schemas.ReviewAnalysisResponse)
    assert result.sentiment == "positive"
    assert result.keywords == ["battery life", "display", "fast charging"]
    assert result.summary == "Great battery life and bright display with fast charging."
    mock_client.chat.completions.create.assert_awaited_once_with(
        model="qwen2.5-coder:1.5b",
        messages=[
            {"role": "system", "content": REVIEW_ANALYSIS_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"<review_text>\n{sample_review}\n</review_text>",
            },
        ],
        temperature=0.0,
        max_tokens=300,
        response_format={"type": "json_object"},
    )


@pytest.mark.asyncio
async def test_analyze_product_review_invalid_sentiment() -> None:
    """Verifies out-of-range sentiment literal raises ValueError."""
    mock_choice = MagicMock()
    mock_choice.message.content = (
        '{"sentiment": "mixed", "keywords": ["price"], "summary": "Okay product."}'
    )

    mock_response = MagicMock()
    mock_response.choices = [mock_choice]

    mock_client = AsyncMock()
    mock_client.chat.completions.create.return_value = mock_response

    llm_service = LLMService(client=mock_client, model="qwen2.5-coder:1.5b")
    with pytest.raises(ValueError, match="invalid JSON schema"):
        await llm_service.analyze_product_review(
            review_text="This product is okay for the price."
        )


@pytest.mark.asyncio
async def test_analyze_review_endpoint_success(client: AsyncClient) -> None:
    """Verifies authenticated POST /llm/analyze-review returns HTTP 200 JSON."""
    reg_res = await client.post(
        "/register",
        json={
            "username": "review_user",
            "email": "review_user@example.com",
            "password": "password123",
        },
    )
    user_id = reg_res.json()["id"]
    token = create_access_token(subject=user_id)
    headers = {"Authorization": f"Bearer {token}"}

    mock_service = MagicMock(spec=LLMService)
    mock_service.analyze_product_review = AsyncMock(
        return_value=schemas.ReviewAnalysisResponse(
            sentiment="negative",
            keywords=["delivery", "packaging"],
            summary="The package arrived damaged due to poor delivery handling.",
        )
    )

    app.dependency_overrides[get_llm_service] = lambda: mock_service
    try:
        response = await client.post(
            "/llm/analyze-review",
            json={
                "review_text": (
                    "Terrible delivery experience, the box was crushed upon arrival."
                )
            },
            headers=headers,
        )
    finally:
        app.dependency_overrides.pop(get_llm_service, None)

    assert response.status_code == status.HTTP_200_OK
    assert response.json() == {
        "sentiment": "negative",
        "keywords": ["delivery", "packaging"],
        "summary": "The package arrived damaged due to poor delivery handling.",
    }


@pytest.mark.asyncio
async def test_analyze_review_endpoint_invalid_output(client: AsyncClient) -> None:
    """Verifies schema validation failure from LLM maps to HTTP 502 Bad Gateway."""
    reg_res = await client.post(
        "/register",
        json={
            "username": "review_err_user",
            "email": "review_err@example.com",
            "password": "password123",
        },
    )
    user_id = reg_res.json()["id"]
    token = create_access_token(subject=user_id)
    headers = {"Authorization": f"Bearer {token}"}

    mock_service = MagicMock(spec=LLMService)
    mock_service.analyze_product_review = AsyncMock(
        side_effect=ValueError("LLM returned invalid JSON schema for review analysis.")
    )

    app.dependency_overrides[get_llm_service] = lambda: mock_service
    try:
        response = await client.post(
            "/llm/analyze-review",
            json={"review_text": "Trigger invalid schema output from LLM service."},
            headers=headers,
        )
    finally:
        app.dependency_overrides.pop(get_llm_service, None)

    assert response.status_code == status.HTTP_502_BAD_GATEWAY
