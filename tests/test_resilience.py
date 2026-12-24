import time
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from openai import APIConnectionError, APIStatusError

from services.llm_service import LLMService
from services.resilience import (
    CircuitBreaker,
    CircuitBreakerOpenError,
    CircuitState,
    is_retryable_llm_error,
)


def _make_connection_error() -> APIConnectionError:
    req = httpx.Request("POST", "http://localhost:11434/v1/chat/completions")
    return APIConnectionError(request=req)


def _make_status_error(status_code: int) -> APIStatusError:
    req = httpx.Request("POST", "http://localhost:11434/v1/chat/completions")
    resp = httpx.Response(status_code=status_code, request=req)
    return APIStatusError(
        message=f"Upstream HTTP {status_code}",
        response=resp,
        body=None,
    )


def test_is_retryable_llm_error_classification() -> None:
    """Verifies only transient LLM errors are marked retryable."""
    assert is_retryable_llm_error(_make_connection_error()) is True
    assert is_retryable_llm_error(_make_status_error(500)) is True
    assert is_retryable_llm_error(_make_status_error(503)) is True

    assert is_retryable_llm_error(_make_status_error(400)) is False
    assert is_retryable_llm_error(_make_status_error(401)) is False
    assert is_retryable_llm_error(ValueError("bad input")) is False


def test_circuit_breaker_lifecycle_transitions() -> None:
    """Verifies CLOSED -> OPEN -> HALF_OPEN -> CLOSED state transitions."""
    cb = CircuitBreaker(failure_threshold=2, recovery_timeout=0.05)
    assert cb.state == CircuitState.CLOSED

    cb.record_failure()
    assert cb.state == CircuitState.CLOSED

    cb.record_failure()
    assert cb.state == CircuitState.OPEN

    with pytest.raises(CircuitBreakerOpenError):
        cb.before_call()

    time.sleep(0.15)
    cb.before_call()
    assert cb.state == CircuitState.HALF_OPEN

    cb.record_success()
    assert cb.state == CircuitState.CLOSED
    assert cb.failure_count == 0


@pytest.mark.asyncio
async def test_llm_service_retries_transient_error_and_succeeds() -> None:
    """Verifies LLMService retries transient connection errors and recovers."""
    mock_choice = MagicMock()
    mock_choice.message.content = "Recovered response"
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]

    mock_client = AsyncMock()
    mock_client.chat.completions.create = AsyncMock(
        side_effect=[
            _make_connection_error(),
            _make_connection_error(),
            mock_response,
        ]
    )

    cb = CircuitBreaker(failure_threshold=3, recovery_timeout=10.0)
    service = LLMService(
        client=mock_client,
        circuit_breaker=cb,
        max_retries=3,
        retry_min_wait=0.01,
        retry_max_wait=0.02,
    )

    result = await service.generate_completion(prompt="Ping")
    assert result == "Recovered response"
    assert mock_client.chat.completions.create.await_count == 3
    assert cb.state == CircuitState.CLOSED
    assert cb.failure_count == 0


@pytest.mark.asyncio
async def test_llm_service_does_not_retry_non_retryable_error() -> None:
    """Verifies permanent 4xx errors fail immediately without retrying."""
    mock_client = AsyncMock()
    mock_client.chat.completions.create = AsyncMock(side_effect=_make_status_error(400))

    service = LLMService(
        client=mock_client,
        max_retries=3,
        retry_min_wait=0.01,
        retry_max_wait=0.02,
    )

    with pytest.raises(APIStatusError):
        await service.generate_completion(prompt="Bad request")

    assert mock_client.chat.completions.create.await_count == 1


@pytest.mark.asyncio
async def test_llm_service_fails_fast_when_circuit_is_open() -> None:
    """Verifies open circuit blocks outbound LLM calls immediately."""
    mock_client = AsyncMock()
    mock_client.chat.completions.create = AsyncMock(
        side_effect=_make_connection_error()
    )

    cb = CircuitBreaker(failure_threshold=1, recovery_timeout=60.0)
    service = LLMService(
        client=mock_client,
        circuit_breaker=cb,
        max_retries=1,
        retry_min_wait=0.01,
        retry_max_wait=0.02,
    )

    with pytest.raises(APIConnectionError):
        await service.generate_completion(prompt="First failure")

    assert cb.state == CircuitState.OPEN
    assert mock_client.chat.completions.create.await_count == 1

    with pytest.raises(CircuitBreakerOpenError):
        await service.generate_completion(prompt="Should fail fast")

    assert mock_client.chat.completions.create.await_count == 1
