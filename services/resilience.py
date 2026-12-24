import time
from enum import StrEnum

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    RateLimitError,
)


class CircuitState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreakerOpenError(RuntimeError):
    """Raised when a call is blocked because the circuit breaker is open."""


def is_retryable_llm_error(exc: BaseException) -> bool:
    """Returns True only for transient LLM provider errors worth retrying."""
    if isinstance(exc, (APIConnectionError, APITimeoutError, RateLimitError)):
        return True
    if isinstance(exc, APIStatusError) and exc.status_code >= 500:
        return True
    return False


class CircuitBreaker:
    """Simple in-memory Circuit Breaker (CLOSED -> OPEN -> HALF_OPEN)."""

    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
    ) -> None:
        if failure_threshold <= 0:
            raise ValueError("failure_threshold must be greater than 0.")
        if recovery_timeout <= 0:
            raise ValueError("recovery_timeout must be greater than 0.")

        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.state: CircuitState = CircuitState.CLOSED
        self.failure_count: int = 0
        self._opened_at: float | None = None

    def before_call(self) -> None:
        """Checks whether an outbound call is currently allowed."""
        if self.state == CircuitState.OPEN:
            assert self._opened_at is not None
            elapsed = time.monotonic() - self._opened_at
            if elapsed >= self.recovery_timeout:
                self.state = CircuitState.HALF_OPEN
            else:
                raise CircuitBreakerOpenError(
                    "LLM circuit breaker is OPEN. Failing fast."
                )

    def record_success(self) -> None:
        """Resets failure counters and closes the circuit."""
        self.failure_count = 0
        self._opened_at = None
        self.state = CircuitState.CLOSED

    def record_failure(self) -> None:
        """Increments failure count and opens the circuit once threshold is hit."""
        self.failure_count += 1
        if (
            self.state == CircuitState.HALF_OPEN
            or self.failure_count >= self.failure_threshold
        ):
            self.state = CircuitState.OPEN
            self._opened_at = time.monotonic()
