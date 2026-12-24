import json
import logging
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

logger = logging.getLogger("notes_rag.telemetry")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


def log_telemetry_event(event: str, **fields: Any) -> None:
    """Emits a single-line structured JSON telemetry log entry."""
    payload: dict[str, Any] = {"event": event, **fields}
    logger.info(json.dumps(payload, ensure_ascii=False, default=str))


@asynccontextmanager
async def trace_span(
    span_name: str,
    **metadata: Any,
) -> AsyncGenerator[dict[str, Any], None]:
    """Measures async block latency in milliseconds and logs structured outcome."""
    start = time.perf_counter()
    span_data: dict[str, Any] = dict(metadata)
    status = "ok"
    try:
        yield span_data
    except Exception as exc:
        status = "error"
        span_data["error"] = type(exc).__name__
        raise
    finally:
        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        log_telemetry_event(
            event="rag.span",
            span=span_name,
            status=status,
            duration_ms=duration_ms,
            **span_data,
        )
