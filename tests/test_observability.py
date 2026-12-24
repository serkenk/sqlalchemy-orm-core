import json
import logging

import pytest
from httpx import AsyncClient

from services.observability import log_telemetry_event, trace_span


@pytest.mark.asyncio
async def test_request_telemetry_middleware_sets_and_propagates_headers(
    client: AsyncClient,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verifies X-Request-ID generation/propagation and X-Process-Time-Ms header."""
    with caplog.at_level(logging.INFO, logger="notes_rag.telemetry"):
        res_auto = await client.get("/users/?skip=0&limit=1")
        res_prop = await client.get(
            "/users/?skip=0&limit=1",
            headers={"X-Request-ID": "req-custom-123"},
        )

    assert "X-Request-ID" in res_auto.headers
    assert len(res_auto.headers["X-Request-ID"]) > 0
    assert float(res_auto.headers["X-Process-Time-Ms"]) >= 0.0

    assert res_prop.headers["X-Request-ID"] == "req-custom-123"
    assert float(res_prop.headers["X-Process-Time-Ms"]) >= 0.0

    events = [
        json.loads(record.getMessage())
        for record in caplog.records
        if record.name == "notes_rag.telemetry"
    ]
    assert any(
        e.get("event") == "http.request" and e.get("request_id") == "req-custom-123"
        for e in events
    )


@pytest.mark.asyncio
async def test_trace_span_logs_ok_and_error_outcomes(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verifies trace_span records latency, metadata, and error status in JSON."""
    with caplog.at_level(logging.INFO, logger="notes_rag.telemetry"):
        async with trace_span("rag.retrieve", organization_id=1) as span:
            span["source_count"] = 3

        with pytest.raises(RuntimeError, match="boom"):
            async with trace_span("rag.generate", organization_id=1):
                raise RuntimeError("boom")

        log_telemetry_event("rag.cache", cache_status="HIT", organization_id=1)

    events = [
        json.loads(record.getMessage())
        for record in caplog.records
        if record.name == "notes_rag.telemetry"
    ]

    ok_event = next(e for e in events if e.get("span") == "rag.retrieve")
    assert ok_event["status"] == "ok"
    assert ok_event["source_count"] == 3
    assert ok_event["duration_ms"] >= 0.0

    err_event = next(e for e in events if e.get("span") == "rag.generate")
    assert err_event["status"] == "error"
    assert err_event["error"] == "RuntimeError"
    assert err_event["duration_ms"] >= 0.0

    cache_event = next(e for e in events if e.get("event") == "rag.cache")
    assert cache_event["cache_status"] == "HIT"
