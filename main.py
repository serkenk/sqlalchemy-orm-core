import time
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from uuid import uuid4

import redis.asyncio as aioredis
from fastapi import FastAPI, Request, Response

import database
from config import settings
from database import engine
from routers import auth, llm, posts, rag, users
from services.observability import log_telemetry_event


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Redis bağlantısını database katmanı üzerinden başlatıyoruz
    database.redis_client = aioredis.from_url(
        settings.REDIS_URL,
        encoding="utf-8",
        decode_responses=True,
    )
    yield
    # Uygulama kapanırken kaynakları temizliyoruz
    await engine.dispose()
    if database.redis_client:
        await database.redis_client.aclose()


app = FastAPI(
    title="SQLAlchemy 2.0 & FastAPI Auth API",
    lifespan=lifespan,
)


@app.middleware("http")
async def request_telemetry_middleware(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    """Attaches X-Request-ID and X-Process-Time-Ms headers and logs JSON telemetry."""
    request_id = request.headers.get("X-Request-ID") or str(uuid4())
    start = time.perf_counter()
    response = await call_next(request)
    duration_ms = round((time.perf_counter() - start) * 1000, 2)

    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = str(duration_ms)

    log_telemetry_event(
        event="http.request",
        request_id=request_id,
        method=request.method,
        path=request.url.path,
        status_code=response.status_code,
        duration_ms=duration_ms,
    )
    return response


app.include_router(auth.router)
app.include_router(users.router)
app.include_router(posts.router)
app.include_router(llm.router)
app.include_router(rag.router)
