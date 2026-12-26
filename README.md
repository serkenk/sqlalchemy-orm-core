# Notes & Auth API + Multi-Tenant Enterprise RAG Engine

Asynchronous, production-grade **FastAPI** backend combining **PostgreSQL 17**, **Redis**, **Qdrant**, **FlashRank**, and **Ollama** to deliver a multi-tenant **Hybrid RAG** knowledge engine with semantic caching, SSE token streaming, resilience patterns, and structured observability.

---

## 1. Enterprise Problem Solved

Standard (Naive) RAG prototypes break down in production enterprise environments due to four core bottlenecks:

- **Cross-Tenant Data Leakage:** Vector searches without strict tenant metadata isolation risk exposing one organization's documents to another.
- **Exact Keyword Blindness & Hallucinations:** Pure dense vector search misses exact identifiers (e.g., `SKU-94821`, error codes), while ungrounded prompts allow LLMs to fabricate answers.
- **High Latency & Inference Cost:** Repeating LLM calls for semantically identical user questions wastes compute and degrades UX (20+ seconds on local hardware).
- **Blocking Ingestion & Fragile Upstreams:** Parsing large PDFs synchronously blocks the API event loop, and transient LLM errors crash unguarded requests.

This project addresses each issue through strict `organization_id` isolation across PostgreSQL, Redis, and Qdrant; two-stage **Dense + BM25 (RRF) + Cross-Encoder Reranking**; tenant-scoped **Redis Semantic Caching**; non-blocking **HTTP 202** background document ingestion; and **Circuit Breaker + Exponential Backoff** resilience.

---

## 2. System Architecture

### Query Lifecycle (`POST /rag/ask`)

```mermaid
flowchart TD
    Client["Client"] --> Middleware["Telemetry Middleware<br/>(X-Request-ID, Process Time)"]
    Middleware --> AuthRate["JWT Auth & Redis RateLimiter<br/>(organization_id check)"]
    AuthRate --> Embed["Ollama Embedding<br/>(nomic-embed-text)"]
    Embed --> Cache{"Redis Semantic Cache<br/>(Cosine >= 0.95?)"}

    Cache -- "HIT (~76 ms)" --> FastResp["Return Cached Answer"]
    FastResp --> Client

    Cache -- "MISS (~21.5 s)" --> HyDE{"HyDE Enabled?"}
    HyDE -- "Yes" --> HyDEGen["LLM Hypothetical Doc<br/>+ Re-Embed"]
    HyDE -- "No" --> DenseSearch
    HyDEGen --> DenseSearch

    subgraph RAG["RAG Pipeline (trace_span)"]
        DenseSearch["Qdrant Dense Search<br/>(filter: organization_id)"]
        DenseSearch --> EmptyCheck{"Any Chunks Found?"}
        EmptyCheck -- "No" --> ShortCircuit["Short-Circuit:<br/>NO_CONTEXT_ANSWER"]
        EmptyCheck -- "Yes" --> Hybrid["BM25 Sparse Search<br/>+ RRF Fusion"]
        Hybrid --> Rerank["FlashRank Reranker<br/>(Top-K Selection)"]
        Rerank --> LLM["Ollama LLM Generation<br/>(CircuitBreaker + Tenacity Retry)"]
    end

    ShortCircuit --> Client
    LLM --> CacheWrite["Write to Redis Semantic Cache<br/>(TTL: 3600s, max 100)"]
    CacheWrite --> Client
```

### Asynchronous Document Ingestion (`POST /rag/upload`)

```mermaid
flowchart TD
    Client["Client"] --> Upload["POST /rag/upload<br/>(Auth, RateLimiter, Extension Check)"]
    Upload --> CreateRec["PostgreSQL: Insert Document<br/>(status = PROCESSING)"]
    CreateRec --> Queue["FastAPI BackgroundTasks<br/>(process_document_background)"]
    CreateRec --> Resp202["Return HTTP 202 Accepted<br/>(Immediate Response)"]
    Resp202 --> Client

    subgraph BG["Background Worker (Isolated AsyncSession)"]
        Queue --> Parse["DocumentParserService<br/>(.pdf / .md / .txt)"]
        Parse --> Chunk["TextChunkerService<br/>(Recursive + Overlap)"]
        Chunk --> Embed["Ollama Embedding<br/>(nomic-embed-text)"]
        Embed --> Qdrant["Qdrant Upsert<br/>(organization_id INTEGER Index)"]
        Qdrant --> Result{"Success?"}
        Result -- "Yes" --> MarkReady["PostgreSQL: Update<br/>status = READY, chunk_count"]
        Result -- "No" --> MarkFailed["PostgreSQL: Update<br/>status = FAILED, error_message"]
    end

    Client -. "Poll Status" .-> Poll["GET /rag/documents/{id}<br/>(tenant-scoped check)"]
    Poll -. "Read" .-> MarkReady
```

---

## 3. Tech Stack & Engineering Trade-Offs

| Layer                  | Technology                                               | Why Chosen (Trade-Off)                                                                                                                                   |
| :--------------------- | :------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **API & Runtime**      | FastAPI, Uvicorn, Pydantic v2                            | Non-blocking ASGI concurrency, automatic OpenAPI docs, and strict request/response schema validation.                                                    |
| **Relational DB**      | PostgreSQL 17, SQLAlchemy 2.0 (asyncpg), Alembic         | ACID guarantees for multi-tenant `Organization`, `User`, `Document`, and `Conversation`/`Message` records.                                               |
| **Vector DB**          | Qdrant                                                   | Purpose-built HNSW indexing and fast `organization_id` INTEGER payload filtering.                                                                        |
| **Cache & Rate Limit** | Redis 7                                                  | Sub-millisecond fixed-window rate limiting (`INCR`/`EXPIRE`), Cache-Aside user profiles, and tenant-scoped semantic caching.                             |
| **Retrieval & Rerank** | Okapi BM25 + RRF + FlashRank (`ms-marco-MiniLM-L-12-v2`) | Combines exact lexical matching with dense semantics; local ONNX Cross-Encoder boosts precision via `asyncio.to_thread` without blocking the event loop. |
| **Local LLM**          | Ollama (`qwen2.5-coder:1.5b`, `nomic-embed-text`)        | Zero external API cost and full data privacy via OpenAI-compatible SDK endpoints (`AsyncOpenAI`).                                                        |
| **Resilience**         | `tenacity` + custom `CircuitBreaker`                     | Retries only transient upstream errors (429/5xx/timeouts) with exponential backoff and fails fast when `OPEN`.                                           |
| **Quality & CI/CD**    | pytest, pytest-cov, Ruff, Mypy, GitHub Actions           | Enforces static typing, formatting, and branch coverage (`fail_under = 70`).                                                                             |

---

## 4. Benchmark Results (Day 75 — Locust Load Testing)

Load testing was executed with `locustfile.py` simulating 50 concurrent users against the multi-tenant `/rag/ask` endpoint.

| Scenario                             | Latency / Behavior                                | Impact                                                                                 |
| :----------------------------------- | :------------------------------------------------ | :------------------------------------------------------------------------------------- |
| **`/rag/ask` Semantic Cache MISS**   | **21,502 ms**                                     | Full pipeline (Embedding + Qdrant Hybrid Search + FlashRank + local Ollama LLM).       |
| **`/rag/ask` Semantic Cache HIT**    | **76.25 ms**                                      | **~282x speedup** (**99.65% latency reduction**); bypasses Qdrant, FlashRank, and LLM. |
| **Redis `RateLimiter` (Burst Test)** | **1,195 / 1,205 blocked (HTTP 429)** in ~42–46 ms | Protects downstream LLM and database resources from burst traffic.                     |

---

## 5. Key API Endpoints

- **Auth:** `POST /register`, `POST /login`, `POST /refresh`
- **Users & Posts:** `GET /users/me`, `GET /users/`, `GET /users/{user_id}`, `POST /posts/`, `PUT /posts/{post_id}`, `DELETE /posts/{post_id}`
- **LLM Utilities:** `POST /llm/generate`, `POST /llm/sql`, `POST /llm/extract-invoice`, `POST /llm/analyze-review`
- **Multi-Tenant RAG:**
  - `POST /rag/upload` — Non-blocking `HTTP 202` document ingestion (`.pdf`, `.md`, `.txt`)
  - `GET /rag/documents/{document_id}` — Tenant-scoped status polling (`PROCESSING` / `READY` / `FAILED`)
  - `POST /rag/ask` — Hybrid RAG with Redis semantic caching and grounded citations
  - `POST /rag/ask/stream` — Server-Sent Events (SSE) token streaming with persistent conversation history

---

## 6. Quick Start

### Development Stack

1. Configure your `.env` file with `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB`, `DATABASE_URL`, `TEST_DATABASE_URL`, `REDIS_URL`, and `SECRET_KEY`.
2. Start all services:

   ```bash
   docker compose up --build -d
   ```

3. Pull the local Ollama models inside the container:

   ```bash
   docker exec -it notes_ollama ollama pull nomic-embed-text
   docker exec -it notes_ollama ollama pull qwen2.5-coder:1.5b
   ```

4. Run database migrations:

   ```bash
   alembic upgrade head
   ```

5. Open interactive API documentation at `http://localhost:8000/docs`.

### Production Stack

```bash
docker compose -f docker-compose.prod.yml up --build -d
```

The production stack isolates `db`, `redis`, `ollama`, and `qdrant` inside `backend_net`, exposes only `web:8000`, enables Redis AOF persistence, applies healthchecks across all 5 services, and runs Uvicorn with `--workers 2 --proxy-headers`.

---

## 7. Testing & Quality Checks

```bash
ruff check .
ruff format --check .
mypy .
pytest -v --cov=. --cov-report=term-missing
```

Current status: **102 passing tests**, **88.65% total coverage** (exceeding the 70% CI gate).
