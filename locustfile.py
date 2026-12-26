import os
import random

import httpx
from locust import HttpUser, between, events, task

# Replace with a valid test user that belongs to an Organization
TEST_USERNAME = "rag_tester"
TEST_PASSWORD = "password123"
COLLECTION_NAME = "rag_documents"

CACHE_HIT_QUESTIONS = [
    "What is the annual leave policy?",
    "How many days of annual leave do employees receive?",
    "Can you tell me about our annual vacation days?",
]

CACHE_MISS_QUESTIONS = [
    "What is the PostgreSQL WAL archiving interval?",
    "How long are full database backups retained?",
    "What are the core collaboration hours for engineers?",
]

SHARED_TOKEN: str | None = os.getenv("BENCHMARK_TOKEN")


@events.test_start.add_listener
def on_test_start(environment, **kwargs) -> None:
    """Acquires a single JWT token before spawning users to avoid /login 429s."""
    global SHARED_TOKEN
    if SHARED_TOKEN:
        return

    with httpx.Client(base_url=environment.host) as client:
        res = client.post(
            "/login",
            data={"username": TEST_USERNAME, "password": TEST_PASSWORD},
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        if res.status_code == 200:
            SHARED_TOKEN = res.json()["access_token"]
        else:
            print(
                f"[BENCHMARK SETUP ERROR] /login failed: {res.status_code} {res.text}"
            )


class RAGBenchmarkUser(HttpUser):
    """Simulates authenticated users querying the multi-tenant RAG endpoint."""

    wait_time = between(1.0, 3.0)

    @property
    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {SHARED_TOKEN}"} if SHARED_TOKEN else {}

    @task(3)
    def ask_cached_question(self) -> None:
        """Queries semantically similar prompts expected to hit Redis cache."""
        if not self.headers:
            return
        question = random.choice(CACHE_HIT_QUESTIONS)
        self.client.post(
            "/rag/ask",
            json={
                "question": question,
                "collection_name": COLLECTION_NAME,
                "top_k": 3,
                "score_threshold": 0.5,
            },
            headers=self.headers,
            name="/rag/ask [CACHE_HIT_POOL]",
        )

    @task(1)
    def ask_varied_question(self) -> None:
        """Queries distinct prompts that exercise full RAG retrieval + LLM."""
        if not self.headers:
            return
        question = random.choice(CACHE_MISS_QUESTIONS)
        self.client.post(
            "/rag/ask",
            json={
                "question": question,
                "collection_name": COLLECTION_NAME,
                "top_k": 3,
                "score_threshold": 0.5,
            },
            headers=self.headers,
            name="/rag/ask [CACHE_MISS_POOL]",
        )
