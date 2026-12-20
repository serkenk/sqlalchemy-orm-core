from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, EmailStr, Field

# --- POST SCHEMAS ---


class PostBase(BaseModel):
    title: str = Field(..., min_length=1, max_length=150)
    content: str = Field(..., min_length=1)


class PostCreate(PostBase):
    pass


class PostResponse(PostBase):
    id: int
    user_id: int
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


# --- USER SCHEMAS ---


class UserBase(BaseModel):
    username: str = Field(..., min_length=3, max_length=50)
    email: EmailStr


class UserCreate(UserBase):
    password: str = Field(..., min_length=8)


class UserResponse(UserBase):
    id: int
    is_active: bool
    organization_id: int | None = None
    created_at: datetime
    posts: list[PostResponse] = []

    model_config = ConfigDict(from_attributes=True)


# --- MULTI-TENANT ENTERPRISE SCHEMAS ---


class OrganizationCreate(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    slug: str = Field(..., min_length=2, max_length=120, pattern=r"^[a-z0-9-]+$")


class OrganizationResponse(OrganizationCreate):
    id: int
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


DocumentStatusType = Literal["PROCESSING", "READY", "FAILED"]


class DocumentRecordResponse(BaseModel):
    id: int
    organization_id: int
    uploaded_by: int | None
    filename: str
    content_type: str
    collection_name: str
    status: DocumentStatusType
    chunk_count: int
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


MessageRoleType = Literal["user", "assistant", "system"]


class MessageResponse(BaseModel):
    id: int
    conversation_id: int
    role: MessageRoleType
    content: str
    citations_json: str | None = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ConversationCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)


class ConversationResponse(BaseModel):
    id: int
    organization_id: int
    user_id: int
    title: str
    created_at: datetime
    messages: list[MessageResponse] = []

    model_config = ConfigDict(from_attributes=True)


# --- TOKEN SCHEMAS ---


class Token(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"


class TokenRefreshRequest(BaseModel):
    refresh_token: str


class TokenData(BaseModel):
    user_id: int | None = None


# --- RATE LIMITER SCHEMAS ---


class RateLimitResponse(BaseModel):
    detail: str
    retry_after_seconds: int


# --- LLM SCHEMAS ---


class LLMGenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    system_prompt: str = Field(
        default="You are a helpful AI backend assistant.",
        min_length=1,
        max_length=1000,
    )
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=500, ge=1, le=2048)


class LLMGenerateResponse(BaseModel):
    model: str
    response: str


class LLMSQLRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=3,
        max_length=500,
        description="Natural language query to translate into PostgreSQL SELECT.",
    )


class LLMSQLResponse(BaseModel):
    model: str
    sql: str


class EmailExtractRequest(BaseModel):
    email_text: str = Field(
        ...,
        min_length=10,
        max_length=3000,
        description="Raw email text containing invoice or payment details.",
    )


class ExtractedInvoiceData(BaseModel):
    sender_name: str = Field(
        ...,
        description="Name of the person or company sending the invoice.",
    )
    invoice_amount: float = Field(
        ...,
        ge=0.0,
        description="Total numeric amount to be paid, excluding currency symbol.",
    )
    due_date: str = Field(
        ...,
        description="Payment due date in YYYY-MM-DD format, or 'UNKNOWN' if missing.",
    )


class ReviewAnalysisRequest(BaseModel):
    review_text: str = Field(
        ...,
        min_length=10,
        max_length=4000,
        description="Customer product review text to analyze.",
    )


class ReviewAnalysisResponse(BaseModel):
    sentiment: Literal["positive", "neutral", "negative"] = Field(
        ...,
        description="Overall sentiment classification of the product review.",
    )
    keywords: list[str] = Field(
        ...,
        min_length=1,
        max_length=10,
        description="Key topics, features, or entities mentioned in the review.",
    )
    summary: str = Field(
        ...,
        min_length=5,
        max_length=500,
        description="Concise one-sentence summary of the review.",
    )


# --- VECTOR SEARCH SCHEMAS ---


class SemanticSearchResult(BaseModel):
    id: int | str | UUID
    score: float
    payload: dict[str, object]


# --- RAG DOCUMENT SCHEMAS ---


class ParsedDocumentPage(BaseModel):
    source: str
    page_number: int = Field(..., ge=1)
    content: str


class DocumentChunk(BaseModel):
    source: str
    page_number: int = Field(..., ge=1)
    chunk_index: int = Field(..., ge=0)
    content: str


# --- RAG PIPELINE SCHEMAS ---


class RAGIngestResponse(BaseModel):
    collection_name: str
    source: str
    chunks_indexed: int = Field(..., ge=0)


class RAGQueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    collection_name: str = Field(default="rag_documents", min_length=1, max_length=100)
    top_k: int = Field(default=3, ge=1, le=10)
    score_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    use_hybrid: bool = Field(default=True)
    use_reranker: bool = Field(default=True)
    use_hyde: bool = Field(default=False)
    conversation_id: int | None = Field(default=None, ge=1)


class RAGGroundedOutput(BaseModel):
    answer: str = Field(..., min_length=1)
    cited_indices: list[int] = Field(default_factory=list)


class RAGQueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[SemanticSearchResult]
    cited_sources: list[SemanticSearchResult] = Field(default_factory=list)


# --- RAG EVALUATION SCHEMAS ---


class RAGEvaluationResult(BaseModel):
    question: str = Field(..., min_length=1)
    answer: str = Field(..., min_length=1)
    faithfulness_score: float = Field(..., ge=0.0, le=1.0)
    relevance_score: float = Field(..., ge=0.0, le=1.0)
    reasoning: str = Field(..., min_length=1)


class RAGEvaluationReport(BaseModel):
    total_samples: int = Field(..., ge=0)
    avg_faithfulness: float = Field(..., ge=0.0, le=1.0)
    avg_relevance: float = Field(..., ge=0.0, le=1.0)
    results: list[RAGEvaluationResult] = Field(default_factory=list)
