from pydantic import BaseModel, Field
from typing import Optional


class IngestRequest(BaseModel):
    content: str
    collection_name: Optional[str] = None  # defaults to tenant_id


class IngestResponse(BaseModel):
    request_id: str
    chunks_stored: int
    collection: str


class RAGQueryRequest(BaseModel):
    question: str
    collection_name: Optional[str] = None
    k: int = Field(default=4, ge=1, le=20)


class RAGQueryResponse(BaseModel):
    answer: str
    sources: list[str]
    request_id: str
