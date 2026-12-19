from pydantic import BaseModel
from typing import Optional


class ChatRequest(BaseModel):
    question: str
    stream: bool = False


class ChatResponse(BaseModel):
    tenant_id: str
    answer: str
    request_id: str
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    model: str
    provider: str
