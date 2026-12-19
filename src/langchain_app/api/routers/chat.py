import json
import structlog
from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from ..dependencies import get_tenant, get_request_id
from ...core.config import TenantConfig
from ...core.llm_factory import ainvoke_with_retry, build_llm
from ...models.chat import ChatRequest, ChatResponse

router = APIRouter(prefix="/chat", tags=["chat"])
logger = structlog.get_logger()


@router.post("", response_model=ChatResponse)
async def chat(
    body: ChatRequest,
    request: Request,
    tenant: TenantConfig = Depends(get_tenant),
    request_id: str = Depends(get_request_id),
):
    """Async chat — returns full response with token usage."""
    answer, tracker = await ainvoke_with_retry(
        config=tenant,
        question=body.question,
        request_id=request_id,
    )
    logger.info(
        "chat_complete",
        tenant=tenant.tenant_id,
        input_tokens=tracker.input_tokens,
        output_tokens=tracker.output_tokens,
    )
    return ChatResponse(
        tenant_id=tenant.tenant_id,
        answer=answer,
        request_id=request_id,
        input_tokens=tracker.input_tokens,
        output_tokens=tracker.output_tokens,
        model=tenant.model,
        provider=tenant.provider,
    )


@router.post("/stream")
async def chat_stream(
    body: ChatRequest,
    tenant: TenantConfig = Depends(get_tenant),
    request_id: str = Depends(get_request_id),
):
    """
    Streaming chat via Server-Sent Events (SSE).
    Each token arrives as: data: {"chunk": "..."}\n\n
    Final message: data: {"done": true}\n\n
    """
    llm = build_llm(tenant)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant."),
        ("human", "{question}"),
    ])
    chain = prompt | llm | StrOutputParser()

    async def token_generator():
        async for chunk in chain.astream({"question": body.question}):
            yield f"data: {json.dumps({'chunk': chunk, 'request_id': request_id})}\n\n"
        yield f"data: {json.dumps({'done': True})}\n\n"

    return StreamingResponse(
        token_generator(),
        media_type="text/event-stream",
        headers={"X-Request-ID": request_id},
    )
