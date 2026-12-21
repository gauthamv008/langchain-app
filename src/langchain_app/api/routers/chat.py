import json
import structlog
from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from ..dependencies import get_tenant, get_request_id
from ...core.config import TenantConfig
from ...core.llm_factory import ainvoke_with_retry, ainvoke_with_history_and_rag, build_llm
from ...models.chat import ChatRequest, ChatResponse
from ...rag.retriever import get_rag_context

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


@router.post("/contextual", response_model=ChatResponse)
async def chat_contextual(
    body: ChatRequest,
    request: Request,
    tenant: TenantConfig = Depends(get_tenant),
    request_id: str = Depends(get_request_id),
):
    """
    Contextual chat with Redis history + RAG.

    Flow:
    1. Load last 10 messages from Redis for this user
    2. If use_rag=True, search vector store for relevant context
    3. Send: system prompt + RAG context + history + question to LLM
    4. Save question+answer to Redis + in-memory archive

    Use case: user asks about order-123 today, comes back tomorrow —
    RAG still finds order data even if Redis history expired.
    """
    # Step 2 — fetch RAG context if requested
    rag_context = ""
    if body.use_rag:
        collection = body.collection_name or tenant.tenant_id
        rag_context, _ = await get_rag_context(
            question=body.question,
            collection_name=collection,
            config=tenant,
        )

    # Steps 1, 3, 4 — history + LLM + save
    answer, tracker = await ainvoke_with_history_and_rag(
        config=tenant,
        question=body.question,
        user_id=body.user_id,
        request_id=request_id,
        rag_context=rag_context,
    )

    logger.info(
        "contextual_chat_complete",
        tenant=tenant.tenant_id,
        user_id=body.user_id,
        used_rag=body.use_rag,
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
