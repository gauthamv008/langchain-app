from fastapi import APIRouter, Depends, Request
from ..dependencies import get_tenant, get_request_id
from ...core.config import TenantConfig
from ...rag.ingestor import ingest_text
from ...rag.retriever import aquery_rag
from ...models.rag import IngestRequest, IngestResponse, RAGQueryRequest, RAGQueryResponse

router = APIRouter(prefix="/rag", tags=["rag"])


@router.post("/ingest", response_model=IngestResponse)
async def ingest(
    body: IngestRequest,
    request: Request,
    tenant: TenantConfig = Depends(get_tenant),
    request_id: str = Depends(get_request_id),
):
    """Ingest text into the tenant's vector store."""
    collection = body.collection_name or tenant.tenant_id
    result = await ingest_text(text=body.content, collection_name=collection, config=tenant)
    return IngestResponse(request_id=request_id, **result)


@router.post("/query", response_model=RAGQueryResponse)
async def rag_query(
    body: RAGQueryRequest,
    request: Request,
    tenant: TenantConfig = Depends(get_tenant),
    request_id: str = Depends(get_request_id),
):
    """Query the tenant's vector store with a question."""
    collection = body.collection_name or tenant.tenant_id
    result = await aquery_rag(
        question=body.question,
        collection_name=collection,
        config=tenant,
        k=body.k,
    )
    return RAGQueryResponse(
        answer=result["answer"],
        sources=result["sources"],
        request_id=request_id,
    )
