# LangChain Multi-Tenant LLM Demo

A demo REST API showing how to build a multi-tenant LLM application with LangChain and Ollama. Each tenant can use a different LLM model — the API layer stays identical.

## Setup

**Prerequisites:** [Ollama](https://ollama.com) installed with models pulled, and Docker for Redis.

```bash
ollama pull mistral
ollama pull nomic-embed-text   # required for RAG
uv sync
ollama serve

# Start Redis (required for conversation history)
docker run -d -p 6379:6379 redis
```

## REST API

### Start the server

```bash
uv run uvicorn langchain_app.api.app:app --reload
```

Swagger UI: http://localhost:8000/docs

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Health check |
| POST | `/api/v1/chat` | Simple async chat, returns full response + token counts |
| POST | `/api/v1/chat/stream` | Streaming chat via SSE |
| POST | `/api/v1/chat/contextual` | Chat with Redis history + RAG context |
| POST | `/api/v1/rag/ingest` | Ingest text into vector store |
| POST | `/api/v1/rag/query` | Query vector store with RAG |

All endpoints require the `X-Tenant-ID` header (`tenant_a` or `tenant_b`).

### Examples

**Health check**
```bash
curl http://localhost:8000/health
```

**Chat**
```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -H "X-Tenant-ID: tenant_a" \
  -d '{"question": "What is LangChain?"}'
```

**Streaming chat**
```bash
curl -X POST http://localhost:8000/api/v1/chat/stream \
  -H "Content-Type: application/json" \
  -H "X-Tenant-ID: tenant_a" \
  -d '{"question": "Tell me a short story"}'
```

**RAG — ingest**
```bash
curl -X POST http://localhost:8000/api/v1/rag/ingest \
  -H "Content-Type: application/json" \
  -H "X-Tenant-ID: tenant_a" \
  -d '{"content": "LangChain is a framework for building LLM-powered applications. It supports chains, agents, RAG, and multi-model routing."}'
```

**RAG — query**
```bash
curl -X POST http://localhost:8000/api/v1/rag/query \
  -H "Content-Type: application/json" \
  -H "X-Tenant-ID: tenant_a" \
  -d '{"question": "What does LangChain support?"}'
```

**Contextual chat with history + RAG (order-123 scenario)**
```bash
# Step 1 — ingest order data into vector store
curl -X POST http://localhost:8000/api/v1/rag/ingest \
  -H "Content-Type: application/json" \
  -H "X-Tenant-ID: tenant_a" \
  -d '{"content": "Order-123 placed on Dec 1. Delayed due to storm. New delivery date Dec 25."}'

# Step 2 — Day 1: ask about the order
curl -X POST http://localhost:8000/api/v1/chat/contextual \
  -H "Content-Type: application/json" \
  -H "X-Tenant-ID: tenant_a" \
  -d '{"question": "Why is order-123 delayed?", "user_id": "gowtham", "use_rag": true, "collection_name": "tenant_a"}'

# Step 3 — Day 2: come back and ask a follow-up
# Redis history may be gone, but RAG still finds order-123 data from Chroma
curl -X POST http://localhost:8000/api/v1/chat/contextual \
  -H "Content-Type: application/json" \
  -H "X-Tenant-ID: tenant_a" \
  -d '{"question": "When will it be delivered?", "user_id": "gowtham", "use_rag": true, "collection_name": "tenant_a"}'
```

### Production Features

| Feature | Implementation |
|---------|----------------|
| Async | `ainvoke` / `astream` throughout |
| Retry | tenacity: 3 attempts, exponential backoff on network errors |
| Fallback | `tenant_a` falls back from `mistral` → `qwen3:8b` on failure |
| Structured logging | structlog with `request_id` on every log line |
| Request tracing | `X-Request-ID` header on all responses |
| Token tracking | Input/output tokens per request via `BaseCallbackHandler` |
| RAG | Chroma vector store + `nomic-embed-text` embeddings |
| Conversation history | Redis (last 10 messages, 24h TTL) + in-memory archive |
| Multi-tenant | `X-Tenant-ID` header → per-tenant LLM + RAG config |

### Project Structure

```
src/langchain_app/
├── models/                  # Pydantic request/response schemas
├── core/
│   ├── config.py            # Tenant registry (provider, model, fallback)
│   ├── llm_factory.py       # Async LLM factory with retry + fallback + history
│   ├── history.py           # Redis short-term history + in-memory archive
│   ├── retry.py             # tenacity retry decorator
│   └── tokens.py            # Token tracking callback
├── rag/
│   ├── ingestor.py          # text → split → embed → Chroma
│   └── retriever.py         # Chroma retrieval + RAG chain
├── observability/           # Structured logging + request tracing middleware
└── api/
    ├── app.py               # FastAPI factory + middleware + error handler
    ├── dependencies.py      # Tenant resolution via X-Tenant-ID header
    └── routers/
        ├── chat.py          # /chat, /chat/stream, /chat/contextual
        └── rag.py           # /rag/ingest, /rag/query
```

### Environment Variables

```env
LOG_FORMAT=console   # or "json" for production
```

For cloud LLM providers, add keys to `.env`:
```env
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
GOOGLE_API_KEY=...
```
