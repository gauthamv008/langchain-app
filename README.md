# LangChain Multi-Tenant LLM Demo

A demo REST API showing how to build a multi-tenant LLM application with LangChain and Ollama. Each tenant can use a different LLM model — the API layer stays identical.

## Setup

**Prerequisites:** [Ollama](https://ollama.com) installed with models pulled.

```bash
ollama pull mistral
ollama pull nomic-embed-text   # required for RAG
uv sync
ollama serve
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
| POST | `/api/v1/chat` | Async chat, returns full response + token counts |
| POST | `/api/v1/chat/stream` | Streaming chat via SSE |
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
| Multi-tenant | `X-Tenant-ID` header → per-tenant LLM + RAG config |

### Project Structure

```
src/langchain_app/
├── main.py                  # Learning examples (basic → advanced)
├── multi_tenant_llm.py      # Multi-tenant routing reference
├── models/                  # Pydantic request/response schemas
├── core/                    # LLM factory, retry, token tracking, tenant config
├── rag/                     # RAG ingest + retrieval pipeline
├── observability/           # Structured logging + request tracing middleware
└── api/                     # FastAPI app, routers, dependencies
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
