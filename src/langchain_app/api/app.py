import os
import structlog
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from .routers.chat import router as chat_router
from .routers.rag import router as rag_router
from ..observability.middleware import RequestTracingMiddleware
from ..observability.logging import configure_logging


def create_app(log_format: str = "console") -> FastAPI:
    configure_logging(log_format=log_format)

    app = FastAPI(
        title="LangChain Production API",
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
    )

    app.add_middleware(RequestTracingMiddleware)
    app.include_router(chat_router, prefix="/api/v1")
    app.include_router(rag_router, prefix="/api/v1")

    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        structlog.get_logger().exception("unhandled_error", path=str(request.url))
        return JSONResponse(
            status_code=500,
            content={
                "error": "internal_server_error",
                "request_id": getattr(request.state, "request_id", "unknown"),
            },
        )

    @app.get("/health", tags=["health"])
    async def health():
        return {"status": "ok"}

    return app


# Entry point for: uv run uvicorn langchain_app.api.app:app --reload
app = create_app(log_format=os.getenv("LOG_FORMAT", "console"))
