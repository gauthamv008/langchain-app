from pydantic import BaseModel, SecretStr
from typing import Literal, Optional


class TenantConfig(BaseModel):
    tenant_id: str
    provider: Literal["ollama", "openai", "anthropic", "google"]
    model: str
    fallback_provider: Optional[Literal["ollama", "openai", "anthropic", "google"]] = None
    fallback_model: Optional[str] = None
    api_key: Optional[SecretStr] = None
    base_url: str = "http://localhost:11434"
    temperature: float = 0.7
    max_tokens: int = 2048
    # RAG settings
    embedding_model: str = "nomic-embed-text"
    chunk_size: int = 1000
    chunk_overlap: int = 200


# In production, replace this with a DB query
TENANT_REGISTRY: dict[str, TenantConfig] = {
    "tenant_a": TenantConfig(
        tenant_id="tenant_a",
        provider="ollama",
        model="mistral",
        fallback_provider="ollama",
        fallback_model="qwen3:8b",
    ),
    "tenant_b": TenantConfig(
        tenant_id="tenant_b",
        provider="ollama",
        model="qwen3:8b",
    ),
}


def get_tenant_config(tenant_id: str) -> TenantConfig:
    if tenant_id not in TENANT_REGISTRY:
        raise KeyError(f"Unknown tenant: {tenant_id}")
    return TENANT_REGISTRY[tenant_id]
