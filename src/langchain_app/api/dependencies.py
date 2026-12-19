from fastapi import Header, HTTPException, Request
from ..core.config import get_tenant_config, TenantConfig


def get_request_id(request: Request) -> str:
    return request.state.request_id


def get_tenant(x_tenant_id: str = Header(..., alias="X-Tenant-ID")) -> TenantConfig:
    """Resolves tenant from X-Tenant-ID header. Raises 404 for unknown tenants."""
    try:
        return get_tenant_config(x_tenant_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Tenant '{x_tenant_id}' not found")
