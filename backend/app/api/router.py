from fastapi import APIRouter

from app.api.routes import (
    assets,
    diagnostics,
    failures,
    financial_impact,
    health,
    maintenance,
    sensors,
    servicenow,
)

api_router = APIRouter()
api_router.include_router(health.router, tags=["health"])
api_router.include_router(assets.router, prefix="/assets", tags=["assets"])
api_router.include_router(sensors.router, prefix="/sensors", tags=["sensors"])
api_router.include_router(failures.router, prefix="/failures", tags=["failures"])
api_router.include_router(diagnostics.router, prefix="/diagnostics", tags=["diagnostics"])
api_router.include_router(
    financial_impact.router, prefix="/financial-impact", tags=["financial-impact"]
)
api_router.include_router(maintenance.router, prefix="/maintenance", tags=["maintenance"])
api_router.include_router(servicenow.router, prefix="/servicenow", tags=["servicenow"])
