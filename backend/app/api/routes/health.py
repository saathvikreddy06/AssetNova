from fastapi import APIRouter, Depends, status
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from app.database.session import check_database_connection, get_db
from app.schemas.common import HealthResponse

router = APIRouter()


@router.get(
    "/health",
    response_model=HealthResponse,
    responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": HealthResponse}},
)
def health_check(db: Session = Depends(get_db)) -> HealthResponse | JSONResponse:
    """Verify backend service availability and PostgreSQL connectivity."""
    db_ok = check_database_connection(db)
    if not db_ok:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "degraded",
                "service": "greenguard-ai-backend",
                "database": "disconnected",
            },
        )
    return HealthResponse(
        status="ok",
        service="greenguard-ai-backend",
        database="connected",
    )
