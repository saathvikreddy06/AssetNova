from fastapi import APIRouter

router = APIRouter()


@router.get("/health")
def health_check() -> dict[str, str]:
    """Basic service health-check endpoint."""
    return {"status": "ok", "service": "greenguard-ai-backend"}
