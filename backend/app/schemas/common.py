from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Schema for service health responses."""

    status: str
    service: str
