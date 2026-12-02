from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Schema for backend and database health responses."""

    status: str
    service: str
    database: str
