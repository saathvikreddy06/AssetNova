from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class AnomalyEventBase(BaseModel):
    """Shared attributes for a detected equipment anomaly event."""

    asset_id: int = Field(..., ge=1)
    sensor_reading_id: int | None = Field(default=None, ge=1)
    severity: Literal["low", "medium", "high", "critical"]
    anomaly_type: str = Field(..., min_length=1, max_length=100)
    anomaly_score: float | None = Field(default=None, ge=0, le=1)
    description: str | None = None
    status: Literal["open", "acknowledged", "resolved"] = "open"
    resolved_at: datetime | None = None


class AnomalyEventCreate(AnomalyEventBase):
    """Payload for creating an anomaly event."""


class AnomalyEventRead(AnomalyEventBase):
    """Serialized representation of an anomaly event."""

    id: int
    detected_at: datetime

    model_config = ConfigDict(from_attributes=True)
