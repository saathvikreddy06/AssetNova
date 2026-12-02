from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class SolarPlantBase(BaseModel):
    """Shared attributes for a solar power plant."""

    name: str = Field(..., min_length=1, max_length=150)
    location: str = Field(..., min_length=1, max_length=255)
    capacity_mw: float = Field(..., gt=0)
    tariff_per_kwh: float = Field(default=0.12, gt=0)
    status: Literal["active", "inactive", "maintenance"] = "active"


class SolarPlantCreate(SolarPlantBase):
    """Payload for creating a solar power plant."""


class SolarPlantRead(SolarPlantBase):
    """Serialized representation of a solar power plant."""

    id: int
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)
