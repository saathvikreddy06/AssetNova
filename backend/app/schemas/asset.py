from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.solar_plant import SolarPlantRead

AssetStatus = Literal["operational", "degraded", "fault", "maintenance", "offline"]


class AssetBase(BaseModel):
    """Shared attributes for a solar asset."""

    plant_id: int = Field(..., ge=1)
    asset_code: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=150)
    asset_type: str = Field(default="solar_inverter", min_length=1, max_length=64)
    manufacturer: str | None = Field(default=None, max_length=100)
    model: str | None = Field(default=None, max_length=100)
    rated_power_kw: float = Field(..., gt=0)
    status: AssetStatus = "operational"
    installed_at: datetime | None = None

    @field_validator("asset_code", "name", "asset_type")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        """Trim surrounding whitespace and reject blank strings."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned


class AssetCreate(AssetBase):
    """Payload for creating a solar asset."""


class AssetRead(AssetBase):
    """Serialized representation of a solar asset."""

    id: int
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class AssetDetailRead(AssetRead):
    """Detailed asset representation including parent solar plant metadata."""

    plant: SolarPlantRead | None = None
