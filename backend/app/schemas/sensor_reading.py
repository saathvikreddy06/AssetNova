from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class SensorReadingBase(BaseModel):
    """Shared telemetry attributes for a solar asset sensor reading."""

    asset_id: int = Field(..., ge=1)
    recorded_at: datetime | None = None
    dc_voltage: float = Field(..., ge=0)
    dc_current: float = Field(..., ge=0)
    ac_voltage: float = Field(..., ge=0)
    ac_current: float = Field(..., ge=0)
    power_output_kw: float = Field(..., ge=0)
    inverter_temp_c: float
    ambient_temp_c: float | None = None
    irradiance_wm2: float | None = Field(default=None, ge=0)
    efficiency_pct: float | None = Field(default=None, ge=0, le=100)
    frequency_hz: float | None = Field(default=None, ge=0)


class SensorReadingCreate(SensorReadingBase):
    """Payload for creating a sensor reading."""


class SensorReadingRead(SensorReadingBase):
    """Serialized representation of a sensor reading."""

    id: int
    recorded_at: datetime

    model_config = ConfigDict(from_attributes=True)
