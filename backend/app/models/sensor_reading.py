from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, Integer, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.session import Base


class SensorReading(Base):
    """Represents a timestamped telemetry reading from a solar asset."""

    __tablename__ = "sensor_readings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    asset_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("assets.id", ondelete="CASCADE"), nullable=False, index=True
    )
    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False, index=True
    )
    dc_voltage: Mapped[float] = mapped_column(Float, nullable=False)
    dc_current: Mapped[float] = mapped_column(Float, nullable=False)
    ac_voltage: Mapped[float] = mapped_column(Float, nullable=False)
    ac_current: Mapped[float] = mapped_column(Float, nullable=False)
    power_output_kw: Mapped[float] = mapped_column(Float, nullable=False)
    inverter_temp_c: Mapped[float] = mapped_column(Float, nullable=False)
    ambient_temp_c: Mapped[float | None] = mapped_column(Float, nullable=True)
    irradiance_wm2: Mapped[float | None] = mapped_column(Float, nullable=True)
    efficiency_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    frequency_hz: Mapped[float | None] = mapped_column(Float, nullable=True)

    asset = relationship("Asset", back_populates="sensor_readings")
    anomaly_events = relationship("AnomalyEvent", back_populates="sensor_reading")
