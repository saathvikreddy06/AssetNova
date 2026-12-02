from datetime import datetime

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.session import Base


class ProcessedSensorRecord(Base):
    """Stores standardized, weather-integrated solar telemetry records for analytics/ML."""

    __tablename__ = "processed_sensor_records"
    __table_args__ = (
        UniqueConstraint(
            "dataset_import_id",
            "source_record_identity",
            name="uq_processed_record_identity",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    dataset_import_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("dataset_imports.id", ondelete="CASCADE"), nullable=False, index=True
    )
    source_record_identity: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )
    plant_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    inverter_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    dc_power: Mapped[float | None] = mapped_column(Float, nullable=True)
    ac_power: Mapped[float | None] = mapped_column(Float, nullable=True)
    daily_yield: Mapped[float | None] = mapped_column(Float, nullable=True)
    total_yield: Mapped[float | None] = mapped_column(Float, nullable=True)
    ambient_temperature: Mapped[float | None] = mapped_column(Float, nullable=True)
    module_temperature: Mapped[float | None] = mapped_column(Float, nullable=True)
    irradiation: Mapped[float | None] = mapped_column(Float, nullable=True)
    weather_timestamp: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    weather_time_diff_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    weather_matched: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    dataset_source: Mapped[str] = mapped_column(String(64), nullable=False, default="kaggle_solar")
    data_quality_flags: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    is_fault_labeled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    dataset_import = relationship("DatasetImport", back_populates="processed_records")
