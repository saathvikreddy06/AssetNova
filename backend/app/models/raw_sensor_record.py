from datetime import datetime
from typing import Any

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


class RawSensorRecord(Base):
    """Stores unmodified source CSV telemetry rows with lineage and raw payload."""

    __tablename__ = "raw_sensor_records"
    __table_args__ = (
        UniqueConstraint(
            "dataset_import_id",
            "record_type",
            "source_file",
            "source_row_number",
            name="uq_raw_record_source_identity",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    dataset_import_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("dataset_imports.id", ondelete="CASCADE"), nullable=False, index=True
    )
    record_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    source_file: Mapped[str] = mapped_column(String(255), nullable=False)
    source_row_number: Mapped[int] = mapped_column(Integer, nullable=False)
    source_record_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    raw_date_time: Mapped[str | None] = mapped_column(String(64), nullable=True)
    parsed_timestamp: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True, index=True
    )
    plant_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    source_key: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    dc_power: Mapped[float | None] = mapped_column(Float, nullable=True)
    ac_power: Mapped[float | None] = mapped_column(Float, nullable=True)
    daily_yield: Mapped[float | None] = mapped_column(Float, nullable=True)
    total_yield: Mapped[float | None] = mapped_column(Float, nullable=True)
    ambient_temperature: Mapped[float | None] = mapped_column(Float, nullable=True)
    module_temperature: Mapped[float | None] = mapped_column(Float, nullable=True)
    irradiation: Mapped[float | None] = mapped_column(Float, nullable=True)
    raw_payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    is_duplicate: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    dataset_import = relationship("DatasetImport", back_populates="raw_records")
