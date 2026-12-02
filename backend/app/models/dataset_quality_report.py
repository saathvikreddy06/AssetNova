from datetime import datetime
from typing import Any

from sqlalchemy import JSON, DateTime, ForeignKey, Integer, String, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.session import Base


class DatasetQualityReport(Base):
    """Persisted data quality metrics and validation report for a DatasetImport."""

    __tablename__ = "dataset_quality_reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    dataset_import_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("dataset_imports.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
    )
    original_row_count: Mapped[int] = mapped_column(Integer, nullable=False)
    processed_row_count: Mapped[int] = mapped_column(Integer, nullable=False)
    duplicate_count: Mapped[int] = mapped_column(Integer, nullable=False)
    missing_value_percentages: Mapped[dict[str, float]] = mapped_column(JSON, nullable=False)
    invalid_value_count: Mapped[int] = mapped_column(Integer, nullable=False)
    unmatched_weather_records: Mapped[int] = mapped_column(Integer, nullable=False)
    plant_wise_record_count: Mapped[dict[str, int]] = mapped_column(JSON, nullable=False)
    inverter_wise_record_count: Mapped[dict[str, int]] = mapped_column(JSON, nullable=False)
    timestamp_min: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    timestamp_max: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    data_type_validation: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    processing_status: Mapped[str] = mapped_column(String(32), nullable=False)
    report_payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    dataset_import = relationship("DatasetImport", back_populates="quality_report")
