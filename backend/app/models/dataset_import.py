from datetime import datetime

from sqlalchemy import DateTime, Integer, String, Text, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.session import Base


class DatasetImport(Base):
    """Tracks metadata and idempotency identity for an external dataset ingestion run."""

    __tablename__ = "dataset_imports"
    __table_args__ = (
        UniqueConstraint("dataset_name", "dataset_version", name="uq_dataset_import_identity"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    dataset_name: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    dataset_version: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    source_directory: Mapped[str] = mapped_column(String(500), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending")
    original_row_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    raw_record_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    processed_row_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    duplicate_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    invalid_value_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    unmatched_weather_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)

    raw_records = relationship(
        "RawSensorRecord", back_populates="dataset_import", cascade="all, delete-orphan"
    )
    processed_records = relationship(
        "ProcessedSensorRecord", back_populates="dataset_import", cascade="all, delete-orphan"
    )
    quality_report = relationship(
        "DatasetQualityReport",
        back_populates="dataset_import",
        uselist=False,
        cascade="all, delete-orphan",
    )
