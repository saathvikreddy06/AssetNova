from datetime import datetime

from sqlalchemy import DateTime, Float, Integer, String, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.session import Base


class SolarPlant(Base):
    """Represents a solar power plant site containing renewable energy assets."""

    __tablename__ = "solar_plants"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    name: Mapped[str] = mapped_column(String(150), nullable=False, unique=True)
    location: Mapped[str] = mapped_column(String(255), nullable=False)
    capacity_mw: Mapped[float] = mapped_column(Float, nullable=False)
    tariff_per_kwh: Mapped[float] = mapped_column(Float, nullable=False, default=0.12)
    status: Mapped[str] = mapped_column(String(50), nullable=False, default="active")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    assets = relationship("Asset", back_populates="plant", cascade="all, delete-orphan")
