from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from app.models.asset import Asset
from app.models.sensor_reading import SensorReading
from app.models.solar_plant import SolarPlant
from app.schemas.asset import AssetCreate


class AssetRepository:
    """Data-access methods for SolarPlant, Asset, and SensorReading records."""

    @staticmethod
    def list_assets(
        db: Session,
        *,
        skip: int = 0,
        limit: int = 100,
        plant_id: int | None = None,
        status: str | None = None,
    ) -> list[Asset]:
        """Return paginated solar assets with optional plant and status filters."""
        stmt = select(Asset).order_by(Asset.id.asc()).offset(skip).limit(limit)
        if plant_id is not None:
            stmt = stmt.where(Asset.plant_id == plant_id)
        if status is not None:
            stmt = stmt.where(Asset.status == status)
        return list(db.scalars(stmt).all())

    @staticmethod
    def get_by_id(db: Session, asset_id: int) -> Asset | None:
        """Fetch an asset by primary key, including its parent solar plant."""
        stmt = (
            select(Asset)
            .options(joinedload(Asset.plant))
            .where(Asset.id == asset_id)
        )
        return db.scalar(stmt)

    @staticmethod
    def get_by_code(db: Session, asset_code: str) -> Asset | None:
        """Fetch an asset by its unique asset code."""
        stmt = select(Asset).where(Asset.asset_code == asset_code)
        return db.scalar(stmt)

    @staticmethod
    def get_plant_by_id(db: Session, plant_id: int) -> SolarPlant | None:
        """Fetch a solar plant by primary key."""
        stmt = select(SolarPlant).where(SolarPlant.id == plant_id)
        return db.scalar(stmt)

    @staticmethod
    def create(db: Session, payload: AssetCreate) -> Asset:
        """Persist a new solar asset record."""
        asset = Asset(**payload.model_dump())
        db.add(asset)
        db.commit()
        db.refresh(asset)
        return asset

    @staticmethod
    def list_readings_for_asset(
        db: Session,
        asset_id: int,
        *,
        skip: int = 0,
        limit: int = 100,
    ) -> list[SensorReading]:
        """Return sensor readings for an asset ordered from newest to oldest."""
        stmt = (
            select(SensorReading)
            .where(SensorReading.asset_id == asset_id)
            .order_by(SensorReading.recorded_at.desc(), SensorReading.id.desc())
            .offset(skip)
            .limit(limit)
        )
        return list(db.scalars(stmt).all())
