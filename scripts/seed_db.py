"""Seed script for initializing GreenGuard AI with one solar plant and three inverters."""

import logging
import sys
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

ROOT_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.database.init_db import init_db  # noqa: E402
from app.database.session import SessionLocal  # noqa: E402
from app.models.asset import Asset  # noqa: E402
from app.models.solar_plant import SolarPlant  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_PLANT = {
    "name": "SunPeak Solar Farm",
    "location": "Mojave Desert, CA",
    "capacity_mw": 50.0,
    "tariff_per_kwh": 0.12,
    "status": "active",
}

DEFAULT_INVERTERS = [
    {
        "asset_code": "INV-001",
        "name": "Central Inverter Unit 1",
        "asset_type": "solar_inverter",
        "manufacturer": "SMA Solar",
        "model": "Sunny Central 2500",
        "rated_power_kw": 2500.0,
        "status": "operational",
    },
    {
        "asset_code": "INV-002",
        "name": "Central Inverter Unit 2",
        "asset_type": "solar_inverter",
        "manufacturer": "SMA Solar",
        "model": "Sunny Central 2500",
        "rated_power_kw": 2500.0,
        "status": "operational",
    },
    {
        "asset_code": "INV-003",
        "name": "Central Inverter Unit 3",
        "asset_type": "solar_inverter",
        "manufacturer": "SMA Solar",
        "model": "Sunny Central 2500",
        "rated_power_kw": 2500.0,
        "status": "operational",
    },
]


def seed_database(db: Session) -> tuple[SolarPlant, list[Asset]]:
    """Idempotently seed one solar plant and inverters INV-001, INV-002, INV-003."""
    plant = db.scalar(select(SolarPlant).where(SolarPlant.name == DEFAULT_PLANT["name"]))
    if plant is None:
        plant = SolarPlant(**DEFAULT_PLANT)
        db.add(plant)
        db.flush()
        logger.info("Created solar plant '%s' (id=%s).", plant.name, plant.id)
    else:
        logger.info("Solar plant '%s' already exists (id=%s).", plant.name, plant.id)

    assets: list[Asset] = []
    for inverter_data in DEFAULT_INVERTERS:
        asset = db.scalar(
            select(Asset).where(Asset.asset_code == inverter_data["asset_code"])
        )
        if asset is None:
            asset = Asset(plant_id=plant.id, **inverter_data)
            db.add(asset)
            logger.info("Created inverter '%s'.", inverter_data["asset_code"])
        else:
            logger.info("Inverter '%s' already exists.", inverter_data["asset_code"])
        assets.append(asset)

    db.commit()
    db.refresh(plant)
    for asset in assets:
        db.refresh(asset)
    return plant, assets


def main() -> None:
    """Initialize tables and run database seeding."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    init_db()
    db = SessionLocal()
    try:
        plant, assets = seed_database(db)
        codes = ", ".join(asset.asset_code for asset in assets)
        logger.info("Seed complete for plant '%s' with assets: %s", plant.name, codes)
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


if __name__ == "__main__":
    main()
