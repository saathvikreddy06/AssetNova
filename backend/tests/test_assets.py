import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.asset import Asset
from app.models.sensor_reading import SensorReading
from app.models.solar_plant import SolarPlant

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.seed_db import seed_database  # noqa: E402


def _create_sample_plant(db_session: Session) -> SolarPlant:
    plant = SolarPlant(
        name="Test Solar Plant",
        location="Phoenix, AZ",
        capacity_mw=25.0,
        tariff_per_kwh=0.11,
        status="active",
    )
    db_session.add(plant)
    db_session.commit()
    db_session.refresh(plant)
    return plant


def test_list_assets_empty(client: TestClient) -> None:
    """Listing assets on an empty database returns an empty list."""
    response = client.get("/api/v1/assets")
    assert response.status_code == 200
    assert response.json() == []


def test_create_and_list_assets(client: TestClient, db_session: Session) -> None:
    """Creating an asset persists it and returns it when listing assets."""
    plant = _create_sample_plant(db_session)

    payload = {
        "plant_id": plant.id,
        "asset_code": "INV-101",
        "name": "Inverter 101",
        "asset_type": "solar_inverter",
        "manufacturer": "SMA",
        "model": "SC-2500",
        "rated_power_kw": 2500.0,
        "status": "operational",
    }
    create_response = client.post("/api/v1/assets", json=payload)
    assert create_response.status_code == 201
    created = create_response.json()
    assert created["asset_code"] == "INV-101"
    assert created["plant_id"] == plant.id

    list_response = client.get("/api/v1/assets")
    assert list_response.status_code == 200
    items = list_response.json()
    assert len(items) == 1
    assert items[0]["id"] == created["id"]


def test_create_asset_missing_plant_returns_404(client: TestClient) -> None:
    """Creating an asset for a non-existent plant returns 404."""
    response = client.post(
        "/api/v1/assets",
        json={
            "plant_id": 999,
            "asset_code": "INV-404",
            "name": "Missing Plant Inverter",
            "rated_power_kw": 1000.0,
        },
    )
    assert response.status_code == 404


def test_create_asset_duplicate_code_returns_409(
    client: TestClient, db_session: Session
) -> None:
    """Creating two assets with the same asset_code returns 409 Conflict."""
    plant = _create_sample_plant(db_session)
    payload = {
        "plant_id": plant.id,
        "asset_code": "INV-DUP",
        "name": "Duplicate Inverter",
        "rated_power_kw": 1500.0,
    }
    first = client.post("/api/v1/assets", json=payload)
    assert first.status_code == 201

    second = client.post("/api/v1/assets", json=payload)
    assert second.status_code == 409


def test_create_asset_invalid_payload_returns_422(client: TestClient) -> None:
    """Invalid field values are rejected with 422 Unprocessable Entity."""
    response = client.post(
        "/api/v1/assets",
        json={
            "plant_id": 1,
            "asset_code": "   ",
            "name": "Invalid Inverter",
            "rated_power_kw": -10,
        },
    )
    assert response.status_code == 422


def test_get_asset_details_and_not_found(client: TestClient, db_session: Session) -> None:
    """GET /assets/{asset_id} returns asset with plant details or 404 when absent."""
    plant = _create_sample_plant(db_session)
    asset = Asset(
        plant_id=plant.id,
        asset_code="INV-200",
        name="Inverter 200",
        rated_power_kw=2000.0,
    )
    db_session.add(asset)
    db_session.commit()
    db_session.refresh(asset)

    found = client.get(f"/api/v1/assets/{asset.id}")
    assert found.status_code == 200
    body = found.json()
    assert body["asset_code"] == "INV-200"
    assert body["plant"]["name"] == "Test Solar Plant"

    missing = client.get("/api/v1/assets/9999")
    assert missing.status_code == 404


def test_get_asset_readings_and_not_found(client: TestClient, db_session: Session) -> None:
    """GET /assets/{asset_id}/readings returns readings ordered newest-first or 404."""
    plant = _create_sample_plant(db_session)
    asset = Asset(
        plant_id=plant.id,
        asset_code="INV-300",
        name="Inverter 300",
        rated_power_kw=2200.0,
    )
    db_session.add(asset)
    db_session.commit()
    db_session.refresh(asset)

    now = datetime.now(timezone.utc)
    older = SensorReading(
        asset_id=asset.id,
        recorded_at=now - timedelta(minutes=10),
        dc_voltage=720.0,
        dc_current=180.0,
        ac_voltage=400.0,
        ac_current=150.0,
        power_output_kw=120.0,
        inverter_temp_c=45.0,
    )
    newer = SensorReading(
        asset_id=asset.id,
        recorded_at=now,
        dc_voltage=735.0,
        dc_current=190.0,
        ac_voltage=402.0,
        ac_current=155.0,
        power_output_kw=130.0,
        inverter_temp_c=46.5,
    )
    db_session.add_all([older, newer])
    db_session.commit()

    response = client.get(f"/api/v1/assets/{asset.id}/readings")
    assert response.status_code == 200
    readings = response.json()
    assert len(readings) == 2
    assert readings[0]["power_output_kw"] == 130.0
    assert readings[1]["power_output_kw"] == 120.0

    missing = client.get("/api/v1/assets/9999/readings")
    assert missing.status_code == 404


def test_seed_database_idempotent(db_session: Session) -> None:
    """Seed helper creates 1 plant and INV-001..INV-003 without duplicating on re-run."""
    plant_1, assets_1 = seed_database(db_session)
    assert plant_1.name == "SunPeak Solar Farm"
    assert [a.asset_code for a in assets_1] == ["INV-001", "INV-002", "INV-003"]

    plant_2, assets_2 = seed_database(db_session)
    assert plant_2.id == plant_1.id
    assert [a.id for a in assets_2] == [a.id for a in assets_1]

    all_plants = db_session.scalars(select(SolarPlant)).all()
    all_assets = db_session.scalars(select(Asset)).all()
    assert len(all_plants) == 1
    assert len(all_assets) == 3
