from fastapi import APIRouter, Depends, HTTPException, Path, Query, status
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.repositories.asset_repository import AssetRepository
from app.schemas.asset import AssetCreate, AssetDetailRead, AssetRead, AssetStatus
from app.schemas.sensor_reading import SensorReadingRead

router = APIRouter()


@router.get("", response_model=list[AssetRead])
def list_assets(
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=100, ge=1, le=500),
    plant_id: int | None = Query(default=None, ge=1),
    asset_status: AssetStatus | None = Query(default=None, alias="status"),
    db: Session = Depends(get_db),
) -> list[AssetRead]:
    """List registered solar assets with optional filtering and pagination."""
    return AssetRepository.list_assets(
        db,
        skip=skip,
        limit=limit,
        plant_id=plant_id,
        status=asset_status,
    )


@router.post("", response_model=AssetRead, status_code=status.HTTP_201_CREATED)
def create_asset(
    payload: AssetCreate,
    db: Session = Depends(get_db),
) -> AssetRead:
    """Create a new solar asset linked to an existing solar plant."""
    plant = AssetRepository.get_plant_by_id(db, payload.plant_id)
    if plant is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Solar plant with id {payload.plant_id} not found.",
        )

    existing = AssetRepository.get_by_code(db, payload.asset_code)
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Asset with code '{payload.asset_code}' already exists.",
        )

    try:
        return AssetRepository.create(db, payload)
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Asset violates a database uniqueness or foreign key constraint.",
        ) from exc


@router.get("/{asset_id}", response_model=AssetDetailRead)
def get_asset_details(
    asset_id: int = Path(..., ge=1),
    db: Session = Depends(get_db),
) -> AssetDetailRead:
    """Retrieve details for a single solar asset."""
    asset = AssetRepository.get_by_id(db, asset_id)
    if asset is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Asset with id {asset_id} not found.",
        )
    return asset


@router.get("/{asset_id}/readings", response_model=list[SensorReadingRead])
def get_asset_readings(
    asset_id: int = Path(..., ge=1),
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=100, ge=1, le=1000),
    db: Session = Depends(get_db),
) -> list[SensorReadingRead]:
    """Retrieve sensor readings for a specific solar asset."""
    asset = AssetRepository.get_by_id(db, asset_id)
    if asset is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Asset with id {asset_id} not found.",
        )
    return AssetRepository.list_readings_for_asset(db, asset_id, skip=skip, limit=limit)
