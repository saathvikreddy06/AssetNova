"""Phase 5: Batch, idempotent PostgreSQL/SQLAlchemy storage for Kaggle Solar records."""

import hashlib
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import delete, insert, select
from sqlalchemy.orm import Session

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.models.dataset_import import DatasetImport  # noqa: E402
from app.models.dataset_quality_report import DatasetQualityReport  # noqa: E402
from app.models.processed_sensor_record import ProcessedSensorRecord  # noqa: E402
from app.models.raw_sensor_record import RawSensorRecord  # noqa: E402


def compute_dataset_version(
    file_paths: dict[str, Path],
    *,
    tolerance_minutes: float,
) -> str:
    """Compute a deterministic SHA-256 fingerprint across the four input CSV files."""
    hasher = hashlib.sha256()
    hasher.update(f"tolerance={tolerance_minutes};".encode("utf-8"))
    for key in sorted(file_paths.keys()):
        path = file_paths[key]
        hasher.update(f"{key}:{path.name};".encode("utf-8"))
        with path.open("rb") as f:
            while chunk := f.read(65536):
                hasher.update(chunk)
    return hasher.hexdigest()


def _none_if_na(value: Any) -> Any:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime()
    if hasattr(value, "item"):
        return value.item()
    return value


def _compute_processed_identity(row: dict[str, Any]) -> str:
    raw_key = (
        f"{row['plant_id']}|{row['inverter_id']}|{row['timestamp']}|"
        f"{row['source_file']}|{row['source_row_number']}"
    )
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def _batch_insert(db: Session, model: type, rows: list[dict[str, Any]], batch_size: int) -> int:
    if not rows:
        return 0
    total = 0
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        db.execute(insert(model), chunk)
        total += len(chunk)
    return total


def store_kaggle_dataset(
    db: Session,
    *,
    dataset_name: str,
    dataset_version: str,
    source_directory: str,
    raw_frames: list[pd.DataFrame],
    standardized_df: pd.DataFrame,
    quality_report: dict[str, Any],
    batch_size: int = 2000,
) -> dict[str, Any]:
    """Persist raw records, processed records, and quality report idempotently."""
    existing_import = db.scalar(
        select(DatasetImport).where(
            DatasetImport.dataset_name == dataset_name,
            DatasetImport.dataset_version == dataset_version,
        )
    )
    if existing_import is not None and existing_import.status == "completed":
        return {
            "dataset_import_id": existing_import.id,
            "skipped_idempotent": True,
            "raw_records_inserted": 0,
            "processed_records_inserted": 0,
            "status": existing_import.status,
        }

    if existing_import is not None:
        # Clean up any incomplete prior attempt for the same version before re-inserting.
        db.execute(delete(DatasetImport).where(DatasetImport.id == existing_import.id))
        db.flush()

    dataset_import = DatasetImport(
        dataset_name=dataset_name,
        dataset_version=dataset_version,
        source_directory=source_directory,
        status="processing",
        original_row_count=int(quality_report["original_row_count"]),
        raw_record_count=0,
        processed_row_count=0,
        duplicate_count=int(quality_report["duplicate_count"]),
        invalid_value_count=int(quality_report["invalid_value_count"]),
        unmatched_weather_count=int(quality_report["unmatched_weather_records"]),
    )
    db.add(dataset_import)
    db.flush()

    raw_combined = pd.concat(raw_frames, ignore_index=True)
    raw_dicts: list[dict[str, Any]] = []
    for row in raw_combined.to_dict(orient="records"):
        raw_dicts.append(
            {
                "dataset_import_id": dataset_import.id,
                "record_type": str(row["record_type"]),
                "source_file": str(row["source_file"]),
                "source_row_number": int(row["source_row_number"]),
                "source_record_hash": str(row["source_record_hash"]),
                "raw_date_time": _none_if_na(row.get("raw_date_time")),
                "parsed_timestamp": _none_if_na(row.get("parsed_timestamp")),
                "plant_id": _none_if_na(row.get("plant_id")),
                "source_key": _none_if_na(row.get("source_key")),
                "dc_power": _none_if_na(row.get("dc_power")),
                "ac_power": _none_if_na(row.get("ac_power")),
                "daily_yield": _none_if_na(row.get("daily_yield")),
                "total_yield": _none_if_na(row.get("total_yield")),
                "ambient_temperature": _none_if_na(row.get("ambient_temperature")),
                "module_temperature": _none_if_na(row.get("module_temperature")),
                "irradiation": _none_if_na(row.get("irradiation")),
                "raw_payload": row["raw_payload"],
                "is_duplicate": bool(row["is_duplicate"]),
            }
        )

    processed_dicts: list[dict[str, Any]] = []
    for row in standardized_df.to_dict(orient="records"):
        processed_dicts.append(
            {
                "dataset_import_id": dataset_import.id,
                "source_record_identity": _compute_processed_identity(row),
                "timestamp": _none_if_na(row["timestamp"]),
                "plant_id": str(row["plant_id"]),
                "inverter_id": str(row["inverter_id"]),
                "dc_power": _none_if_na(row.get("dc_power")),
                "ac_power": _none_if_na(row.get("ac_power")),
                "daily_yield": _none_if_na(row.get("daily_yield")),
                "total_yield": _none_if_na(row.get("total_yield")),
                "ambient_temperature": _none_if_na(row.get("ambient_temperature")),
                "module_temperature": _none_if_na(row.get("module_temperature")),
                "irradiation": _none_if_na(row.get("irradiation")),
                "weather_timestamp": _none_if_na(row.get("weather_timestamp")),
                "weather_time_diff_seconds": _none_if_na(row.get("weather_time_diff_seconds")),
                "weather_matched": bool(row.get("weather_matched", False)),
                "dataset_source": str(row.get("dataset_source", dataset_name)),
                "data_quality_flags": list(row.get("data_quality_flags") or []),
                "is_fault_labeled": False,
            }
        )

    raw_inserted = _batch_insert(db, RawSensorRecord, raw_dicts, batch_size)
    processed_inserted = _batch_insert(db, ProcessedSensorRecord, processed_dicts, batch_size)

    ts_range = quality_report.get("timestamp_range", {})
    ts_min = (
        datetime.fromisoformat(ts_range["min"]) if ts_range.get("min") else None
    )
    ts_max = (
        datetime.fromisoformat(ts_range["max"]) if ts_range.get("max") else None
    )

    report_row = DatasetQualityReport(
        dataset_import_id=dataset_import.id,
        original_row_count=int(quality_report["original_row_count"]),
        processed_row_count=int(quality_report["processed_row_count"]),
        duplicate_count=int(quality_report["duplicate_count"]),
        missing_value_percentages=quality_report["missing_value_percentages"],
        invalid_value_count=int(quality_report["invalid_value_count"]),
        unmatched_weather_records=int(quality_report["unmatched_weather_records"]),
        plant_wise_record_count=quality_report["plant_wise_record_count"],
        inverter_wise_record_count=quality_report["inverter_wise_record_count"],
        timestamp_min=ts_min,
        timestamp_max=ts_max,
        data_type_validation=quality_report["data_type_validation"],
        processing_status=str(quality_report["processing_status"]),
        report_payload=quality_report,
    )
    db.add(report_row)

    dataset_import.raw_record_count = raw_inserted
    dataset_import.processed_row_count = processed_inserted
    dataset_import.status = "completed"
    dataset_import.completed_at = datetime.now(timezone.utc)

    db.commit()
    return {
        "dataset_import_id": dataset_import.id,
        "skipped_idempotent": False,
        "raw_records_inserted": raw_inserted,
        "processed_records_inserted": processed_inserted,
        "status": dataset_import.status,
    }
