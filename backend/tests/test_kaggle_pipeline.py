import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.models.dataset_import import DatasetImport  # noqa: E402
from app.models.dataset_quality_report import DatasetQualityReport  # noqa: E402
from app.models.processed_sensor_record import ProcessedSensorRecord  # noqa: E402
from app.models.raw_sensor_record import RawSensorRecord  # noqa: E402
from app.models.sensor_reading import SensorReading  # noqa: E402
from ml.preprocessing.kaggle_solar_cleaner import (  # noqa: E402
    clean_generation_dataframe,
    clean_weather_dataframe,
    parse_datetime_series,
)
from ml.preprocessing.kaggle_solar_inspector import (  # noqa: E402
    DatasetValidationError,
    generate_inspection_report,
    load_kaggle_csvs,
)
from ml.preprocessing.kaggle_solar_integrator import (  # noqa: E402
    STANDARD_SCHEMA_COLUMNS,
    integrate_generation_and_weather,
)
from ml.preprocessing.kaggle_solar_pipeline import run_kaggle_solar_pipeline  # noqa: E402


def _write_sample_kaggle_csvs(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Plant 1 generation uses %d-%m-%Y %H:%M format (matching Kaggle dataset quirk)
    # Includes: 1 exact duplicate, 1 negative DC power, 1 missing AC power, 1 unmatched timestamp
    p1_gen = "\n".join(
        [
            "DATE_TIME,PLANT_ID,SOURCE_KEY,DC_POWER,AC_POWER,DAILY_YIELD,TOTAL_YIELD",
            "15-05-2020 06:00,4135001,INV_A,100.5,95.2,10.0,1000.0",
            "15-05-2020 06:00,4135001,INV_A,100.5,95.2,10.0,1000.0",  # exact duplicate
            "15-05-2020 06:15,4135001,INV_A,-5.0,0.0,10.0,1000.0",  # negative DC_POWER
            "15-05-2020 06:30,4135001,INV_B,250.0,,25.0,2000.0",  # missing AC_POWER (NULL)
            "15-05-2020 07:00,4135001,INV_A,300.0,285.0,40.0,1030.0",  # >5m away from weather
        ]
    )
    (raw_dir / "Plant_1_Generation_Data.csv").write_text(p1_gen, encoding="utf-8")

    # Plant 1 weather uses %Y-%m-%d %H:%M:%S format; note SOURCE_KEY differs from inverter SOURCE_KEY
    p1_weather = "\n".join(
        [
            "DATE_TIME,PLANT_ID,SOURCE_KEY,AMBIENT_TEMPERATURE,MODULE_TEMPERATURE,IRRADIATION",
            "2020-05-15 06:02:00,4135001,WEATHER_SENSOR_1,24.0,28.5,0.25",
            "2020-05-15 06:16:00,4135001,WEATHER_SENSOR_1,24.5,29.0,0.30",
            "2020-05-15 06:29:00,4135001,WEATHER_SENSOR_1,25.0,30.0,0.45",
        ]
    )
    (raw_dir / "Plant_1_Weather_Sensor_Data.csv").write_text(p1_weather, encoding="utf-8")

    p2_gen = "\n".join(
        [
            "DATE_TIME,PLANT_ID,SOURCE_KEY,DC_POWER,AC_POWER,DAILY_YIELD,TOTAL_YIELD",
            "2020-05-15 06:00:00,4136001,INV_C,400.0,380.0,50.0,5000.0",
            "2020-05-15 06:15:00,4136001,INV_C,420.0,400.0,60.0,5010.0",
        ]
    )
    (raw_dir / "Plant_2_Generation_Data.csv").write_text(p2_gen, encoding="utf-8")

    p2_weather = "\n".join(
        [
            "DATE_TIME,PLANT_ID,SOURCE_KEY,AMBIENT_TEMPERATURE,MODULE_TEMPERATURE,IRRADIATION",
            "2020-05-15 06:01:00,4136001,WEATHER_SENSOR_2,26.0,31.0,0.50",
            "2020-05-15 06:15:30,4136001,WEATHER_SENSOR_2,26.5,32.0,0.55",
        ]
    )
    (raw_dir / "Plant_2_Weather_Sensor_Data.csv").write_text(p2_weather, encoding="utf-8")


def test_csv_loading_and_inspection(tmp_path: Path) -> None:
    """Phase 1: Load all four CSVs and compute inspection counts & duplicates."""
    raw_dir = tmp_path / "raw"
    _write_sample_kaggle_csvs(raw_dir)

    loaded = load_kaggle_csvs(raw_dir)
    report = generate_inspection_report(loaded)

    assert report["total_original_rows"] == 12
    assert report["total_exact_duplicates"] == 1
    assert report["files"]["plant_1_generation"]["missing_counts"]["AC_POWER"] == 1


def test_column_validation_fails_on_missing_column(tmp_path: Path) -> None:
    """Phase 1: Missing required CSV columns must raise DatasetValidationError."""
    raw_dir = tmp_path / "raw"
    _write_sample_kaggle_csvs(raw_dir)
    # Remove TOTAL_YIELD from Plant 1 generation CSV
    (raw_dir / "Plant_1_Generation_Data.csv").write_text(
        "DATE_TIME,PLANT_ID,SOURCE_KEY,DC_POWER,AC_POWER,DAILY_YIELD\n"
        "15-05-2020 06:00,4135001,INV_A,10,9,1\n",
        encoding="utf-8",
    )

    with pytest.raises(DatasetValidationError, match="TOTAL_YIELD"):
        load_kaggle_csvs(raw_dir)


def test_timestamp_parsing_handles_mixed_formats_and_invalid() -> None:
    """Phase 2: Parse mixed Kaggle timestamp formats and flag unparseable strings as NaT."""
    series = pd.Series(["15-05-2020 06:00", "2020-05-15 06:15:00", "not-a-date"])
    parsed = parse_datetime_series(series)

    assert parsed.iloc[0].day == 15
    assert parsed.iloc[0].month == 5
    assert parsed.iloc[1].minute == 15
    assert pd.isna(parsed.iloc[2])


def test_duplicate_detection_missing_values_and_quality_flags(tmp_path: Path) -> None:
    """Phase 2: Duplicates removed from cleaned output, missing values kept as NaN, negatives flagged."""
    raw_dir = tmp_path / "raw"
    _write_sample_kaggle_csvs(raw_dir)
    loaded = load_kaggle_csvs(raw_dir)

    result = clean_generation_dataframe(loaded.plant_1_generation, "Plant_1_Generation_Data.csv")

    assert result.stats["original_rows"] == 5
    assert result.stats["duplicate_rows_removed"] == 1
    assert result.stats["retained_rows"] == 4
    assert len(result.raw_df) == 5
    assert int(result.raw_df["is_duplicate"].sum()) == 1

    # Row with negative DC_POWER is preserved with flag
    neg_row = result.cleaned_df.loc[result.cleaned_df["dc_power"] < 0].iloc[0]
    assert "NEGATIVE_DC_POWER" in neg_row["data_quality_flags"]

    # Missing AC_POWER must remain NaN (not blindly replaced with 0.0)
    missing_row = result.cleaned_df.loc[result.cleaned_df["inverter_id"] == "INV_B"].iloc[0]
    assert pd.isna(missing_row["ac_power"])
    assert "MISSING_AC_POWER" in missing_row["data_quality_flags"]


def test_weather_and_generation_integration_respects_tolerance_and_plant_id(tmp_path: Path) -> None:
    """Phase 3 & 4: Join on PLANT_ID + nearest timestamp within 5m without joining on SOURCE_KEY."""
    raw_dir = tmp_path / "raw"
    _write_sample_kaggle_csvs(raw_dir)
    loaded = load_kaggle_csvs(raw_dir)

    p1_g = clean_generation_dataframe(loaded.plant_1_generation, "Plant_1_Generation_Data.csv")
    p2_g = clean_generation_dataframe(loaded.plant_2_generation, "Plant_2_Generation_Data.csv")
    p1_w = clean_weather_dataframe(loaded.plant_1_weather, "Plant_1_Weather_Sensor_Data.csv")
    p2_w = clean_weather_dataframe(loaded.plant_2_weather, "Plant_2_Weather_Sensor_Data.csv")

    integration = integrate_generation_and_weather(
        [p1_g.cleaned_df, p2_g.cleaned_df],
        [p1_w.cleaned_df, p2_w.cleaned_df],
        tolerance_minutes=5.0,
    )

    df = integration.standardized_df
    for col in STANDARD_SCHEMA_COLUMNS:
        assert col in df.columns

    # 6 unique generation rows total: 5 matched within 5 min, 1 unmatched (07:00 vs 06:29 = 31 min)
    assert len(df) == 6
    assert integration.unmatched_generation_count == 1

    unmatched = df.loc[~df["weather_matched"]].iloc[0]
    assert pd.isna(unmatched["ambient_temperature"])
    assert pd.isna(unmatched["weather_timestamp"])
    assert "UNMATCHED_WEATHER" in unmatched["data_quality_flags"]

    matched_p1 = df.loc[(df["plant_id"] == "4135001") & (df["weather_matched"])].iloc[0]
    assert matched_p1["weather_time_diff_seconds"] == pytest.approx(-120.0)


def test_full_pipeline_db_storage_idempotency_quality_report_and_ml_prep(
    tmp_path: Path, db_session: Session
) -> None:
    """Phases 5-8: Export files, persist raw/processed/report idempotently, and prep ML splits."""
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    _write_sample_kaggle_csvs(raw_dir)

    first_summary = run_kaggle_solar_pipeline(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        tolerance_minutes=5.0,
        db=db_session,
        batch_size=3,
    )

    # Phase 6 exported files
    assert (processed_dir / "combined_generation_weather.csv").exists()
    assert (processed_dir / "cleaned_generation.csv").exists()
    assert (processed_dir / "cleaned_weather.csv").exists()
    assert (processed_dir / "preprocessing_summary.json").exists()

    # Phase 7 quality report checks
    qr = first_summary["quality_report"]
    assert qr["original_row_count"] == 12
    assert qr["processed_row_count"] == 6
    assert qr["duplicate_count"] == 1
    assert qr["unmatched_weather_records"] == 1
    assert qr["plant_wise_record_count"] == {"4135001": 4, "4136001": 2}
    assert qr["processing_status"] == "completed"

    # Phase 5 database storage checks
    assert first_summary["database_storage"]["skipped_idempotent"] is False
    assert first_summary["database_storage"]["raw_records_inserted"] == 12
    assert first_summary["database_storage"]["processed_records_inserted"] == 6

    # Missing AC_POWER persisted as SQL NULL (None) and existing SensorReading untouched
    null_ac = db_session.scalar(
        select(ProcessedSensorRecord).where(ProcessedSensorRecord.inverter_id == "INV_B")
    )
    assert null_ac is not None
    assert null_ac.ac_power is None
    assert null_ac.is_fault_labeled is False
    assert db_session.scalar(select(func.count()).select_from(SensorReading)) == 0
    assert db_session.scalar(select(func.count()).select_from(DatasetQualityReport)) == 1

    # Idempotent second run must not duplicate records
    second_summary = run_kaggle_solar_pipeline(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        tolerance_minutes=5.0,
        db=db_session,
        batch_size=3,
    )
    assert second_summary["database_storage"]["skipped_idempotent"] is True
    assert db_session.scalar(select(func.count()).select_from(DatasetImport)) == 1
    assert db_session.scalar(select(func.count()).select_from(RawSensorRecord)) == 12
    assert db_session.scalar(select(func.count()).select_from(ProcessedSensorRecord)) == 6

    # Phase 8 chronological ML split & scaler verification
    ml_dir = processed_dir / "ml_ready"
    assert (ml_dir / "scaler_pipeline.joblib").exists()
    train_df = pd.read_csv(ml_dir / "train.csv")
    val_df = pd.read_csv(ml_dir / "val.csv")
    test_df = pd.read_csv(ml_dir / "test.csv")

    assert len(train_df) + len(val_df) + len(test_df) == 6
    assert pd.to_datetime(train_df["timestamp"]).max() <= pd.to_datetime(val_df["timestamp"]).min()
    assert pd.to_datetime(val_df["timestamp"]).max() <= pd.to_datetime(test_df["timestamp"]).min()
    assert (train_df["label_status"] == "unlabeled_historical").all()
    assert (~train_df["is_fault_labeled"]).all()

    loaded_scaler = joblib.load(ml_dir / "scaler_pipeline.joblib")
    assert loaded_scaler is not None
