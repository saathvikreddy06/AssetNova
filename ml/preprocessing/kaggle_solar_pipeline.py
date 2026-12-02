"""End-to-end orchestrator for Kaggle Solar inspection, cleaning, integration, export, DB storage, and ML prep."""

import json
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from ml.preprocessing.kaggle_solar_cleaner import (
    clean_generation_dataframe,
    clean_weather_dataframe,
)
from ml.preprocessing.kaggle_solar_inspector import (
    EXPECTED_FILES,
    generate_inspection_report,
    load_kaggle_csvs,
)
from ml.preprocessing.kaggle_solar_integrator import integrate_generation_and_weather
from ml.preprocessing.kaggle_solar_ml_prep import prepare_ml_datasets
from ml.preprocessing.kaggle_solar_quality import build_data_quality_report
from ml.preprocessing.kaggle_solar_storage import (
    compute_dataset_version,
    store_kaggle_dataset,
)

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_RAW_DIR = ROOT_DIR / "ml" / "datasets" / "raw" / "kaggle_solar"
DEFAULT_PROCESSED_DIR = ROOT_DIR / "ml" / "datasets" / "processed" / "kaggle_solar"


def run_kaggle_solar_pipeline(
    *,
    raw_dir: Path = DEFAULT_RAW_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    tolerance_minutes: float = 5.0,
    db: Session | None = None,
    batch_size: int = 2000,
    prepare_ml: bool = True,
) -> dict[str, Any]:
    """Execute Phases 1-8 for the Kaggle Solar Power Generation dataset."""
    # Phase 1: Load and inspect all four CSVs
    loaded = load_kaggle_csvs(raw_dir)
    inspection_report = generate_inspection_report(loaded)

    # Phase 2: Clean without mutating originals or fabricating missing data
    p1_gen = clean_generation_dataframe(
        loaded.plant_1_generation, EXPECTED_FILES["plant_1_generation"][0]
    )
    p2_gen = clean_generation_dataframe(
        loaded.plant_2_generation, EXPECTED_FILES["plant_2_generation"][0]
    )
    p1_weather = clean_weather_dataframe(
        loaded.plant_1_weather, EXPECTED_FILES["plant_1_weather"][0]
    )
    p2_weather = clean_weather_dataframe(
        loaded.plant_2_weather, EXPECTED_FILES["plant_2_weather"][0]
    )

    cleaning_stats = [p1_gen.stats, p2_gen.stats, p1_weather.stats, p2_weather.stats]

    # Phase 3 & 4: Integrate Plant 1 & 2 generation with nearest weather within tolerance
    integration = integrate_generation_and_weather(
        [p1_gen.cleaned_df, p2_gen.cleaned_df],
        [p1_weather.cleaned_df, p2_weather.cleaned_df],
        tolerance_minutes=tolerance_minutes,
        dataset_source="kaggle_solar",
    )

    # Phase 7: Generate Data Quality Report
    quality_report = build_data_quality_report(
        inspection_report=inspection_report,
        cleaning_stats=cleaning_stats,
        integration_stats=integration.integration_stats,
        standardized_df=integration.standardized_df,
        processing_status="completed",
    )

    # Phase 6: Export processed CSVs and summary JSON
    processed_dir.mkdir(parents=True, exist_ok=True)
    combined_csv_path = processed_dir / "combined_generation_weather.csv"
    cleaned_gen_csv_path = processed_dir / "cleaned_generation.csv"
    cleaned_weather_csv_path = processed_dir / "cleaned_weather.csv"
    summary_json_path = processed_dir / "preprocessing_summary.json"

    export_combined = integration.standardized_df.copy()
    export_combined["data_quality_flags"] = export_combined["data_quality_flags"].apply(json.dumps)
    export_combined.to_csv(combined_csv_path, index=False)

    export_gen = integration.combined_generation.drop(columns=["raw_payload"]).copy()
    export_gen["data_quality_flags"] = export_gen["data_quality_flags"].apply(json.dumps)
    export_gen.to_csv(cleaned_gen_csv_path, index=False)

    export_weather = integration.combined_weather.drop(columns=["raw_payload"]).copy()
    export_weather["data_quality_flags"] = export_weather["data_quality_flags"].apply(json.dumps)
    export_weather.to_csv(cleaned_weather_csv_path, index=False)

    # Phase 8: Chronological ML split and train-only scaler fitting
    ml_metadata: dict[str, Any] | None = None
    if prepare_ml and not integration.standardized_df.empty:
        ml_metadata = prepare_ml_datasets(
            integration.standardized_df,
            processed_dir / "ml_ready",
        )

    # Phase 5: Idempotent batch persistence in PostgreSQL/SQLAlchemy
    db_result: dict[str, Any] | None = None
    if db is not None:
        dataset_version = compute_dataset_version(
            loaded.file_paths, tolerance_minutes=tolerance_minutes
        )
        db_result = store_kaggle_dataset(
            db,
            dataset_name="kaggle_solar",
            dataset_version=dataset_version,
            source_directory=str(raw_dir),
            raw_frames=[p1_gen.raw_df, p2_gen.raw_df, p1_weather.raw_df, p2_weather.raw_df],
            standardized_df=integration.standardized_df,
            quality_report=quality_report,
            batch_size=batch_size,
        )

    summary_payload = {
        "quality_report": quality_report,
        "ml_preparation": ml_metadata,
        "database_storage": db_result,
        "exported_files": {
            "combined_generation_weather": str(combined_csv_path),
            "cleaned_generation": str(cleaned_gen_csv_path),
            "cleaned_weather": str(cleaned_weather_csv_path),
            "preprocessing_summary": str(summary_json_path),
        },
    }
    summary_json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    return summary_payload
