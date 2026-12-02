"""Phase 7: Data quality report generation for the Kaggle Solar pipeline."""

from typing import Any

import pandas as pd

from ml.preprocessing.kaggle_solar_integrator import STANDARD_SCHEMA_COLUMNS


def build_data_quality_report(
    *,
    inspection_report: dict[str, Any],
    cleaning_stats: list[dict[str, Any]],
    integration_stats: dict[str, Any],
    standardized_df: pd.DataFrame,
    processing_status: str = "completed",
) -> dict[str, Any]:
    """Build a comprehensive Phase 7 data quality report."""
    original_row_count = int(inspection_report.get("total_original_rows", 0))
    processed_row_count = int(len(standardized_df))
    duplicate_count = int(sum(item.get("duplicate_rows_removed", 0) for item in cleaning_stats))
    invalid_value_count = int(
        sum(
            item.get("invalid_timestamp_rows", 0)
            + item.get("invalid_numeric_cells", 0)
            + item.get("negative_value_flags", 0)
            + item.get("implausible_value_flags", 0)
            for item in cleaning_stats
        )
    )
    unmatched_weather_records = int(integration_stats.get("unmatched_generation_rows", 0))

    numeric_and_core_cols = [
        "timestamp",
        "plant_id",
        "inverter_id",
        "dc_power",
        "ac_power",
        "daily_yield",
        "total_yield",
        "ambient_temperature",
        "module_temperature",
        "irradiation",
    ]
    missing_value_percentages: dict[str, float] = {}
    for col in numeric_and_core_cols:
        if processed_row_count == 0:
            missing_value_percentages[col] = 0.0
        else:
            missing_pct = float(standardized_df[col].isna().sum()) / processed_row_count * 100.0
            missing_value_percentages[col] = round(missing_pct, 4)

    if processed_row_count > 0:
        plant_counts = {
            str(k): int(v)
            for k, v in standardized_df["plant_id"].value_counts().sort_index().items()
        }
        inverter_counts = {
            str(k): int(v)
            for k, v in standardized_df["inverter_id"].value_counts().sort_index().items()
        }
        ts_min = standardized_df["timestamp"].min()
        ts_max = standardized_df["timestamp"].max()
        timestamp_range = {
            "min": ts_min.isoformat() if pd.notna(ts_min) else None,
            "max": ts_max.isoformat() if pd.notna(ts_max) else None,
        }
    else:
        plant_counts = {}
        inverter_counts = {}
        timestamp_range = {"min": None, "max": None}

    data_type_validation = {
        col: str(standardized_df[col].dtype)
        for col in STANDARD_SCHEMA_COLUMNS
        if col in standardized_df.columns
    }

    return {
        "original_row_count": original_row_count,
        "processed_row_count": processed_row_count,
        "duplicate_count": duplicate_count,
        "missing_value_percentages": missing_value_percentages,
        "invalid_value_count": invalid_value_count,
        "unmatched_weather_records": unmatched_weather_records,
        "plant_wise_record_count": plant_counts,
        "inverter_wise_record_count": inverter_counts,
        "timestamp_range": timestamp_range,
        "data_type_validation": data_type_validation,
        "processing_status": processing_status,
        "cleaning_details": cleaning_stats,
        "integration_details": integration_stats,
        "inspection_details": inspection_report,
    }
