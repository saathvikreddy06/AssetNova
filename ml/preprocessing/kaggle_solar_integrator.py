"""Phase 3 & 4: Generation + weather integration and common schema standardization."""

from dataclasses import dataclass
from typing import Any

import pandas as pd

STANDARD_SCHEMA_COLUMNS = [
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
    "dataset_source",
    "data_quality_flags",
]

LINEAGE_COLUMNS = [
    "weather_timestamp",
    "weather_time_diff_seconds",
    "weather_matched",
    "source_file",
    "source_row_number",
    "source_record_hash",
]


@dataclass
class IntegrationResult:
    """Outputs of combining Plant 1 & 2 generation and weather records."""

    combined_generation: pd.DataFrame
    combined_weather: pd.DataFrame
    standardized_df: pd.DataFrame
    unmatched_generation_count: int
    unparseable_generation_count: int
    integration_stats: dict[str, Any]


def integrate_generation_and_weather(
    generation_frames: list[pd.DataFrame],
    weather_frames: list[pd.DataFrame],
    *,
    tolerance_minutes: float = 5.0,
    dataset_source: str = "kaggle_solar",
) -> IntegrationResult:
    """Combine Plant 1 & 2 datasets and match weather by PLANT_ID and nearest timestamp."""
    combined_gen = pd.concat(generation_frames, ignore_index=True)
    combined_weather = pd.concat(weather_frames, ignore_index=True)

    # Separate rows without valid timestamps or plant_id so merge_asof remains well-defined.
    valid_gen_mask = (
        combined_gen["timestamp"].notna()
        & combined_gen["plant_id"].notna()
        & combined_gen["inverter_id"].notna()
    )
    unparseable_gen_count = int((~valid_gen_mask).sum())
    gen_valid = combined_gen.loc[valid_gen_mask].copy()

    valid_weather_mask = combined_weather["timestamp"].notna() & combined_weather["plant_id"].notna()
    weather_valid = combined_weather.loc[valid_weather_mask].copy()

    gen_valid["plant_id"] = gen_valid["plant_id"].astype(str)
    weather_valid["plant_id"] = weather_valid["plant_id"].astype(str)

    # Sort strictly by timestamp (merge_asof requirement). Do NOT join on SOURCE_KEY.
    gen_sorted = gen_valid.sort_values(["timestamp", "plant_id", "inverter_id"]).reset_index(
        drop=True
    )
    weather_prepared = (
        weather_valid[
            [
                "timestamp",
                "plant_id",
                "ambient_temperature",
                "module_temperature",
                "irradiation",
                "data_quality_flags",
            ]
        ]
        .rename(
            columns={
                "timestamp": "weather_timestamp",
                "data_quality_flags": "weather_quality_flags",
            }
        )
        .sort_values(["weather_timestamp", "plant_id"])
        .reset_index(drop=True)
    )

    if len(gen_sorted) > 0 and len(weather_prepared) > 0:
        merged = pd.merge_asof(
            gen_sorted,
            weather_prepared,
            left_on="timestamp",
            right_on="weather_timestamp",
            by="plant_id",
            direction="nearest",
            tolerance=pd.Timedelta(minutes=tolerance_minutes),
            suffixes=("_gen_unused", ""),
        )
    else:
        merged = gen_sorted.copy()
        merged["weather_timestamp"] = pd.NaT
        merged["ambient_temperature"] = float("nan")
        merged["module_temperature"] = float("nan")
        merged["irradiation"] = float("nan")
        merged["weather_quality_flags"] = [[] for _ in range(len(merged))]

    merged["weather_matched"] = merged["weather_timestamp"].notna()
    merged["weather_time_diff_seconds"] = (
        merged["timestamp"] - merged["weather_timestamp"]
    ).dt.total_seconds()

    merged_flags: list[list[str]] = []
    for gen_flags, w_flags, matched in zip(
        merged["data_quality_flags"],
        merged["weather_quality_flags"],
        merged["weather_matched"],
    ):
        row_flags = list(gen_flags) if isinstance(gen_flags, list) else []
        if isinstance(w_flags, list):
            for flag in w_flags:
                if flag not in row_flags:
                    row_flags.append(flag)
        if not matched and "UNMATCHED_WEATHER" not in row_flags:
            row_flags.append("UNMATCHED_WEATHER")
        merged_flags.append(row_flags)

    merged["data_quality_flags"] = merged_flags
    merged["dataset_source"] = dataset_source

    unmatched_count = int((~merged["weather_matched"]).sum())

    ordered_cols = STANDARD_SCHEMA_COLUMNS + LINEAGE_COLUMNS
    standardized = merged[ordered_cols].copy()

    stats = {
        "tolerance_minutes": tolerance_minutes,
        "combined_generation_rows": int(len(combined_gen)),
        "combined_weather_rows": int(len(combined_weather)),
        "standardized_rows": int(len(standardized)),
        "unparseable_or_incomplete_generation_rows_excluded": unparseable_gen_count,
        "matched_generation_rows": int(len(standardized) - unmatched_count),
        "unmatched_generation_rows": unmatched_count,
    }

    return IntegrationResult(
        combined_generation=combined_gen,
        combined_weather=combined_weather,
        standardized_df=standardized,
        unmatched_generation_count=unmatched_count,
        unparseable_generation_count=unparseable_gen_count,
        integration_stats=stats,
    )
