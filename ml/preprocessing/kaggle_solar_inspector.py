"""Phase 1: Kaggle Solar dataset loading, schema validation, and inspection."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

EXPECTED_FILES: dict[str, tuple[str, tuple[str, ...]]] = {
    "plant_1_generation": (
        "Plant_1_Generation_Data.csv",
        (
            "DATE_TIME",
            "PLANT_ID",
            "SOURCE_KEY",
            "DC_POWER",
            "AC_POWER",
            "DAILY_YIELD",
            "TOTAL_YIELD",
        ),
    ),
    "plant_1_weather": (
        "Plant_1_Weather_Sensor_Data.csv",
        (
            "DATE_TIME",
            "PLANT_ID",
            "SOURCE_KEY",
            "AMBIENT_TEMPERATURE",
            "MODULE_TEMPERATURE",
            "IRRADIATION",
        ),
    ),
    "plant_2_generation": (
        "Plant_2_Generation_Data.csv",
        (
            "DATE_TIME",
            "PLANT_ID",
            "SOURCE_KEY",
            "DC_POWER",
            "AC_POWER",
            "DAILY_YIELD",
            "TOTAL_YIELD",
        ),
    ),
    "plant_2_weather": (
        "Plant_2_Weather_Sensor_Data.csv",
        (
            "DATE_TIME",
            "PLANT_ID",
            "SOURCE_KEY",
            "AMBIENT_TEMPERATURE",
            "MODULE_TEMPERATURE",
            "IRRADIATION",
        ),
    ),
}

NA_TOKENS = {"", "na", "n/a", "nan", "null", "none"}


class DatasetValidationError(ValueError):
    """Raised when required CSV files or expected columns are missing."""


@dataclass
class LoadedKaggleDatasets:
    """Container holding the four raw CSV DataFrames and their source file paths."""

    plant_1_generation: pd.DataFrame
    plant_1_weather: pd.DataFrame
    plant_2_generation: pd.DataFrame
    plant_2_weather: pd.DataFrame
    file_paths: dict[str, Path]


def _normalize_empty_cells(df: pd.DataFrame) -> pd.DataFrame:
    """Trim string cells and map blank/NA tokens to pandas NA for inspection."""
    normalized = df.copy()
    for col in normalized.columns:
        series = normalized[col].astype(str).str.strip()
        mask = series.str.lower().isin(NA_TOKENS)
        normalized[col] = series.where(~mask, other=pd.NA)
    return normalized


def validate_columns(df: pd.DataFrame, expected_columns: tuple[str, ...], file_name: str) -> None:
    """Validate that all expected columns exist in the loaded CSV."""
    missing = [col for col in expected_columns if col not in df.columns]
    if missing:
        raise DatasetValidationError(
            f"File '{file_name}' is missing required columns: {missing}. "
            f"Found columns: {list(df.columns)}"
        )


def load_kaggle_csvs(raw_dir: Path) -> LoadedKaggleDatasets:
    """Load and schema-validate all four Kaggle Solar CSV files without modifying them."""
    if not raw_dir.exists() or not raw_dir.is_dir():
        raise DatasetValidationError(f"Raw dataset directory does not exist: {raw_dir}")

    loaded_frames: dict[str, pd.DataFrame] = {}
    file_paths: dict[str, Path] = {}

    for key, (filename, expected_cols) in EXPECTED_FILES.items():
        csv_path = raw_dir / filename
        if not csv_path.exists() or not csv_path.is_file():
            raise DatasetValidationError(
                f"Required Kaggle CSV file not found: {csv_path}"
            )
        # Read as raw strings to preserve original formatting for raw storage and strict validation.
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        df.columns = [str(col).strip() for col in df.columns]
        validate_columns(df, expected_cols, filename)
        loaded_frames[key] = df
        file_paths[key] = csv_path

    return LoadedKaggleDatasets(
        plant_1_generation=loaded_frames["plant_1_generation"],
        plant_1_weather=loaded_frames["plant_1_weather"],
        plant_2_generation=loaded_frames["plant_2_generation"],
        plant_2_weather=loaded_frames["plant_2_weather"],
        file_paths=file_paths,
    )


def inspect_dataframe(df: pd.DataFrame, expected_columns: tuple[str, ...]) -> dict[str, Any]:
    """Inspect columns, inferred dtypes, row counts, missing values, and duplicates."""
    normalized = _normalize_empty_cells(df[list(expected_columns)])
    row_count = int(len(normalized))
    missing_counts = {col: int(normalized[col].isna().sum()) for col in expected_columns}
    missing_percentages = {
        col: round((count / row_count) * 100.0, 4) if row_count > 0 else 0.0
        for col, count in missing_counts.items()
    }
    inferred_dtypes: dict[str, str] = {}
    for col in expected_columns:
        if col == "DATE_TIME":
            inferred_dtypes[col] = "datetime_string"
        elif col in {"PLANT_ID", "SOURCE_KEY"}:
            inferred_dtypes[col] = "string"
        else:
            numeric = pd.to_numeric(normalized[col], errors="coerce")
            non_null_raw = int(normalized[col].notna().sum())
            non_null_num = int(numeric.notna().sum())
            inferred_dtypes[col] = (
                "float64" if non_null_raw == non_null_num else "mixed_numeric_invalid"
            )

    duplicate_count = int(normalized.duplicated(keep="first").sum())
    return {
        "row_count": row_count,
        "columns": list(df.columns),
        "expected_columns": list(expected_columns),
        "inferred_dtypes": inferred_dtypes,
        "missing_counts": missing_counts,
        "missing_percentages": missing_percentages,
        "exact_duplicate_count": duplicate_count,
    }


def generate_inspection_report(loaded: LoadedKaggleDatasets) -> dict[str, Any]:
    """Generate the Phase 1 inspection report across all four Kaggle CSV files."""
    files_report: dict[str, Any] = {}
    total_rows = 0
    total_duplicates = 0

    for key, (filename, expected_cols) in EXPECTED_FILES.items():
        df = getattr(loaded, key)
        summary = inspect_dataframe(df, expected_cols)
        summary["file_name"] = filename
        summary["file_path"] = str(loaded.file_paths[key])
        files_report[key] = summary
        total_rows += summary["row_count"]
        total_duplicates += summary["exact_duplicate_count"]

    return {
        "total_original_rows": total_rows,
        "total_exact_duplicates": total_duplicates,
        "files": files_report,
    }
