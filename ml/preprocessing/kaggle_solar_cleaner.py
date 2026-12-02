"""Phase 2: Cleaning, timestamp parsing, type validation, and quality flagging."""

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ml.preprocessing.kaggle_solar_inspector import NA_TOKENS

GENERATION_NUMERIC_COLS = ("DC_POWER", "AC_POWER", "DAILY_YIELD", "TOTAL_YIELD")
WEATHER_NUMERIC_COLS = ("AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION")

DATETIME_FORMATS = (
    "%d-%m-%Y %H:%M",
    "%d-%m-%Y %H:%M:%S",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%dT%H:%M:%S",
    "%Y/%m/%d %H:%M:%S",
)


@dataclass
class CleanedDatasetResult:
    """Holds both raw annotated rows and cleaned records with quality statistics."""

    raw_df: pd.DataFrame
    cleaned_df: pd.DataFrame
    stats: dict[str, Any]


def parse_datetime_series(series: pd.Series) -> pd.Series:
    """Parse DATE_TIME strings across known Kaggle Solar formats into UTC timestamps."""
    cleaned = series.astype(str).str.strip()
    is_blank = cleaned.str.lower().isin(NA_TOKENS)
    cleaned = cleaned.where(~is_blank, other=pd.NA)

    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns, UTC]")
    for fmt in DATETIME_FORMATS:
        remaining = parsed.isna() & cleaned.notna()
        if not remaining.any():
            break
        attempt = pd.to_datetime(cleaned[remaining], format=fmt, errors="coerce", utc=True)
        parsed.loc[remaining] = attempt

    remaining = parsed.isna() & cleaned.notna()
    if remaining.any():
        attempt = pd.to_datetime(
            cleaned[remaining], format="mixed", dayfirst=True, errors="coerce", utc=True
        )
        parsed.loc[remaining] = attempt

    return parsed


def _is_missing_token(val: Any) -> bool:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return True
    return str(val).strip().lower() in NA_TOKENS


def _build_raw_payloads(df: pd.DataFrame) -> list[dict[str, Any]]:
    return df.to_dict(orient="records")


def _compute_row_hash(record_type: str, source_file: str, row_number: int, payload: dict) -> str:
    serialized = json.dumps(
        {
            "record_type": record_type,
            "source_file": source_file,
            "source_row_number": row_number,
            "payload": payload,
        },
        sort_keys=True,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _coerce_numeric_with_flags(
    df: pd.DataFrame,
    numeric_cols: tuple[str, ...],
    flags_list: list[list[str]],
) -> dict[str, pd.Series]:
    """Coerce numeric strings while preserving missing values as NaN and recording invalid values."""
    coerced: dict[str, pd.Series] = {}
    invalid_numeric_count = 0

    for col in numeric_cols:
        raw_series = df[col].astype(str).str.strip()
        missing_mask = raw_series.str.lower().isin(NA_TOKENS)
        numeric_series = pd.to_numeric(raw_series.where(~missing_mask, other=np.nan), errors="coerce")
        non_numeric_mask = (~missing_mask) & numeric_series.isna()
        coerced[col] = numeric_series.astype(float)

        for idx, (is_missing, is_bad_num) in enumerate(zip(missing_mask, non_numeric_mask)):
            if is_missing:
                flags_list[idx].append(f"MISSING_{col}")
            elif is_bad_num:
                flags_list[idx].append(f"NON_NUMERIC_{col}")
                invalid_numeric_count += 1

    coerced["_invalid_numeric_count"] = pd.Series([invalid_numeric_count])
    return coerced


def clean_generation_dataframe(df: pd.DataFrame, source_file: str) -> CleanedDatasetResult:
    """Clean a Plant 1 or Plant 2 generation DataFrame while retaining full lineage."""
    work = df.copy().reset_index(drop=True)
    raw_payloads = _build_raw_payloads(work)

    # Normalize whitespace on key columns for duplicate detection without mutating raw_payloads.
    dedup_subset = work[
        ["DATE_TIME", "PLANT_ID", "SOURCE_KEY", "DC_POWER", "AC_POWER", "DAILY_YIELD", "TOTAL_YIELD"]
    ].apply(lambda s: s.astype(str).str.strip())
    is_duplicate = dedup_subset.duplicated(keep="first")

    parsed_ts = parse_datetime_series(work["DATE_TIME"])
    flags_list: list[list[str]] = [[] for _ in range(len(work))]
    coerced = _coerce_numeric_with_flags(work, GENERATION_NUMERIC_COLS, flags_list)
    invalid_numeric_count = int(coerced.pop("_invalid_numeric_count").iloc[0])

    negative_count = 0
    implausible_count = 0
    invalid_timestamp_count = 0

    for idx in range(len(work)):
        if pd.isna(parsed_ts.iloc[idx]):
            flags_list[idx].append("INVALID_TIMESTAMP")
            invalid_timestamp_count += 1
        if _is_missing_token(work["PLANT_ID"].iloc[idx]):
            flags_list[idx].append("MISSING_PLANT_ID")
        if _is_missing_token(work["SOURCE_KEY"].iloc[idx]):
            flags_list[idx].append("MISSING_INVERTER_ID")

        dc = coerced["DC_POWER"].iloc[idx]
        ac = coerced["AC_POWER"].iloc[idx]
        dy = coerced["DAILY_YIELD"].iloc[idx]
        ty = coerced["TOTAL_YIELD"].iloc[idx]

        for col_name, val in (
            ("DC_POWER", dc),
            ("AC_POWER", ac),
            ("DAILY_YIELD", dy),
            ("TOTAL_YIELD", ty),
        ):
            if not np.isnan(val) and val < 0:
                flags_list[idx].append(f"NEGATIVE_{col_name}")
                negative_count += 1

        if not np.isnan(dc) and not np.isnan(ac):
            if dc > 0 and ac > dc * 1.15:
                flags_list[idx].append("AC_EXCEEDS_DC")
                implausible_count += 1
            elif dc == 0 and ac > 0.05:
                flags_list[idx].append("AC_WITHOUT_DC")
                implausible_count += 1

    row_numbers = list(range(1, len(work) + 1))
    raw_df = pd.DataFrame(
        {
            "record_type": "generation",
            "source_file": source_file,
            "source_row_number": row_numbers,
            "source_record_hash": [
                _compute_row_hash("generation", source_file, rn, payload)
                for rn, payload in zip(row_numbers, raw_payloads)
            ],
            "raw_date_time": work["DATE_TIME"].astype(str).str.strip(),
            "parsed_timestamp": parsed_ts,
            "plant_id": work["PLANT_ID"].astype(str).str.strip().replace("", None),
            "source_key": work["SOURCE_KEY"].astype(str).str.strip().replace("", None),
            "dc_power": coerced["DC_POWER"],
            "ac_power": coerced["AC_POWER"],
            "daily_yield": coerced["DAILY_YIELD"],
            "total_yield": coerced["TOTAL_YIELD"],
            "ambient_temperature": np.nan,
            "module_temperature": np.nan,
            "irradiation": np.nan,
            "raw_payload": raw_payloads,
            "is_duplicate": is_duplicate,
            "data_quality_flags": flags_list,
        }
    )

    cleaned_df = raw_df.loc[~raw_df["is_duplicate"]].copy().reset_index(drop=True)
    cleaned_df = cleaned_df.rename(columns={"parsed_timestamp": "timestamp", "source_key": "inverter_id"})

    stats = {
        "source_file": source_file,
        "original_rows": int(len(work)),
        "duplicate_rows_removed": int(is_duplicate.sum()),
        "retained_rows": int(len(cleaned_df)),
        "invalid_timestamp_rows": invalid_timestamp_count,
        "invalid_numeric_cells": invalid_numeric_count,
        "negative_value_flags": negative_count,
        "implausible_value_flags": implausible_count,
    }
    return CleanedDatasetResult(raw_df=raw_df, cleaned_df=cleaned_df, stats=stats)


def clean_weather_dataframe(df: pd.DataFrame, source_file: str) -> CleanedDatasetResult:
    """Clean a Plant 1 or Plant 2 weather sensor DataFrame while retaining full lineage."""
    work = df.copy().reset_index(drop=True)
    raw_payloads = _build_raw_payloads(work)

    dedup_subset = work[
        [
            "DATE_TIME",
            "PLANT_ID",
            "SOURCE_KEY",
            "AMBIENT_TEMPERATURE",
            "MODULE_TEMPERATURE",
            "IRRADIATION",
        ]
    ].apply(lambda s: s.astype(str).str.strip())
    is_duplicate = dedup_subset.duplicated(keep="first")

    parsed_ts = parse_datetime_series(work["DATE_TIME"])
    flags_list: list[list[str]] = [[] for _ in range(len(work))]
    coerced = _coerce_numeric_with_flags(work, WEATHER_NUMERIC_COLS, flags_list)
    invalid_numeric_count = int(coerced.pop("_invalid_numeric_count").iloc[0])

    negative_count = 0
    implausible_count = 0
    invalid_timestamp_count = 0

    for idx in range(len(work)):
        if pd.isna(parsed_ts.iloc[idx]):
            flags_list[idx].append("INVALID_TIMESTAMP")
            invalid_timestamp_count += 1
        if _is_missing_token(work["PLANT_ID"].iloc[idx]):
            flags_list[idx].append("MISSING_PLANT_ID")

        amb = coerced["AMBIENT_TEMPERATURE"].iloc[idx]
        mod = coerced["MODULE_TEMPERATURE"].iloc[idx]
        irr = coerced["IRRADIATION"].iloc[idx]

        if not np.isnan(irr):
            if irr < 0:
                flags_list[idx].append("NEGATIVE_IRRADIATION")
                negative_count += 1
            elif irr > 1500.0:
                flags_list[idx].append("IMPLAUSIBLE_IRRADIATION")
                implausible_count += 1

        if not np.isnan(amb) and (amb < -50.0 or amb > 70.0):
            flags_list[idx].append("IMPLAUSIBLE_AMBIENT_TEMPERATURE")
            implausible_count += 1

        if not np.isnan(mod) and (mod < -50.0 or mod > 110.0):
            flags_list[idx].append("IMPLAUSIBLE_MODULE_TEMPERATURE")
            implausible_count += 1

    row_numbers = list(range(1, len(work) + 1))
    raw_df = pd.DataFrame(
        {
            "record_type": "weather",
            "source_file": source_file,
            "source_row_number": row_numbers,
            "source_record_hash": [
                _compute_row_hash("weather", source_file, rn, payload)
                for rn, payload in zip(row_numbers, raw_payloads)
            ],
            "raw_date_time": work["DATE_TIME"].astype(str).str.strip(),
            "parsed_timestamp": parsed_ts,
            "plant_id": work["PLANT_ID"].astype(str).str.strip().replace("", None),
            "source_key": work["SOURCE_KEY"].astype(str).str.strip().replace("", None),
            "dc_power": np.nan,
            "ac_power": np.nan,
            "daily_yield": np.nan,
            "total_yield": np.nan,
            "ambient_temperature": coerced["AMBIENT_TEMPERATURE"],
            "module_temperature": coerced["MODULE_TEMPERATURE"],
            "irradiation": coerced["IRRADIATION"],
            "raw_payload": raw_payloads,
            "is_duplicate": is_duplicate,
            "data_quality_flags": flags_list,
        }
    )

    cleaned_df = raw_df.loc[~raw_df["is_duplicate"]].copy().reset_index(drop=True)
    cleaned_df = cleaned_df.rename(columns={"parsed_timestamp": "timestamp"})

    stats = {
        "source_file": source_file,
        "original_rows": int(len(work)),
        "duplicate_rows_removed": int(is_duplicate.sum()),
        "retained_rows": int(len(cleaned_df)),
        "invalid_timestamp_rows": invalid_timestamp_count,
        "invalid_numeric_cells": invalid_numeric_count,
        "negative_value_flags": negative_count,
        "implausible_value_flags": implausible_count,
    }
    return CleanedDatasetResult(raw_df=raw_df, cleaned_df=cleaned_df, stats=stats)
