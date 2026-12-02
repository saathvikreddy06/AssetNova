"""Phase 8: Chronological ML dataset preparation and train-only scaler fitting."""

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from ml.preprocessing.feature_pipeline import NUMERIC_FEATURE_COLUMNS, build_feature_pipeline

IDENTIFIER_COLUMNS = [
    "timestamp",
    "plant_id",
    "inverter_id",
    "dataset_source",
    "data_quality_flags",
]


def prepare_ml_datasets(
    standardized_df: pd.DataFrame,
    output_dir: Path,
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> dict[str, Any]:
    """Create chronological train/val/test splits and fit scalers on train data only."""
    if train_ratio <= 0 or val_ratio <= 0 or (train_ratio + val_ratio) >= 1.0:
        raise ValueError("train_ratio and val_ratio must be positive and sum to less than 1.0.")

    output_dir.mkdir(parents=True, exist_ok=True)
    if standardized_df.empty:
        raise ValueError("Cannot prepare ML datasets from an empty standardized DataFrame.")

    ordered = standardized_df.sort_values(
        ["timestamp", "plant_id", "inverter_id"]
    ).reset_index(drop=True)

    # Split chronologically using unique timestamps to avoid leaking same-timestamp peers across splits.
    unique_ts = ordered["timestamp"].drop_duplicates().sort_values().reset_index(drop=True)
    n_ts = len(unique_ts)
    if n_ts >= 3:
        train_cut_idx = max(0, min(n_ts - 3, int(n_ts * train_ratio) - 1))
        val_cut_idx = max(train_cut_idx + 1, min(n_ts - 2, int(n_ts * (train_ratio + val_ratio)) - 1))
        train_end_ts = unique_ts.iloc[train_cut_idx]
        val_end_ts = unique_ts.iloc[val_cut_idx]
        train_df = ordered.loc[ordered["timestamp"] <= train_end_ts].copy()
        val_df = ordered.loc[
            (ordered["timestamp"] > train_end_ts) & (ordered["timestamp"] <= val_end_ts)
        ].copy()
        test_df = ordered.loc[ordered["timestamp"] > val_end_ts].copy()
    else:
        n_rows = len(ordered)
        i1 = max(1, int(n_rows * train_ratio))
        i2 = max(i1 + 1, int(n_rows * (train_ratio + val_ratio)))
        train_df = ordered.iloc[:i1].copy()
        val_df = ordered.iloc[i1:i2].copy()
        test_df = ordered.iloc[i2:].copy()

    feature_cols = list(NUMERIC_FEATURE_COLUMNS)
    pipeline = build_feature_pipeline()
    # Fit strictly on training split only to prevent data leakage.
    train_scaled = pipeline.fit_transform(train_df[feature_cols])
    val_scaled = pipeline.transform(val_df[feature_cols]) if not val_df.empty else None
    test_scaled = pipeline.transform(test_df[feature_cols]) if not test_df.empty else None

    scaled_col_names = [f"scaled_{col}" for col in feature_cols]

    def _assemble_split(df_split: pd.DataFrame, scaled_arr: Any) -> pd.DataFrame:
        out = df_split[IDENTIFIER_COLUMNS + feature_cols].copy().reset_index(drop=True)
        out["data_quality_flags"] = out["data_quality_flags"].apply(
            lambda flags: json.dumps(flags) if isinstance(flags, list) else str(flags)
        )
        # Never invent fault labels for unlabeled historical Kaggle records.
        out["is_fault_labeled"] = False
        out["label_status"] = "unlabeled_historical"
        if scaled_arr is not None and len(out) > 0:
            scaled_frame = pd.DataFrame(scaled_arr, columns=scaled_col_names)
            out = pd.concat([out, scaled_frame], axis=1)
        else:
            for col in scaled_col_names:
                out[col] = pd.Series(dtype=float)
        return out

    train_out = _assemble_split(train_df, train_scaled)
    val_out = _assemble_split(val_df, val_scaled)
    test_out = _assemble_split(test_df, test_scaled)

    train_path = output_dir / "train.csv"
    val_path = output_dir / "val.csv"
    test_path = output_dir / "test.csv"
    scaler_path = output_dir / "scaler_pipeline.joblib"
    metadata_path = output_dir / "ml_metadata.json"

    train_out.to_csv(train_path, index=False)
    val_out.to_csv(val_path, index=False)
    test_out.to_csv(test_path, index=False)
    joblib.dump(pipeline, scaler_path)

    metadata = {
        "split_strategy": "chronological_timestamp_ordered",
        "feature_columns": feature_cols,
        "scaled_feature_columns": scaled_col_names,
        "identifier_columns": IDENTIFIER_COLUMNS,
        "is_fault_labeled": False,
        "label_status": "unlabeled_historical",
        "scaler_fit_split": "train_only",
        "splits": {
            "train": {
                "rows": int(len(train_out)),
                "timestamp_min": train_df["timestamp"].min().isoformat() if not train_df.empty else None,
                "timestamp_max": train_df["timestamp"].max().isoformat() if not train_df.empty else None,
            },
            "validation": {
                "rows": int(len(val_out)),
                "timestamp_min": val_df["timestamp"].min().isoformat() if not val_df.empty else None,
                "timestamp_max": val_df["timestamp"].max().isoformat() if not val_df.empty else None,
            },
            "test": {
                "rows": int(len(test_out)),
                "timestamp_min": test_df["timestamp"].min().isoformat() if not test_df.empty else None,
                "timestamp_max": test_df["timestamp"].max().isoformat() if not test_df.empty else None,
            },
        },
        "artifacts": {
            "train_csv": str(train_path),
            "val_csv": str(val_path),
            "test_csv": str(test_path),
            "scaler_pipeline": str(scaler_path),
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
