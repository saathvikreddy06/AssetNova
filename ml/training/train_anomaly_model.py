"""Phase 2 Training, Validation Threshold Tuning, and Test Evaluation Entry Point."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.evaluation.eda import generate_eda_report  # noqa: E402
from ml.evaluation.evaluate_model import build_evaluation_metrics  # noqa: E402
from ml.evaluation.plotting import generate_anomaly_plots  # noqa: E402
from ml.models.anomaly_detector import InverterAnomalyDetector  # noqa: E402
from ml.preprocessing.anomaly_features import (  # noqa: E402
    ANOMALY_MODEL_FEATURES,
    build_causal_features,
)

DEFAULT_PROCESSED_DIR = ROOT_DIR / "ml" / "datasets" / "processed" / "kaggle_solar"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "ml" / "outputs" / "anomaly_detection"


def run_anomaly_detection_pipeline(
    *,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run EDA, leakage-free feature engineering, training, validation tuning, and test eval."""
    output_dir.mkdir(parents=True, exist_ok=True)
    combined_path = processed_dir / "combined_generation_weather.csv"
    ml_ready_dir = processed_dir / "ml_ready"
    train_path = ml_ready_dir / "train.csv"
    val_path = ml_ready_dir / "val.csv"
    test_path = ml_ready_dir / "test.csv"

    for required in (combined_path, train_path, val_path, test_path):
        if not required.exists():
            raise FileNotFoundError(f"Required processed file not found: {required}")

    combined_df = pd.read_csv(combined_path)
    eda_report = generate_eda_report(combined_df, output_dir)

    # Load exact chronological split boundaries established during Phase 1 ML prep.
    train_raw = pd.read_csv(train_path)
    val_raw = pd.read_csv(val_path)
    test_raw = pd.read_csv(test_path)

    train_raw["split"] = "train"
    val_raw["split"] = "validation"
    test_raw["split"] = "test"

    # 1. Fit strictly on training data ONLY (no val or test rows touched).
    detector = InverterAnomalyDetector(
        feature_columns=ANOMALY_MODEL_FEATURES,
        n_estimators=200,
        max_samples=2048,
        random_state=random_state,
    )
    detector.fit(train_raw)

    # 2. Tune threshold strictly on validation data ONLY.
    tuning_summary = detector.tune_threshold(val_raw)

    # 3. Compute causal rolling features chronologically across train->val->test (zero future leakage),
    #    apply training-only baselines, and evaluate once across splits.
    full_ordered = pd.concat([train_raw, val_raw, test_raw], ignore_index=True)
    full_causal = build_causal_features(full_ordered)
    full_featured = detector.prepare_features(full_causal, already_causal=True)

    anomaly_df = detector.detect_batch(full_featured, already_featured=True)
    metrics = build_evaluation_metrics(anomaly_df, tuning_summary)

    # 4. Save artifacts and outputs
    feature_out_path = output_dir / "feature_dataset.csv"
    results_out_path = output_dir / "anomaly_results.csv"
    metrics_out_path = output_dir / "model_metrics.json"
    metadata_out_path = output_dir / "model_metadata.json"
    model_out_path = output_dir / "inverter_anomaly_detector.joblib"

    full_featured.to_csv(feature_out_path, index=False)
    anomaly_df.to_csv(results_out_path, index=False)
    metrics_out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    detector.save(model_out_path)

    plot_paths = generate_anomaly_plots(
        full_featured,
        anomaly_df,
        detector.threshold,
        output_dir / "plots",
    )

    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_source": "kaggle_solar",
        "is_fault_labeled": False,
        "model_type": "Hybrid (Deterministic Engineering Rules + IsolationForest)",
        "isolation_forest_params": {
            "n_estimators": detector.n_estimators,
            "max_samples": detector.max_samples,
            "random_state": detector.random_state,
        },
        "feature_columns": list(detector.feature_columns),
        "threshold": detector.threshold,
        "baseline_summary": detector.baseline_transformer.to_dict(),
        "split_counts": {
            "train": int(len(train_raw)),
            "validation": int(len(val_raw)),
            "test": int(len(test_raw)),
        },
        "artifacts": {
            "eda_report_json": str(output_dir / "eda_report.json"),
            "eda_report_md": str(output_dir / "eda_report.md"),
            "feature_dataset_csv": str(feature_out_path),
            "anomaly_results_csv": str(results_out_path),
            "model_metrics_json": str(metrics_out_path),
            "model_metadata_json": str(metadata_out_path),
            "model_artifact_joblib": str(model_out_path),
            "plots": plot_paths,
        },
    }
    metadata_out_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "eda_summary": eda_report["dataset_summary"],
        "metrics": metrics,
        "metadata": metadata,
    }


def main() -> None:
    """Train, tune, evaluate, and export the GreenGuard AI anomaly detection engine."""
    summary = run_anomaly_detection_pipeline()
    print(json.dumps(summary["metrics"]["by_split"], indent=2))
    print(f"Saved anomaly detection outputs to: {DEFAULT_OUTPUT_DIR}")


if __name__ == "__main__":
    main()
