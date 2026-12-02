"""Unlabeled operational evaluation for the GreenGuard AI anomaly detection engine."""

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def _summarize_split(df_split: pd.DataFrame) -> dict[str, Any]:
    total = int(len(df_split))
    if total == 0:
        return {"rows": 0}
    anom = int(df_split["is_anomaly"].sum())
    stat = int(df_split["is_statistical_anomaly"].sum())
    rule = int(df_split["is_rule_anomaly"].sum())
    both = int((df_split["is_statistical_anomaly"] & df_split["is_rule_anomaly"]).sum())
    rule_only = int((df_split["is_rule_anomaly"] & ~df_split["is_statistical_anomaly"]).sum())
    stat_only = int((df_split["is_statistical_anomaly"] & ~df_split["is_rule_anomaly"]).sum())

    severity_dist = {
        str(k): int(v) for k, v in df_split["severity"].value_counts().sort_index().items()
    }
    return {
        "rows": total,
        "total_anomalies": anom,
        "total_anomaly_rate_pct": round((anom / total) * 100.0, 4),
        "statistical_anomalies": stat,
        "statistical_anomaly_rate_pct": round((stat / total) * 100.0, 4),
        "rule_anomalies": rule,
        "rule_anomaly_rate_pct": round((rule / total) * 100.0, 4),
        "overlap_rule_and_statistical": both,
        "rule_only": rule_only,
        "statistical_only": stat_only,
        "rule_capture_by_isolation_forest_pct": round((both / rule) * 100.0, 2) if rule > 0 else 0.0,
        "severity_distribution": severity_dist,
        "mean_anomaly_score": round(float(df_split["anomaly_score"].mean()), 6),
        "p95_anomaly_score": round(float(df_split["anomaly_score"].quantile(0.95)), 6),
    }


def build_evaluation_metrics(
    anomaly_df: pd.DataFrame,
    tuning_summary: dict[str, Any],
) -> dict[str, Any]:
    """Generate operational evaluation metrics without fabricating supervised fault accuracy."""
    overall = _summarize_split(anomaly_df)
    by_split = {
        str(split_name): _summarize_split(sub)
        for split_name, sub in anomaly_df.groupby("split")
    }

    by_plant = {
        str(plant_id): _summarize_split(sub)
        for plant_id, sub in anomaly_df.groupby("plant_id")
    }

    by_inverter: dict[str, Any] = {}
    for (plant_id, inv_id), sub in anomaly_df.groupby(["plant_id", "inverter_id"]):
        by_inverter[f"{plant_id}:{inv_id}"] = {
            "plant_id": str(plant_id),
            "inverter_id": str(inv_id),
            "rows": int(len(sub)),
            "total_anomalies": int(sub["is_anomaly"].sum()),
            "anomaly_rate_pct": round(float(sub["is_anomaly"].mean()) * 100.0, 4),
            "rule_anomalies": int(sub["is_rule_anomaly"].sum()),
            "statistical_anomalies": int(sub["is_statistical_anomaly"].sum()),
        }

    # Rule trigger frequency breakdown
    rule_counts: dict[str, int] = {}
    for raw_rules in anomaly_df["triggered_rules"]:
        rules = json.loads(raw_rules) if isinstance(raw_rules, str) else list(raw_rules)
        for r in rules:
            rule_counts[r] = rule_counts.get(r, 0) + 1

    # False-positive review samples: high-score statistical_only detections on validation/test
    stat_only_df = anomaly_df[
        (anomaly_df["detection_type"] == "statistical_only")
        & (anomaly_df["split"].isin(["validation", "test"]))
    ].sort_values("anomaly_score", ascending=False)
    fp_review_samples = [
        {
            "plant_id": r["plant_id"],
            "inverter_id": r["inverter_id"],
            "timestamp": r["timestamp"],
            "split": r["split"],
            "anomaly_score": r["anomaly_score"],
            "severity": r["severity"],
            "evidence": json.loads(r["evidence_features"]),
            "explanation": r["explanation"],
        }
        for r in stat_only_df.head(5).to_dict(orient="records")
    ]

    # Concrete examples of detected abnormal operating patterns (rule-triggered)
    rule_examples_df = anomaly_df[
        (anomaly_df["is_rule_anomaly"]) & (anomaly_df["split"].isin(["validation", "test"]))
    ].sort_values("anomaly_score", ascending=False)
    abnormal_examples = [
        {
            "plant_id": r["plant_id"],
            "inverter_id": r["inverter_id"],
            "timestamp": r["timestamp"],
            "split": r["split"],
            "anomaly_score": r["anomaly_score"],
            "severity": r["severity"],
            "triggered_rules": json.loads(r["triggered_rules"]),
            "evidence": json.loads(r["evidence_features"]),
            "explanation": r["explanation"],
            "recommended_action": r["recommended_action"],
        }
        for r in rule_examples_df.head(5).to_dict(orient="records")
    ]

    return {
        "evaluation_type": "unlabeled_operational_monitoring",
        "supervised_metrics_omitted_reason": (
            "Dataset has is_fault_labeled=False (no confirmed ground-truth fault labels); "
            "accuracy, precision, recall, and F1 cannot be honestly computed."
        ),
        "validation_threshold_tuning": tuning_summary,
        "overall": overall,
        "by_split": by_split,
        "by_plant": by_plant,
        "rule_trigger_counts": rule_counts,
        "by_inverter": by_inverter,
        "false_positive_review_samples": fp_review_samples,
        "detected_abnormal_pattern_examples": abnormal_examples,
    }


def main() -> None:
    """Evaluate saved anomaly results and print summary metrics."""
    results_path = ROOT_DIR / "ml" / "outputs" / "anomaly_detection" / "anomaly_results.csv"
    metrics_path = ROOT_DIR / "ml" / "outputs" / "anomaly_detection" / "model_metrics.json"
    if not results_path.exists() or not metrics_path.exists():
        raise FileNotFoundError(
            "Run ml/training/train_anomaly_model.py first to generate anomaly_results.csv and model_metrics.json."
        )
    print(metrics_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
