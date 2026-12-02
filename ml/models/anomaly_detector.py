"""Explainable hybrid anomaly detector combining deterministic rules and Isolation Forest."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.models.deterministic_rules import SEVERITY_RANK, evaluate_deterministic_rules
from ml.preprocessing.anomaly_features import (
    ANOMALY_MODEL_FEATURES,
    InverterBaselineTransformer,
    build_causal_features,
)


@dataclass
class AnomalyDetectionResult:
    """Structured, explainable anomaly detection output for a single telemetry point."""

    plant_id: str
    inverter_id: str
    timestamp: str
    anomaly_score: float
    is_anomaly: bool
    is_statistical_anomaly: bool
    is_rule_anomaly: bool
    detection_type: str
    severity: str
    triggered_rules: list[str]
    evidence_features: dict[str, Any]
    explanation: str
    recommended_action: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class InverterAnomalyDetector:
    """Reusable hybrid anomaly detector (Engineering Rules + Isolation Forest)."""

    def __init__(
        self,
        *,
        feature_columns: tuple[str, ...] = ANOMALY_MODEL_FEATURES,
        n_estimators: int = 200,
        max_samples: int | str = 2048,
        random_state: int = 42,
    ) -> None:
        self.feature_columns = list(feature_columns)
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.random_state = random_state

        self.baseline_transformer = InverterBaselineTransformer()
        self.pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scaler", StandardScaler()),
                (
                    "iforest",
                    IsolationForest(
                        n_estimators=self.n_estimators,
                        max_samples=self.max_samples,
                        contamination="auto",
                        random_state=self.random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        self.train_score_min: float = -1.0
        self.train_score_max: float = 0.0
        self.threshold: float = 0.70
        self.tuning_summary: dict[str, Any] = {}
        self.fitted: bool = False

    def fit(self, train_df: pd.DataFrame) -> "InverterAnomalyDetector":
        """Fit baseline transformer, imputer, scaler, and Isolation Forest strictly on training data."""
        causal_train = build_causal_features(train_df)
        self.baseline_transformer.fit(causal_train)
        featured_train = self.baseline_transformer.transform(causal_train)

        x_train = featured_train[self.feature_columns]
        self.pipeline.fit(x_train)

        # Compute raw IsolationForest score_samples on training data to calibrate [0, 1] normalization.
        raw_scores = self._raw_score_samples(x_train)
        self.train_score_min = float(np.quantile(raw_scores, 0.001))
        self.train_score_max = float(np.quantile(raw_scores, 0.999))
        if self.train_score_max <= self.train_score_min:
            self.train_score_min = float(raw_scores.min()) - 1e-6
            self.train_score_max = float(raw_scores.max()) + 1e-6

        self.fitted = True
        return self

    def _raw_score_samples(self, x_features: pd.DataFrame) -> np.ndarray:
        preprocessed = self.pipeline[:-1].transform(x_features)
        return self.pipeline.named_steps["iforest"].score_samples(preprocessed)

    def _normalized_anomaly_scores(self, x_features: pd.DataFrame) -> np.ndarray:
        raw_scores = self._raw_score_samples(x_features)
        denom = max(self.train_score_max - self.train_score_min, 1e-9)
        norm = (self.train_score_max - raw_scores) / denom
        return np.clip(norm, 0.0, 1.0)

    def tune_threshold(
        self,
        val_df: pd.DataFrame,
        *,
        candidate_quantiles: tuple[float, ...] = (95.0, 97.0, 98.0, 98.5, 99.0),
        target_max_alert_rate: float = 0.035,
    ) -> dict[str, Any]:
        """Tune the Isolation Forest anomaly score threshold exclusively on validation data."""
        if not self.fitted:
            raise RuntimeError("Detector must be fitted before tuning threshold on validation data.")

        featured_val = self.prepare_features(val_df)
        scores = self._normalized_anomaly_scores(featured_val[self.feature_columns])
        rule_outputs = evaluate_deterministic_rules(featured_val)
        is_rule = np.array([len(r["triggered_rules"]) > 0 for r in rule_outputs], dtype=bool)
        rule_count = int(is_rule.sum())

        candidates: list[dict[str, Any]] = []
        for q in candidate_quantiles:
            thresh = float(np.percentile(scores, q))
            flagged = scores >= thresh
            val_rate = float(flagged.mean())
            rule_capture = (
                float((flagged & is_rule).sum()) / rule_count if rule_count > 0 else 0.0
            )
            candidates.append(
                {
                    "quantile": q,
                    "threshold": round(thresh, 6),
                    "validation_statistical_anomaly_count": int(flagged.sum()),
                    "validation_statistical_anomaly_rate": round(val_rate, 6),
                    "validation_rule_capture_rate": round(rule_capture, 6),
                    "within_target_alert_budget": val_rate <= target_max_alert_rate,
                }
            )

        eligible = [c for c in candidates if c["within_target_alert_budget"]]
        chosen = (
            max(eligible, key=lambda c: (c["validation_rule_capture_rate"], -c["quantile"]))
            if eligible
            else candidates[-1]
        )

        self.threshold = float(chosen["threshold"])
        self.tuning_summary = {
            "tuning_split": "validation_only",
            "target_max_alert_rate": target_max_alert_rate,
            "validation_rule_anomaly_count": rule_count,
            "selected_quantile": chosen["quantile"],
            "selected_threshold": self.threshold,
            "candidates": candidates,
        }
        return self.tuning_summary

    def prepare_features(self, df: pd.DataFrame, *, already_causal: bool = False) -> pd.DataFrame:
        """Build causal features (unless already built) and apply training baselines."""
        if not self.fitted:
            raise RuntimeError("Detector must be fitted before preparing features.")
        base = df.copy() if already_causal else build_causal_features(df)
        return self.baseline_transformer.transform(base)

    def detect_batch(
        self,
        df: pd.DataFrame,
        *,
        already_featured: bool = False,
    ) -> pd.DataFrame:
        """Run rules + Isolation Forest inference and generate explainable anomaly records."""
        if not self.fitted:
            raise RuntimeError("Detector must be fitted or loaded before running inference.")

        featured = df.copy() if already_featured else self.prepare_features(df)
        x_feat = featured[self.feature_columns]
        scores = self._normalized_anomaly_scores(x_feat)
        rule_outputs = evaluate_deterministic_rules(featured)

        # Compute training-standardized z-scores for top-feature attribution.
        imputed = self.pipeline.named_steps["imputer"].transform(x_feat)
        z_matrix = self.pipeline.named_steps["scaler"].transform(imputed)

        records: list[dict[str, Any]] = []
        rows_dict = featured.to_dict(orient="records")

        for idx, (row, score, rule_info, z_row) in enumerate(
            zip(rows_dict, scores, rule_outputs, z_matrix)
        ):
            score_val = round(float(score), 6)
            is_stat = bool(score_val >= self.threshold)
            triggered = list(rule_info["triggered_rules"])
            is_rule = len(triggered) > 0
            is_anom = bool(is_stat or is_rule)

            if is_rule and is_stat:
                det_type = "rule_and_statistical"
            elif is_rule:
                det_type = "rule_only"
            elif is_stat:
                det_type = "statistical_only"
            else:
                det_type = "normal"

            severity = str(rule_info["rule_severity"])
            if is_stat:
                stat_sev = "medium" if score_val >= min(1.0, self.threshold + 0.12) else "low"
                if SEVERITY_RANK[stat_sev] > SEVERITY_RANK[severity]:
                    severity = stat_sev

            # Top 3 contributing features by |z-score| relative to training distribution
            top_indices = np.argsort(np.abs(z_row))[::-1][:3]
            top_contributors = [
                {
                    "feature": self.feature_columns[j],
                    "value": (
                        round(float(row[self.feature_columns[j]]), 4)
                        if pd.notna(row.get(self.feature_columns[j]))
                        else None
                    ),
                    "z_score_vs_train": round(float(z_row[j]), 3),
                }
                for j in top_indices
            ]

            evidence = {
                "dc_power": None if pd.isna(row.get("dc_power")) else round(float(row["dc_power"]), 4),
                "ac_power": None if pd.isna(row.get("ac_power")) else round(float(row["ac_power"]), 4),
                "irradiation": (
                    None if pd.isna(row.get("irradiation")) else round(float(row["irradiation"]), 4)
                ),
                "module_temperature": (
                    None
                    if pd.isna(row.get("module_temperature"))
                    else round(float(row["module_temperature"]), 4)
                ),
                "baseline_ac_power": round(float(row.get("baseline_ac_power", 0.0)), 4),
                "ac_power_baseline_ratio": round(float(row.get("ac_power_baseline_ratio", 1.0)), 4),
                "weather_context_missing": bool(int(row.get("is_weather_missing", 0) or 0)),
                "top_contributing_features": top_contributors,
            }

            if det_type == "normal":
                explanation = (
                    "Normal operating pattern within inverter baseline and statistical bounds."
                )
                action = "No inspection required; continue routine monitoring."
            elif is_rule:
                rule_desc = " ".join(rule_info["rule_reasons"])
                stat_note = (
                    f" Isolation Forest score ({score_val:.3f}) also exceeds threshold ({self.threshold:.3f})."
                    if is_stat
                    else f" Isolation Forest score is {score_val:.3f} (threshold {self.threshold:.3f})."
                )
                explanation = (
                    f"Engineering rule anomaly ({', '.join(triggered)}): {rule_desc}{stat_note} "
                    "Note: flagged condition requires field verification and is not a confirmed hardware failure."
                )
                action = " ".join(rule_info["recommended_actions"])
            else:
                top_feat_text = ", ".join(
                    f"{c['feature']}={c['value']} (z={c['z_score_vs_train']:+.2f})"
                    for c in top_contributors
                )
                explanation = (
                    f"Statistical anomaly detected by Isolation Forest (score={score_val:.3f} >= "
                    f"threshold={self.threshold:.3f}) with no deterministic rule violation. "
                    f"Primary drivers: {top_feat_text}. Treat as an operational review signal rather than a confirmed failure."
                )
                action = (
                    "Review telemetry trend around this timestamp and cross-check weather/grid logs "
                    "before scheduling maintenance."
                )

            ts_val = row["timestamp"]
            ts_str = ts_val.isoformat() if hasattr(ts_val, "isoformat") else str(ts_val)

            records.append(
                {
                    "plant_id": str(row["plant_id"]),
                    "inverter_id": str(row["inverter_id"]),
                    "timestamp": ts_str,
                    "split": row.get("split", "inference"),
                    "anomaly_score": score_val,
                    "is_anomaly": is_anom,
                    "is_statistical_anomaly": is_stat,
                    "is_rule_anomaly": is_rule,
                    "detection_type": det_type,
                    "severity": severity,
                    "triggered_rules": json.dumps(triggered),
                    "evidence_features": json.dumps(evidence),
                    "explanation": explanation,
                    "recommended_action": action,
                    "is_fault_labeled": False,
                }
            )

        return pd.DataFrame(records)

    def detect_single(self, telemetry_record: dict[str, Any]) -> AnomalyDetectionResult:
        """Run explainable anomaly detection for a single telemetry dict (API/simulator hook)."""
        df = pd.DataFrame([telemetry_record])
        res_df = self.detect_batch(df)
        row = res_df.iloc[0].to_dict()
        return AnomalyDetectionResult(
            plant_id=row["plant_id"],
            inverter_id=row["inverter_id"],
            timestamp=row["timestamp"],
            anomaly_score=float(row["anomaly_score"]),
            is_anomaly=bool(row["is_anomaly"]),
            is_statistical_anomaly=bool(row["is_statistical_anomaly"]),
            is_rule_anomaly=bool(row["is_rule_anomaly"]),
            detection_type=row["detection_type"],
            severity=row["severity"],
            triggered_rules=json.loads(row["triggered_rules"]),
            evidence_features=json.loads(row["evidence_features"]),
            explanation=row["explanation"],
            recommended_action=row["recommended_action"],
        )

    def save(self, artifact_path: Path) -> Path:
        """Persist the fitted detector artifact using joblib."""
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, artifact_path)
        return artifact_path

    @classmethod
    def load(cls, artifact_path: Path) -> "InverterAnomalyDetector":
        """Load a previously saved InverterAnomalyDetector artifact."""
        detector = joblib.load(artifact_path)
        if not isinstance(detector, cls):
            raise TypeError(f"Expected InverterAnomalyDetector artifact, got {type(detector)}")
        return detector
