import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.models.anomaly_detector import AnomalyDetectionResult, InverterAnomalyDetector  # noqa: E402
from ml.preprocessing.anomaly_features import (  # noqa: E402
    InverterBaselineTransformer,
    build_causal_features,
)


def _make_synthetic_telemetry(num_steps: int = 80) -> pd.DataFrame:
    """Build deterministic two-plant telemetry fixture with normal day/night cycles."""
    start = datetime(2020, 5, 15, 0, 0, tzinfo=timezone.utc)
    rows: list[dict] = []
    for step in range(num_steps):
        ts = start + timedelta(minutes=15 * step)
        hour = ts.hour + ts.minute / 60.0
        irr = max(0.0, float(np.sin((hour - 6.0) * np.pi / 12.0))) if 6 <= hour <= 18 else 0.0
        amb = 22.0 + 8.0 * irr
        mod = amb + 18.0 * irr

        # Plant 1: 10x DC scale relative to AC
        ac_a = 800.0 * irr
        dc_a = ac_a * 10.2
        rows.append(
            {
                "timestamp": ts,
                "plant_id": "4135001",
                "inverter_id": "INV_1",
                "dc_power": dc_a,
                "ac_power": ac_a,
                "daily_yield": 100.0 + step * 5.0,
                "total_yield": 500000.0 + step * 5.0,
                "ambient_temperature": amb,
                "module_temperature": mod,
                "irradiation": irr,
                "dataset_source": "test_fixture",
                "data_quality_flags": "[]",
            }
        )

        # Plant 2: ~1.02x DC scale relative to AC
        ac_b = 600.0 * irr
        dc_b = ac_b * 1.03
        rows.append(
            {
                "timestamp": ts,
                "plant_id": "4136001",
                "inverter_id": "INV_2",
                "dc_power": dc_b,
                "ac_power": ac_b,
                "daily_yield": 80.0 + step * 4.0,
                "total_yield": 9000000.0 + step * 4.0,
                "ambient_temperature": amb + 1.0,
                "module_temperature": mod + 1.0,
                "irradiation": irr,
                "dataset_source": "test_fixture",
                "data_quality_flags": "[]",
            }
        )

    return pd.DataFrame(rows)


def test_feature_generation_and_rolling_inverter_boundaries() -> None:
    """Rolling windows and diffs must never cross (plant_id, inverter_id) boundaries."""
    df = _make_synthetic_telemetry(num_steps=10)
    # Give INV_1 huge power and INV_2 small power at step 0, then verify INV_2 step 0 rolling mean == INV_2 step 0 ac_power
    df.loc[df["inverter_id"] == "INV_1", "ac_power"] = 9999.0
    df.loc[df["inverter_id"] == "INV_2", "ac_power"] = 12.0

    featured = build_causal_features(df)
    inv2_rows = featured[featured["inverter_id"] == "INV_2"].sort_values("timestamp")
    assert inv2_rows["ac_power_roll_mean_4"].iloc[0] == pytest.approx(12.0)
    assert inv2_rows["ac_power_roll_std_4"].iloc[0] == pytest.approx(0.0)
    assert inv2_rows["ac_power_diff_1"].iloc[0] == pytest.approx(0.0)
    assert np.allclose(inv2_rows["ac_power_roll_mean_4"].values, 12.0)


def test_no_future_data_leakage_in_causal_features_and_baselines() -> None:
    """Changing future observations must not alter past engineered features or train baselines."""
    df = _make_synthetic_telemetry(num_steps=40)
    cutoff = df["timestamp"].iloc[40]  # halfway point

    df_mutated = df.copy()
    future_mask = df_mutated["timestamp"] >= cutoff
    df_mutated.loc[future_mask, "ac_power"] = 50000.0
    df_mutated.loc[future_mask, "dc_power"] = 500000.0

    feat_orig = build_causal_features(df)
    feat_mut = build_causal_features(df_mutated)

    past_orig = feat_orig[feat_orig["timestamp"] < cutoff].reset_index(drop=True)
    past_mut = feat_mut[feat_mut["timestamp"] < cutoff].reset_index(drop=True)

    for col in ("ac_power_roll_mean_4", "ac_power_roll_std_4", "ac_power_diff_1", "dc_ac_ratio"):
        np.testing.assert_allclose(
            past_orig[col].fillna(-999).values,
            past_mut[col].fillna(-999).values,
        )

    # Training baseline transformer fitted on past rows must ignore future rows completely.
    b1 = InverterBaselineTransformer().fit(past_orig)
    b2 = InverterBaselineTransformer().fit(past_mut)
    assert b1.inverter_day_ac_baseline == b2.inverter_day_ac_baseline
    assert b1.plant_dc_ac_ratio_baseline == b2.plant_dc_ac_ratio_baseline


def test_training_inference_schema_missing_weather_and_rule_detection(tmp_path: Path) -> None:
    """Verify training, validation tuning, missing weather handling, schema, and persistence."""
    full_df = _make_synthetic_telemetry(num_steps=160)
    train_df = full_df.iloc[:190].copy()
    val_df = full_df.iloc[190:240].copy()
    test_df = full_df.iloc[240:].copy().reset_index(drop=True)

    # Inject a daytime zero-generation anomaly in test_df
    day_idx = test_df[(test_df["inverter_id"] == "INV_1") & (test_df["irradiation"] >= 0.5)].index[0]
    test_df.loc[day_idx, "ac_power"] = 0.0
    test_df.loc[day_idx, "dc_power"] = 0.0

    # Inject missing weather on a test row to ensure graceful handling without crash
    miss_idx = test_df[(test_df["inverter_id"] == "INV_2")].index[0]
    test_df.loc[miss_idx, ["ambient_temperature", "module_temperature", "irradiation"]] = np.nan

    detector = InverterAnomalyDetector(n_estimators=50, max_samples=64, random_state=42)
    detector.fit(train_df)
    tuning = detector.tune_threshold(val_df)
    assert tuning["tuning_split"] == "validation_only"

    results = detector.detect_batch(test_df)

    # Verify explainable schema columns
    expected_cols = {
        "plant_id",
        "inverter_id",
        "timestamp",
        "anomaly_score",
        "is_anomaly",
        "is_statistical_anomaly",
        "is_rule_anomaly",
        "detection_type",
        "severity",
        "triggered_rules",
        "evidence_features",
        "explanation",
        "recommended_action",
        "is_fault_labeled",
    }
    assert expected_cols.issubset(set(results.columns))
    assert (~results["is_fault_labeled"]).all()

    # Verify daytime zero generation triggered rule + explanation
    anom_row = results.iloc[day_idx]
    assert bool(anom_row["is_anomaly"]) is True
    assert "RULE_DAYTIME_ZERO_GENERATION" in json.loads(anom_row["triggered_rules"])
    assert "confirmed" in anom_row["explanation"].lower()

    # Verify missing weather row did not crash and records weather_context_missing=True
    miss_row = results.iloc[miss_idx]
    miss_ev = json.loads(miss_row["evidence_features"])
    assert miss_ev["weather_context_missing"] is True

    # Verify save/load and detect_single API hook
    artifact_path = tmp_path / "detector.joblib"
    detector.save(artifact_path)
    reloaded = InverterAnomalyDetector.load(artifact_path)

    single_res = reloaded.detect_single(test_df.iloc[day_idx].to_dict())
    assert isinstance(single_res, AnomalyDetectionResult)
    assert single_res.is_anomaly is True
    assert "RULE_DAYTIME_ZERO_GENERATION" in single_res.triggered_rules


def test_model_reproducibility() -> None:
    """Two training/inference runs with the same random_state must yield identical scores."""
    full_df = _make_synthetic_telemetry(num_steps=100)
    train_df = full_df.iloc[:120].copy()
    val_df = full_df.iloc[120:160].copy()
    test_df = full_df.iloc[160:].copy()

    d1 = InverterAnomalyDetector(n_estimators=50, max_samples=64, random_state=42)
    d1.fit(train_df)
    d1.tune_threshold(val_df)
    r1 = d1.detect_batch(test_df)

    d2 = InverterAnomalyDetector(n_estimators=50, max_samples=64, random_state=42)
    d2.fit(train_df)
    d2.tune_threshold(val_df)
    r2 = d2.detect_batch(test_df)

    assert d1.threshold == pytest.approx(d2.threshold)
    np.testing.assert_allclose(r1["anomaly_score"].values, r2["anomaly_score"].values)
