"""Leakage-free causal feature engineering and training-only inverter baseline transformer."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

CAUSAL_BASE_COLUMNS: tuple[str, ...] = (
    "dc_power",
    "ac_power",
    "daily_yield",
    "total_yield",
    "ambient_temperature",
    "module_temperature",
    "irradiation",
)

ANOMALY_MODEL_FEATURES: tuple[str, ...] = (
    "ac_power",
    "irradiation",
    "ambient_temperature",
    "module_temperature",
    "temp_delta",
    "hour_sin",
    "hour_cos",
    "is_daylight",
    "is_weather_missing",
    "ac_power_roll_mean_4",
    "ac_power_roll_std_4",
    "dc_power_roll_std_4",
    "irradiation_roll_mean_4",
    "ac_power_diff_1",
    "ac_power_baseline_dev",
    "ac_power_baseline_ratio",
    "dc_ac_ratio_baseline_dev",
    "efficiency_ratio_vs_baseline",
    "dc_power_train_inv_z",
    "ac_power_train_inv_z",
)


def build_causal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal, inverter-bounded features without any future data leakage."""
    if df.empty:
        return df.copy()

    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)
    work["plant_id"] = work["plant_id"].astype(str)
    work["inverter_id"] = work["inverter_id"].astype(str)

    # Preserve original row order index if caller expects it, but sort chronologically per inverter for causal rolling.
    work["_orig_order"] = np.arange(len(work))
    work = work.sort_values(["plant_id", "inverter_id", "timestamp", "_orig_order"]).reset_index(
        drop=True
    )

    hour_float = work["timestamp"].dt.hour + (work["timestamp"].dt.minute / 60.0)
    work["hour_of_day"] = work["timestamp"].dt.hour.astype(int)
    work["hour_sin"] = np.sin(2.0 * np.pi * hour_float / 24.0)
    work["hour_cos"] = np.cos(2.0 * np.pi * hour_float / 24.0)

    work["is_weather_missing"] = (
        work["irradiation"].isna()
        | work["ambient_temperature"].isna()
        | work["module_temperature"].isna()
    ).astype(int)

    work["is_daylight"] = np.where(
        work["irradiation"].notna(),
        work["irradiation"] >= 0.02,
        (work["hour_of_day"] >= 6) & (work["hour_of_day"] < 19),
    ).astype(int)

    work["temp_delta"] = work["module_temperature"] - work["ambient_temperature"]

    # DC/AC ratio is only defined when AC generation is meaningful (> 1.0) and DC >= 0.
    valid_ratio = (work["ac_power"] >= 1.0) & (work["dc_power"] >= 0.0)
    work["dc_ac_ratio"] = np.where(
        valid_ratio, work["dc_power"] / work["ac_power"].replace(0.0, np.nan), np.nan
    )

    valid_eff = work["irradiation"].notna() & (work["irradiation"] >= 0.05) & (work["ac_power"] >= 0.0)
    work["ac_per_irradiance"] = np.where(
        valid_eff, work["ac_power"] / work["irradiation"].replace(0.0, np.nan), np.nan
    )

    # Strictly causal rolling windows (center=False) grouped per (plant_id, inverter_id) so boundaries never mix.
    grouped = work.groupby(["plant_id", "inverter_id"], sort=False)

    work["ac_power_roll_mean_4"] = grouped["ac_power"].transform(
        lambda s: s.rolling(window=4, min_periods=1).mean()
    )
    work["ac_power_roll_std_4"] = grouped["ac_power"].transform(
        lambda s: s.rolling(window=4, min_periods=1).std(ddof=0).fillna(0.0)
    )
    work["dc_power_roll_mean_4"] = grouped["dc_power"].transform(
        lambda s: s.rolling(window=4, min_periods=1).mean()
    )
    work["dc_power_roll_std_4"] = grouped["dc_power"].transform(
        lambda s: s.rolling(window=4, min_periods=1).std(ddof=0).fillna(0.0)
    )
    work["irradiation_roll_mean_4"] = grouped["irradiation"].transform(
        lambda s: s.rolling(window=4, min_periods=1).mean()
    )
    work["ac_power_diff_1"] = grouped["ac_power"].transform(lambda s: s.diff().fillna(0.0))

    work = work.sort_values(["timestamp", "plant_id", "inverter_id", "_orig_order"]).drop(
        columns=["_orig_order"]
    ).reset_index(drop=True)
    return work


@dataclass
class InverterBaselineTransformer:
    """Learns per-inverter and per-plant baselines strictly from training data."""

    inverter_hour_ac_baseline: dict[tuple[str, str, int], float] = field(default_factory=dict)
    inverter_day_ac_baseline: dict[tuple[str, str], float] = field(default_factory=dict)
    inverter_dc_ac_ratio_baseline: dict[tuple[str, str], float] = field(default_factory=dict)
    plant_dc_ac_ratio_baseline: dict[str, float] = field(default_factory=dict)
    inverter_eff_baseline: dict[tuple[str, str], float] = field(default_factory=dict)
    inverter_power_stats: dict[tuple[str, str], dict[str, float]] = field(default_factory=dict)
    global_dc_ac_ratio_fallback: float = 1.0
    fitted: bool = False

    def fit(self, train_df: pd.DataFrame) -> "InverterBaselineTransformer":
        """Fit all operational baselines exclusively on training records."""
        work = train_df.copy()
        work["plant_id"] = work["plant_id"].astype(str)
        work["inverter_id"] = work["inverter_id"].astype(str)

        self.inverter_hour_ac_baseline = {}
        self.inverter_day_ac_baseline = {}
        self.inverter_dc_ac_ratio_baseline = {}
        self.plant_dc_ac_ratio_baseline = {}
        self.inverter_eff_baseline = {}
        self.inverter_power_stats = {}

        # Per-plant DC/AC ratio baseline (isolates Plant 1 vs Plant 2 unit scale differences cleanly).
        active_all = work.loc[work["dc_ac_ratio"].notna(), "dc_ac_ratio"]
        self.global_dc_ac_ratio_fallback = (
            float(active_all.median()) if not active_all.empty else 1.0
        )
        for plant_id, p_df in work.groupby("plant_id"):
            ratios = p_df["dc_ac_ratio"].dropna()
            self.plant_dc_ac_ratio_baseline[str(plant_id)] = (
                float(ratios.median()) if not ratios.empty else self.global_dc_ac_ratio_fallback
            )

        for (plant_id, inv_id), inv_df in work.groupby(["plant_id", "inverter_id"]):
            key = (str(plant_id), str(inv_id))
            day_df = inv_df[inv_df["is_daylight"] == 1]
            self.inverter_day_ac_baseline[key] = (
                float(day_df["ac_power"].median())
                if not day_df.empty
                else float(inv_df["ac_power"].median())
            )

            for hour, h_df in inv_df.groupby("hour_of_day"):
                if len(h_df) >= 3:
                    self.inverter_hour_ac_baseline[(str(plant_id), str(inv_id), int(hour))] = float(
                        h_df["ac_power"].median()
                    )

            ratios = inv_df["dc_ac_ratio"].dropna()
            self.inverter_dc_ac_ratio_baseline[key] = (
                float(ratios.median())
                if len(ratios) >= 5
                else self.plant_dc_ac_ratio_baseline.get(str(plant_id), self.global_dc_ac_ratio_fallback)
            )

            eff = inv_df["ac_per_irradiance"].dropna()
            self.inverter_eff_baseline[key] = float(eff.median()) if not eff.empty else 0.0

            dc_std = float(inv_df["dc_power"].std(ddof=0))
            ac_std = float(inv_df["ac_power"].std(ddof=0))
            self.inverter_power_stats[key] = {
                "dc_mean": float(inv_df["dc_power"].mean()),
                "dc_std": dc_std if dc_std > 1e-6 else 1.0,
                "ac_mean": float(inv_df["ac_power"].mean()),
                "ac_std": ac_std if ac_std > 1e-6 else 1.0,
            }

        self.fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply learned training baselines to any split or live telemetry batch."""
        if not self.fitted:
            raise RuntimeError("InverterBaselineTransformer must be fitted on training data first.")

        work = df.copy()
        work["plant_id"] = work["plant_id"].astype(str)
        work["inverter_id"] = work["inverter_id"].astype(str)

        baseline_ac = np.zeros(len(work), dtype=float)
        baseline_ratio = np.ones(len(work), dtype=float)
        baseline_eff = np.zeros(len(work), dtype=float)
        dc_z = np.zeros(len(work), dtype=float)
        ac_z = np.zeros(len(work), dtype=float)

        plants = work["plant_id"].tolist()
        invs = work["inverter_id"].tolist()
        hours = work["hour_of_day"].tolist()
        dcs = work["dc_power"].tolist()
        acs = work["ac_power"].tolist()

        for i, (pid, inv, hr, dc_v, ac_v) in enumerate(zip(plants, invs, hours, dcs, acs)):
            inv_key = (pid, inv)
            hr_key = (pid, inv, int(hr))
            b_ac = self.inverter_hour_ac_baseline.get(
                hr_key, self.inverter_day_ac_baseline.get(inv_key, 0.0)
            )
            baseline_ac[i] = b_ac
            baseline_ratio[i] = self.inverter_dc_ac_ratio_baseline.get(
                inv_key, self.plant_dc_ac_ratio_baseline.get(pid, self.global_dc_ac_ratio_fallback)
            )
            baseline_eff[i] = self.inverter_eff_baseline.get(inv_key, 0.0)

            p_stats = self.inverter_power_stats.get(inv_key)
            if p_stats is not None:
                dc_z[i] = ((dc_v - p_stats["dc_mean"]) / p_stats["dc_std"]) if pd.notna(dc_v) else 0.0
                ac_z[i] = ((ac_v - p_stats["ac_mean"]) / p_stats["ac_std"]) if pd.notna(ac_v) else 0.0

        work["baseline_ac_power"] = baseline_ac
        work["baseline_dc_ac_ratio"] = baseline_ratio
        work["baseline_ac_per_irradiance"] = baseline_eff
        work["ac_power_baseline_dev"] = work["ac_power"] - work["baseline_ac_power"]
        work["ac_power_baseline_ratio"] = np.where(
            work["baseline_ac_power"] >= 10.0,
            work["ac_power"] / work["baseline_ac_power"].clip(lower=1.0),
            1.0,
        )
        work["dc_ac_ratio_baseline_dev"] = np.where(
            work["dc_ac_ratio"].notna() & (work["baseline_dc_ac_ratio"] > 0.0),
            (work["dc_ac_ratio"] - work["baseline_dc_ac_ratio"])
            / work["baseline_dc_ac_ratio"].clip(lower=1e-3),
            0.0,
        )
        work["efficiency_ratio_vs_baseline"] = np.where(
            work["ac_per_irradiance"].notna() & (work["baseline_ac_per_irradiance"] > 1.0),
            work["ac_per_irradiance"] / work["baseline_ac_per_irradiance"].clip(lower=1.0),
            1.0,
        )
        work["dc_power_train_inv_z"] = dc_z
        work["ac_power_train_inv_z"] = ac_z
        return work

    def to_dict(self) -> dict[str, Any]:
        """Serialize baseline metadata for reporting."""
        return {
            "num_inverters": len(self.inverter_day_ac_baseline),
            "plant_dc_ac_ratio_baseline": self.plant_dc_ac_ratio_baseline,
            "global_dc_ac_ratio_fallback": self.global_dc_ac_ratio_fallback,
        }
