"""Deterministic engineering rules for explainable solar inverter anomaly screening."""

from typing import Any

import numpy as np
import pandas as pd

SEVERITY_RANK: dict[str, int] = {
    "none": 0,
    "low": 1,
    "medium": 2,
    "high": 3,
    "critical": 4,
}

RULE_RECOMMENDED_ACTIONS: dict[str, str] = {
    "RULE_DAYTIME_ZERO_GENERATION": (
        "Inspect inverter fault codes, DC/AC breaker status, and grid connection logs; "
        "verify whether planned curtailment occurred."
    ),
    "RULE_SEVERE_UNDERPERFORMANCE": (
        "Compare string currents and check for partial shading, soiling, tripped string fuses, "
        "or inverter derating."
    ),
    "RULE_CONVERSION_RATIO_ANOMALY": (
        "Verify DC/AC telemetry calibration and inspect inverter power electronics / MPPT tracking."
    ),
    "RULE_NIGHTTIME_POWER_ANOMALY": (
        "Check irradiance sensor synchronization and verify inverter standby power/relay state."
    ),
    "RULE_THERMAL_OVERHEAT": (
        "Inspect inverter cooling fans, heatsink airflow, and ambient temperature sensor health."
    ),
    "RULE_NEGATIVE_OR_IMPLAUSIBLE_TELEMETRY": (
        "Audit raw telemetry sensor calibration and communication integrity for negative readings."
    ),
}


def _max_severity(current: str, candidate: str) -> str:
    return candidate if SEVERITY_RANK[candidate] > SEVERITY_RANK[current] else current


def evaluate_deterministic_rules(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Evaluate deterministic engineering rules row-by-row without altering raw data."""
    results: list[dict[str, Any]] = []

    for row in df.to_dict(orient="records"):
        rules: list[str] = []
        reasons: list[str] = []
        severity = "none"

        dc = row.get("dc_power")
        ac = row.get("ac_power")
        dy = row.get("daily_yield")
        ty = row.get("total_yield")
        irr = row.get("irradiation")
        mod_t = row.get("module_temperature")
        temp_delta = row.get("temp_delta")
        is_daylight = int(row.get("is_daylight", 0) or 0)
        is_weather_missing = int(row.get("is_weather_missing", 0) or 0)
        ac_roll = row.get("ac_power_roll_mean_4")
        b_ac = row.get("baseline_ac_power", 0.0)
        b_ratio = row.get("ac_power_baseline_ratio", 1.0)
        dc_ac_dev = row.get("dc_ac_ratio_baseline_dev", 0.0)

        def _is_valid(val: Any) -> bool:
            return val is not None and not (isinstance(val, float) and np.isnan(val))

        # 1. Negative or physically implausible power/yield/irradiation
        neg_fields = [
            name
            for name, val in (
                ("dc_power", dc),
                ("ac_power", ac),
                ("daily_yield", dy),
                ("total_yield", ty),
                ("irradiation", irr),
            )
            if _is_valid(val) and float(val) < 0.0
        ]
        if neg_fields:
            rules.append("RULE_NEGATIVE_OR_IMPLAUSIBLE_TELEMETRY")
            reasons.append(f"Negative telemetry detected in {', '.join(neg_fields)}.")
            severity = _max_severity(severity, "high")

        # 2. Daytime zero generation despite meaningful irradiance
        if _is_valid(irr) and _is_valid(ac) and float(irr) >= 0.15 and float(ac) <= 0.1:
            rules.append("RULE_DAYTIME_ZERO_GENERATION")
            if float(irr) >= 0.40 and _is_valid(ac_roll) and float(ac_roll) <= 1.0:
                reasons.append(
                    f"Sustained zero AC generation (rolling mean {float(ac_roll):.2f}) "
                    f"under high irradiance ({float(irr):.3f})."
                )
                severity = _max_severity(severity, "critical")
            else:
                reasons.append(
                    f"Near-zero AC generation ({float(ac):.2f}) under daytime irradiance ({float(irr):.3f})."
                )
                severity = _max_severity(severity, "high")

        # 3. Severe daytime underperformance vs. training inverter baseline
        elif (
            _is_valid(irr)
            and _is_valid(ac)
            and float(irr) >= 0.25
            and _is_valid(b_ac)
            and float(b_ac) >= 50.0
            and float(ac) > 0.1
            and _is_valid(b_ratio)
            and float(b_ratio) < 0.25
        ):
            rules.append("RULE_SEVERE_UNDERPERFORMANCE")
            reasons.append(
                f"AC power ({float(ac):.2f}) is {float(b_ratio) * 100:.1f}% of inverter hourly "
                f"baseline ({float(b_ac):.2f}) under irradiance {float(irr):.3f}."
            )
            severity = _max_severity(severity, "high" if float(b_ratio) < 0.10 else "medium")

        # 4. DC/AC conversion relationship anomaly vs. inverter training baseline
        if (
            _is_valid(ac)
            and _is_valid(dc)
            and float(ac) >= 20.0
            and float(dc) >= 0.0
            and _is_valid(dc_ac_dev)
            and abs(float(dc_ac_dev)) > 0.35
        ):
            rules.append("RULE_CONVERSION_RATIO_ANOMALY")
            reasons.append(
                f"DC/AC ratio deviates by {float(dc_ac_dev) * 100:.1f}% from inverter baseline."
            )
            severity = _max_severity(severity, "high")

        # 5. Unexpected power generation during nighttime
        if (
            is_daylight == 0
            and is_weather_missing == 0
            and ((_is_valid(ac) and float(ac) > 5.0) or (_is_valid(dc) and float(dc) > 50.0))
        ):
            rules.append("RULE_NIGHTTIME_POWER_ANOMALY")
            reasons.append(
                f"Non-trivial power reported during low/zero irradiance (AC={ac}, DC={dc})."
            )
            severity = _max_severity(severity, "medium")

        # 6. Thermal overheat or extreme module-to-ambient differential
        if is_weather_missing == 0 and (
            (_is_valid(mod_t) and float(mod_t) > 75.0)
            or (_is_valid(temp_delta) and float(temp_delta) > 35.0)
        ):
            rules.append("RULE_THERMAL_OVERHEAT")
            reasons.append(
                f"Elevated thermal reading (module_temp={mod_t}, temp_delta={temp_delta})."
            )
            cand_sev = "high" if (_is_valid(mod_t) and float(mod_t) > 85.0) else "medium"
            severity = _max_severity(severity, cand_sev)

        actions = [RULE_RECOMMENDED_ACTIONS[r] for r in rules if r in RULE_RECOMMENDED_ACTIONS]
        results.append(
            {
                "triggered_rules": rules,
                "rule_severity": severity,
                "rule_reasons": reasons,
                "recommended_actions": actions,
            }
        )

    return results
