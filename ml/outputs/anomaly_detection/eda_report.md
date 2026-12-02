# GreenGuard AI — Kaggle Solar Exploratory Data Analysis

## 1. Dataset Overview
- **Total processed records:** 136,476
- **Plants:** 4135001, 4136001
- **Unique inverters:** 44
- **Timestamp range (UTC):** 2020-05-15T00:00:00+00:00 to 2020-06-17T23:45:00+00:00

## 2. Plant Power & Weather Distributions

| Plant ID | Rows | Inverters | DC Power Mean (Max) | AC Power Mean (Max) | Irradiation Mean (Max) | Ambient Temp Mean | Module Temp Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4135001 | 68,778 | 22 | 3147.43 (14471.12) | 307.80 (1410.95) | 0.2323 (1.2217) | 25.56 | 31.24 |
| 4136001 | 67,698 | 22 | 246.70 (1420.93) | 241.28 (1385.42) | 0.2292 (1.0988) | 27.99 | 32.61 |

## 3. Plant 1 vs. Plant 2 DC/AC Scale Investigation

| Plant ID | Active Rows (`ac_power > 10`) | Median `DC / AC` Ratio | Mean `DC / AC` Ratio | P95 `DC / AC` Ratio |
| --- | ---: | ---: | ---: | ---: |
| 4135001 | 36,007 | 10.219322 | 10.230695 | 10.339036 |
| 4136001 | 31,168 | 1.021911 | 1.023417 | 1.034757 |

> **Finding:** Plant 4135001 exhibits a median DC_POWER / AC_POWER ratio near ~10.2 during active generation, whereas Plant 4136001 exhibits a ratio near ~1.02. This reflects a plant-level telemetry unit/scaling difference in the source dataset (e.g., DC_POWER reported in 10x smaller units on Plant 1) rather than a confirmed inverter fault. Original DC_POWER measurements are preserved untouched, and downstream features use per-inverter training baselines so cross-plant models are not distorted.

## 4. Zero-Generation & Day/Night Patterns
- **Zero AC power rows:** 67,613 (49.542%)
- **Daytime zero-generation rows (`irradiation >= 0.15` & `ac_power <= 0.1`):** 3,829
- **Nighttime non-zero AC power (`ac_power > 5.0`):** 2,808
- **Daylight rows:** 69,110 (AC power mean: 542.052496)
- **Nighttime rows:** 67,366 (AC power mean: 0.635869)

## 5. Missing-Value Patterns
- Weather missing counts (`ambient_temperature`, `module_temperature`, `irradiation`): 4 rows (0.0029%).
- Generation telemetry (`dc_power`, `ac_power`, `daily_yield`, `total_yield`): 0 missing rows.

## 6. Per-Inverter Baselines Summary
Computed daytime median AC power, P95 AC power, and daytime zero-generation counts across all 44 inverters (see `eda_report.json` for full table).
