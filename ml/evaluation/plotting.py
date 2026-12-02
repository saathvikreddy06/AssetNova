"""Visualization utilities for GreenGuard AI anomaly detection analysis."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def generate_anomaly_plots(
    feature_df: pd.DataFrame,
    anomaly_df: pd.DataFrame,
    threshold: float,
    plots_dir: Path,
) -> list[str]:
    """Generate and save diagnostic PNG plots for EDA and anomaly evaluation."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[str] = []

    merged = feature_df[
        ["timestamp", "plant_id", "inverter_id", "dc_power", "ac_power", "irradiation"]
    ].copy()
    merged["anomaly_score"] = anomaly_df["anomaly_score"].values
    merged["is_anomaly"] = anomaly_df["is_anomaly"].values
    merged["is_rule_anomaly"] = anomaly_df["is_rule_anomaly"].values
    merged["is_statistical_anomaly"] = anomaly_df["is_statistical_anomaly"].values
    merged["split"] = anomaly_df["split"].values
    merged["timestamp"] = pd.to_datetime(merged["timestamp"], utc=True)

    # 1. DC vs AC scale comparison by plant
    fig, ax = plt.subplots(figsize=(8, 5))
    for plant_id, color in [("4135001", "#0f766e"), ("4136001", "#2563eb")]:
        sub = merged[(merged["plant_id"].astype(str) == plant_id) & (merged["ac_power"] > 1.0)]
        if len(sub) > 5000:
            sub = sub.sample(5000, random_state=42)
        if not sub.empty:
            ax.scatter(sub["ac_power"], sub["dc_power"], s=8, alpha=0.35, label=f"Plant {plant_id}", c=color)
    ax.set_title("Plant 1 vs. Plant 2 DC Power vs. AC Power Scale Difference")
    ax.set_xlabel("AC Power")
    ax.set_ylabel("DC Power (Raw Source Units)")
    ax.legend()
    ax.grid(alpha=0.25)
    p1 = plots_dir / "dc_ac_scale_comparison.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_paths.append(str(p1))

    # 2. Anomaly score distribution across validation vs test
    fig, ax = plt.subplots(figsize=(8, 5))
    for split_name, color in [("validation", "#0284c7"), ("test", "#16a34a")]:
        scores = merged.loc[merged["split"] == split_name, "anomaly_score"]
        if not scores.empty:
            ax.hist(scores, bins=50, alpha=0.5, density=True, label=split_name.capitalize(), color=color)
    ax.axvline(threshold, color="#dc2626", linestyle="--", linewidth=1.8, label=f"Threshold ({threshold:.3f})")
    ax.set_title("Isolation Forest Anomaly Score Distribution (Validation vs. Test)")
    ax.set_xlabel("Normalized Anomaly Score [0, 1]")
    ax.set_ylabel("Density")
    ax.legend()
    ax.grid(alpha=0.25)
    p2 = plots_dir / "anomaly_score_distribution.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved_paths.append(str(p2))

    # 3. Top 15 inverters by anomaly rate
    inv_stats = (
        merged.groupby(["plant_id", "inverter_id"], as_index=False)
        .agg(
            total=("is_anomaly", "count"),
            rule_anoms=("is_rule_anomaly", "sum"),
            stat_only_anoms=("is_statistical_anomaly", lambda s: int((s & ~merged.loc[s.index, "is_rule_anomaly"]).sum())),
            anom_rate=("is_anomaly", "mean"),
        )
        .sort_values("anom_rate", ascending=False)
        .head(15)
    )
    if not inv_stats.empty:
        fig, ax = plt.subplots(figsize=(10, 5.5))
        labels = [f"{r.plant_id}:{r.inverter_id[:8]}" for r in inv_stats.itertuples()]
        rule_pct = (inv_stats["rule_anoms"] / inv_stats["total"]) * 100.0
        stat_pct = (inv_stats["stat_only_anoms"] / inv_stats["total"]) * 100.0
        ax.barh(labels[::-1], rule_pct.iloc[::-1], color="#dc2626", label="Rule-Triggered (%)")
        ax.barh(
            labels[::-1],
            stat_pct.iloc[::-1],
            left=rule_pct.iloc[::-1],
            color="#f59e0b",
            label="Statistical-Only (%)",
        )
        ax.set_title("Top 15 Inverters by Total Anomaly Rate (%)")
        ax.set_xlabel("Anomaly Rate (%)")
        ax.legend()
        ax.grid(axis="x", alpha=0.25)
        p3 = plots_dir / "top_inverters_anomaly_rate.png"
        fig.tight_layout()
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        saved_paths.append(str(p3))

    # 4. Timeline for the inverter with most rule anomalies in test/val
    target_inv = (
        merged.groupby("inverter_id")["is_rule_anomaly"].sum().sort_values(ascending=False).index[0]
    )
    inv_df = merged[merged["inverter_id"] == target_inv].sort_values("timestamp")
    if not inv_df.empty:
        fig, ax1 = plt.subplots(figsize=(11, 4.8))
        ax1.plot(inv_df["timestamp"], inv_df["ac_power"], color="#0f766e", linewidth=0.9, label="AC Power")
        anoms = inv_df[inv_df["is_anomaly"]]
        if not anoms.empty:
            ax1.scatter(anoms["timestamp"], anoms["ac_power"], color="#dc2626", s=16, zorder=5, label="Flagged Anomaly")
        ax1.set_title(f"Telemetry & Flagged Anomalies Timeline — Inverter {target_inv}")
        ax1.set_xlabel("Timestamp (UTC)")
        ax1.set_ylabel("AC Power")
        ax1.legend(loc="upper left")
        ax1.grid(alpha=0.25)
        p4 = plots_dir / "sample_inverter_anomaly_timeline.png"
        fig.tight_layout()
        fig.savefig(p4, dpi=150)
        plt.close(fig)
        saved_paths.append(str(p4))

    return saved_paths
