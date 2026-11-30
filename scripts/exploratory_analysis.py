#!/usr/bin/env python3
"""Create training-data exploration figures for the interim report."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from air_quality_project import NUMERIC_FEATURES, TRAIN_END, load_raw_data, prepare_data


HERE = Path(__file__).resolve().parents[1]
OUTPUT = HERE / "results" / "eda"


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    raw = load_raw_data()
    training = raw.loc[raw["timestamp"] < TRAIN_END].copy()
    prepared = prepare_data(raw)

    # Explore observed training values; do not use validation or test measurements.
    missing = training[NUMERIC_FEATURES].isna().mean().mul(100)
    monthly_pm25 = training.groupby(
        pd.Grouper(key="timestamp", freq="MS")
    )["PM2.5"].mean()
    station_pm25 = training.pivot(
        index="timestamp", columns="station", values="PM2.5"
    )
    correlations = station_pm25.corr()
    if not np.isfinite(prepared["train"]).all():
        raise RuntimeError("Prepared training data contain missing or infinite values")
    expected_rows = len(prepared["train"]) * len(prepared["stations"])
    if len(training) != expected_rows or not correlations.notna().all().all():
        raise RuntimeError("Training coverage or station correlations are incomplete")

    sns.set_theme(style="whitegrid", font_scale=0.95)
    plt.rcParams.update({"savefig.dpi": 220, "axes.titleweight": "normal"})

    figure, axes = plt.subplots(1, 2, figsize=(11, 3.7))
    positions = np.arange(len(missing))
    axes[0].barh(positions, missing.values, color="#47768b")
    axes[0].set_yticks(positions, missing.index)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, missing.max() * 1.28)
    for position, value in enumerate(missing):
        axes[0].text(value + 0.05, position, f"{value:.2f}%", va="center", fontsize=8)
    axes[0].set_title("Missing values before preprocessing")
    axes[0].set_xlabel("Missing measurements (%)")
    axes[0].grid(axis="y", visible=False)

    axes[1].plot(monthly_pm25.index, monthly_pm25.values, color="#47768b", marker="o", markersize=3)
    axes[1].set_title("Monthly mean PM2.5 across all stations")
    axes[1].set_ylabel(r"PM2.5 ($\mu$g/m$^3$)")
    axes[1].xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    axes[1].tick_params(axis="x", labelrotation=30)
    figure.tight_layout(w_pad=2.4)
    figure.savefig(OUTPUT / "training_data_overview.png")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8.3, 6.1))
    sns.heatmap(
        correlations,
        cmap="Blues",
        vmin=0,
        vmax=1,
        square=True,
        annot=False,
        linewidths=0.25,
        cbar_kws={"label": "Pearson correlation", "shrink": 0.85},
        ax=axis,
    )
    axis.set_title("Hourly PM2.5 relationships between stations", pad=12)
    axis.set_xlabel("")
    axis.set_ylabel("")
    axis.set_xticklabels(axis.get_xticklabels(), rotation=45, ha="right", fontsize=10)
    axis.set_yticklabels(axis.get_yticklabels(), rotation=0, fontsize=10)
    figure.tight_layout()
    figure.savefig(OUTPUT / "training_station_correlations.png")
    plt.close(figure)

    off_diagonal = correlations.to_numpy()[np.triu_indices(len(correlations), k=1)]
    summary = {
        "period_start": str(training["timestamp"].min()),
        "period_end": str(training["timestamp"].max()),
        "training_station_records": int(len(training)),
        "stations": int(training["station"].nunique()),
        "hours_per_station": int(len(station_pm25)),
        "missing_percent_before": {key: float(value) for key, value in missing.items()},
        "missing_numeric_cells_before": int(training[NUMERIC_FEATURES].isna().sum().sum()),
        "nonfinite_training_cells_after": int((~np.isfinite(prepared["train"])).sum()),
        "monthly_pm25_min": float(monthly_pm25.min()),
        "monthly_pm25_max": float(monthly_pm25.max()),
        "station_correlation_min": float(off_diagonal.min()),
        "station_correlation_max": float(off_diagonal.max()),
        "data_basis": "Observed training values; missing observations excluded from means and pairwise correlations.",
    }
    missing.rename("missing_percent").to_csv(OUTPUT / "training_missing_values.csv")
    monthly_pm25.rename("mean_pm25").to_csv(OUTPUT / "training_monthly_pm25.csv")
    correlations.to_csv(OUTPUT / "training_station_correlations.csv")
    (OUTPUT / "eda_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved exploratory figures to {OUTPUT}")


if __name__ == "__main__":
    main()
