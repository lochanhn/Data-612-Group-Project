"""Plot the validation comparisons and report the fixed-weight diagnostic."""
import json

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

import air_quality_project as aq
import run_forecast_improvements as prior

from run_station_gate_experiment import OUT, SEEDS, RATE, target_arrays


def origin_diagnostics():
    raw = aq.load_raw_data()
    data = aq.prepare_data(raw)
    _, observed = target_arrays(data, raw, "validation")
    pm = raw.pivot(index="timestamp", columns="station", values="PM2.5")
    pm = pm.reindex(columns=data["stations"])
    train = pm.reindex(data["train_times"])
    threshold = float(np.nanpercentile(train.diff().abs().to_numpy(), 90))
    validation = pm.reindex(data["validation_times"]).diff().abs().to_numpy()
    changes = validation[aq.INPUT_HOURS - 1:aq.INPUT_HOURS - 1 + len(observed)]
    valid = np.isfinite(changes)
    masks = {"rapid": valid & (changes >= threshold),
             "ordinary": valid & (changes < threshold)}
    rows, stations, bands = [], [], []
    for seed in SEEDS:
        directory, _ = prior.paths("B", seed, RATE)
        with np.load(directory / "validation_predictions.npz") as saved:
            local_error = np.abs(saved["predictions"] - observed)
        with np.load(OUT / f"station_gate_gated_{seed}" / "predictions.npz") as saved:
            gated_error = np.abs(saved["predictions"] - observed)
        with np.load(OUT / f"station_gate_always_spatial_{seed}" / "predictions.npz") as saved:
            spatial_error = np.abs(saved["predictions"] - observed)
        for label, mask in masks.items():
            pairs = np.isfinite(observed) & mask[:, None, :]
            rows.append(dict(seed=seed, group=label, threshold_ug_m3=threshold,
                             origin_station_pairs=int(mask.sum()),
                             excluded_origin_station_pairs=int((~valid).sum()),
                             observed_targets=int(pairs.sum()),
                             local_mae=float(local_error[pairs].mean()),
                             gated_mae=float(gated_error[pairs].mean()),
                             gated_minus_local=float((gated_error[pairs] - local_error[pairs]).mean())))
        for name, error in (("local", local_error), ("gated", gated_error),
                            ("always_spatial", spatial_error)):
            for start, stop in ((1, 6), (7, 12), (13, 24)):
                group = error[:, start-1:stop]
                bands.append(dict(seed=seed, model=name, start_hour=start, end_hour=stop,
                                  mae=float(np.nanmean(group)),
                                  measured_pairs=int(np.isfinite(group).sum())))
            for station, value in zip(data["stations"], np.nanmean(error, axis=(0, 1))):
                stations.append(dict(seed=seed, model=name, station=station, mae=float(value)))
    pd.DataFrame(rows).to_csv(OUT / "validation_change_groups.csv", index=False)
    pd.DataFrame(stations).to_csv(OUT / "validation_stations.csv", index=False)
    pd.DataFrame(bands).to_csv(OUT / "validation_horizon_bands.csv", index=False)


def main():
    horizons = pd.read_csv(OUT / "validation_horizons.csv")
    summary = pd.read_csv(OUT / "validation_summary.csv").set_index("model")
    fixed = pd.read_csv(OUT / "fixed_weight_scores.csv")
    fixed_mae = fixed.pivot(index="seed", columns="model", values="mae")
    fixed_peak = fixed.pivot(index="seed", columns="model", values="peak_mae")
    diagnostics = pd.DataFrame({
        "mae_adaptive_minus_fixed": fixed_mae.adaptive - fixed_mae.fixed_replay,
        "peak_mae_adaptive_minus_fixed": fixed_peak.adaptive - fixed_peak.fixed_replay,
    })
    diagnostics.to_csv(OUT / "fixed_weight_differences.csv")
    selection = json.loads((OUT / "selection.json").read_text())

    fig, ax = plt.subplots(figsize=(8, 4.3), layout="constrained")
    labels = {"persistence": "Persistence", "lstm": "LSTM", "local": "Local Transformer",
              "always_spatial": "Always spatial", "gated": "Adaptive sharing"}
    for model, label in labels.items():
        line = horizons[horizons.model == model].groupby("hour").mae.mean()
        ax.plot(line.index, line.to_numpy(), label=label)
    ax.set(xlabel="Forecast hour", ylabel="Mean absolute error (µg/m³)",
           title="Forecast error on measured validation targets", xlim=(1, 24))
    ax.set_xticks([1, 6, 12, 18, 24])
    ax.legend(frameon=False, ncol=2)
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(OUT / "validation_horizon_mae.png", dpi=170)
    plt.close(fig)

    origin_diagnostics()
    print(summary.to_string())
    print(diagnostics.to_string())
    print(f"Adaptive model qualified for historical scoring: {selection['qualifies']}")


if __name__ == "__main__":
    main()
