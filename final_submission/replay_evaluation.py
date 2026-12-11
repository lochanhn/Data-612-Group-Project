"""Recompute historical forecast errors using saved models and raw observations."""
import argparse
from pathlib import Path

import air_quality_project as aq
from run_station_gate_experiment import score, target_arrays


def predict(data, split, indices, checkpoint):
    windows = aq.make_window_dataset(data[split], indices, data["pm25_index"], 64, 1, False)
    model = aq.keras.models.load_model(checkpoint, compile=False)
    return model.predict(windows.map(lambda inputs, targets: inputs), verbose=0)


def replay_historical(data, raw, all_models):
    truth, observed = target_arrays(data, raw, "test")
    pm = data["pm25_index"]
    mean, std = data["means"][pm], data["stds"][pm]
    all_features = list(range(len(data["feature_names"])))
    names = ["lstm", "spatiotemporal_transformer"]
    if all_models:
        names.extend(["temporal_transformer", "no_weather", "persistence", "previous_day"])
    rows = []
    for name in names:
        print(f"Scoring {name}", flush=True)
        if name in ("persistence", "previous_day"):
            _, persistence, previous_day = aq.get_targets_and_baselines(data["test"], pm)
            scaled = persistence if name == "persistence" else previous_day
        else:
            indices = all_features
            if name == "no_weather":
                indices = [data["feature_names"].index(feature)
                           for feature in aq.POLLUTANT_FEATURES + aq.CALENDAR_FEATURES]
            checkpoint = aq.MODELS_DIR / "full" / f"{name}.keras"
            scaled = predict(data, "test", indices, checkpoint)
        prediction = aq.invert_pm25(scaled, mean, std)
        row = score(name, 612, prediction, truth, observed)
        peak = truth >= 186
        row["all_target_peak_mae"] = float(aq.np.abs(prediction[peak] - truth[peak]).mean())
        rows.append(row)
    table = aq.pd.DataFrame(rows)
    original = aq.pd.read_csv(aq.HERE / "results/full/metrics.csv").set_index("model")
    measured = aq.pd.read_csv(aq.HERE / "results/full/observed_target_metrics.csv",
                              index_col="model")
    for row in table.itertuples():
        name = "seasonal" if row.model == "previous_day" else row.model
        aq.np.testing.assert_allclose(
            [row.all_target_mae, row.all_target_rmse, row.all_target_peak_mae],
            original.loc[name, ["mae", "rmse", "high_pollution_mae"]].astype(float),
            atol=0.02, rtol=0,
        )
        aq.np.testing.assert_allclose(
            [row.mae, row.rmse, row.peak_mae],
            measured.loc[row.model, ["mae", "rmse", "peak_mae"]].astype(float),
            atol=0.02, rtol=0,
        )
    return table


def replay_adaptive_validation(data, raw):
    truth, observed = target_arrays(data, raw, "validation")
    pm = data["pm25_index"]
    mean, std = data["means"][pm], data["stds"][pm]
    indices = list(range(len(data["feature_names"])))
    _, persistence, previous_day = aq.get_targets_and_baselines(data["validation"], pm)
    rows = [score(name, 612, aq.invert_pm25(scaled, mean, std), truth, observed)
            for name, scaled in (("persistence", persistence), ("previous_day", previous_day))]
    for seed in (612, 613, 614):
        checkpoints = {
            "local": f"improvement_B_lr0.001_seed{seed}/temporal_transformer.keras",
            "always_spatial": f"station_gate_always_spatial_{seed}/always_spatial.keras",
            "gated": f"station_gate_gated_{seed}/gated.keras",
            "lstm": f"validation_lstm_lr0.001_seed{seed}/lstm.keras",
        }
        for name, relative_path in checkpoints.items():
            print(f"Scoring {name} (seed {seed})", flush=True)
            scaled = predict(data, "validation", indices, aq.MODELS_DIR / relative_path)
            rows.append(score(name, seed, aq.invert_pm25(scaled, mean, std), truth, observed))
    metrics = ["mae", "rmse", "peak_mae", "all_target_mae"]
    summary = aq.pd.DataFrame(rows).groupby("model")[metrics].mean()
    published = aq.pd.read_csv(aq.HERE / "results/station_gate/validation_summary.csv",
                               index_col="model")
    aq.np.testing.assert_allclose(summary, published.loc[summary.index, metrics], atol=0.02, rtol=0)
    return summary.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--all-models", action="store_true",
                            help="Replay all original historical models and baselines")
    comparison.add_argument("--adaptive-validation", action="store_true",
                            help="Replay the three-seed adaptive sharing validation comparison")
    parser.add_argument("--output", type=Path, help="Optional CSV destination")
    args = parser.parse_args()
    raw = aq.load_raw_data()
    data = aq.prepare_data(raw)
    if args.adaptive_validation:
        table = replay_adaptive_validation(data, raw)
    else:
        table = replay_historical(data, raw, args.all_models)
    print(table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    if args.output:
        table.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
