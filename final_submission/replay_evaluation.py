"""Recompute historical forecast errors using saved models and raw observations."""
import argparse
from pathlib import Path

import air_quality_project as aq
from run_station_gate_experiment import score, target_arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-models", action="store_true",
                        help="Include all four original checkpoints and both baselines")
    parser.add_argument("--output", type=Path, help="Optional CSV destination")
    args = parser.parse_args()
    raw = aq.load_raw_data()
    data = aq.prepare_data(raw)
    truth, observed = target_arrays(data, raw, "test")
    pm = data["pm25_index"]
    mean, std = data["means"][pm], data["stds"][pm]
    all_features = list(range(len(data["feature_names"])))
    names = ["lstm", "spatiotemporal_transformer"]
    if args.all_models:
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
            windows = aq.make_window_dataset(data["test"], indices, pm, 64, 1, False)
            checkpoint = aq.MODELS_DIR / "full" / f"{name}.keras"
            model = aq.keras.models.load_model(checkpoint, compile=False)
            scaled = model.predict(windows.map(lambda inputs, targets: inputs), verbose=0)
        rows.append(score(name, 612, aq.invert_pm25(scaled, mean, std), truth, observed))
    table = aq.pd.DataFrame(rows)
    original = aq.pd.read_csv(aq.HERE / "results/full/metrics.csv").set_index("model")
    for row in table.itertuples():
        name = "seasonal" if row.model == "previous_day" else row.model
        aq.np.testing.assert_allclose(row.all_target_mae, original.loc[name, "mae"],
                                     atol=0.02, rtol=0)
    print(table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    if args.output:
        table.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
