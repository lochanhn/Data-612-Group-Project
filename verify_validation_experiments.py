#!/usr/bin/env python3
"""Check saved validation predictions, training histories, and repeat summaries."""

import json
from pathlib import Path

import keras
import numpy as np
import pandas as pd

import air_quality_project as aq


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "results" / "validation_experiments"


def main():
    plan = json.loads((OUTPUT / "experiment_plan.json").read_text())
    selected = json.loads((OUTPUT / "selected_settings.json").read_text())
    runs = pd.read_csv(OUTPUT / "all_runs.csv")
    summary = pd.read_csv(OUTPUT / "repeatability_summary.csv").set_index("model")
    data = aq.prepare_data(aq.load_raw_data())
    mean = float(data["means"][data["pm25_index"]])
    std = float(data["stds"][data["pm25_index"]])
    targets, _, _ = aq.get_targets_and_baselines(data["validation"], data["pm25_index"])
    truth = aq.invert_pm25(targets, mean, std)
    threshold = float(np.percentile(aq.invert_pm25(data["train"][:, :, data["pm25_index"]], mean, std), 90))
    if len(runs) != 16 or runs.duplicated(["model", "learning_rate", "seed"]).any():
        raise RuntimeError("Expected 8 setting comparisons plus 8 additional seed runs")

    for row in runs.itertuples():
        run_name = f"validation_{row.model}_lr{row.learning_rate:g}_seed{row.seed}"
        directory = OUTPUT / run_name
        prediction = np.load(directory / "validation_predictions.npz")["predictions"]
        assert prediction.shape == truth.shape and np.isfinite(prediction).all()
        actual = aq.metric_summary(row.model, truth, prediction, threshold)
        for key in ["mae", "rmse", "high_pollution_mae"]:
            np.testing.assert_allclose(actual[key], getattr(row, key), rtol=1e-6)
        history = pd.read_csv(directory / f"{row.model}_history.csv")
        best = int(history.val_scaled_mae.argmin())
        assert best + 1 == row.best_epoch and len(history) == row.epochs_run
        np.testing.assert_allclose(actual["mae"], history.val_scaled_mae.min() * std, rtol=1e-5)
        record = json.loads((directory / "record.json").read_text())
        assert record["evaluation_split"] == "validation"

    for name in plan["models"]:
        group = runs.loc[(runs.model == name) & (runs.learning_rate == selected[name])]
        assert set(group.seed) == set(plan["seeds"])
        np.testing.assert_allclose(group.mae.mean(), summary.loc[name, "validation_mae_mean"])
        np.testing.assert_allclose(group.mae.std(), summary.loc[name, "validation_mae_std"])

        # Reload a selected checkpoint and verify that it reproduces saved predictions.
        run_name = f"validation_{name}_lr{selected[name]:g}_seed612"
        indices = list(range(len(data["feature_names"])))
        if name == "no_weather":
            indices = [data["feature_names"].index(feature) for feature in aq.POLLUTANT_FEATURES + aq.CALENDAR_FEATURES]
        dataset = aq.make_window_dataset(data["validation"], indices, data["pm25_index"], 64, 1, False)
        model = keras.models.load_model(HERE / "models" / run_name / f"{name}.keras")
        inputs = dataset.map(lambda history, targets: history)
        prediction = aq.invert_pm25(model.predict(inputs, verbose=0), mean, std)
        saved = np.load(OUTPUT / run_name / "validation_predictions.npz")["predictions"]
        np.testing.assert_allclose(prediction, saved, rtol=1e-5, atol=1e-3)

    result = {
        "passed": True, "runs_checked": len(runs), "reloaded_selected_models": len(selected),
        "prediction_shape": list(truth.shape), "evaluation_split": "validation",
        "checks": ["metrics recomputed from saved predictions", "best epoch matches validation MAE",
                   "three seeds per selected model", "repeat summary matches individual runs",
                   "reloaded checkpoints reproduce predictions"],
    }
    (OUTPUT / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
