#!/usr/bin/env python3
"""Compare learning rates and repeat selected settings using validation data only."""

import hashlib
import json
from pathlib import Path
import time

import keras
import numpy as np
import pandas as pd

import air_quality_project as aq


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "results" / "validation_experiments"
MODELS = ["lstm", "temporal_transformer", "spatiotemporal_transformer", "no_weather"]
SEEDS = [612, 613, 614]
RATES = [0.001, 0.0005]
SETTINGS = {
    "epochs": 12,
    "batch_size": 64,
    "train_stride": 4,
    "patience": 3,
    "model_dim": 64,
    "num_heads": 4,
    "ff_dim": 128,
    "temporal_blocks": 2,
    "spatial_blocks": 1,
    "lstm_units": 64,
    "dropout": 0.1,
    "monitor": "val_scaled_mae",
}


def train_one(name, rate, seed, data, truth, threshold):
    run_name = f"validation_{name}_lr{rate:g}_seed{seed}"
    run_dir = OUTPUT / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    record_path = run_dir / "record.json"
    if record_path.exists():
        record = json.loads(record_path.read_text())
        if record["settings"] != SETTINGS:
            raise RuntimeError(f"Saved settings differ for {run_name}")
        return record

    keras.backend.clear_session()
    aq.set_reproducibility(seed)
    names = aq.POLLUTANT_FEATURES + aq.CALENDAR_FEATURES if name == "no_weather" else data["feature_names"]
    indices = [data["feature_names"].index(feature) for feature in names]
    pm25_local_index = indices.index(data["pm25_index"])
    if name == "lstm":
        model = aq.build_lstm_model(len(data["stations"]), len(indices), pm25_local_index,
                                    SETTINGS["lstm_units"], SETTINGS["dropout"], rate)
    else:
        model = aq.build_transformer_model(
            len(data["stations"]), len(indices), pm25_local_index,
            SETTINGS["model_dim"], SETTINGS["num_heads"], SETTINGS["ff_dim"],
            SETTINGS["temporal_blocks"], SETTINGS["spatial_blocks"],
            SETTINGS["dropout"], rate, name != "temporal_transformer", name,
        )

    started = time.perf_counter()
    history, scaled = aq.train_neural_model(
        name, model, data, indices, SETTINGS["batch_size"], SETTINGS["train_stride"],
        SETTINGS["epochs"], SETTINGS["patience"], run_dir,
        seed=seed, evaluation_split="validation", monitor=SETTINGS["monitor"],
    )
    prediction = aq.invert_pm25(scaled, float(data["means"][data["pm25_index"]]),
                                float(data["stds"][data["pm25_index"]]))
    if prediction.shape != truth.shape:
        raise RuntimeError(f"Unexpected prediction shape: {prediction.shape}")
    record = {
        "model": name,
        "learning_rate": rate,
        "seed": seed,
        "settings": SETTINGS,
        "evaluation_split": "validation",
        "epochs_run": len(history["loss"]),
        "best_epoch": int(np.argmin(history[SETTINGS["monitor"]]) + 1),
        "seconds": time.perf_counter() - started,
        **aq.metric_summary(name, truth, prediction, threshold),
    }
    np.savez_compressed(run_dir / "validation_predictions.npz", predictions=prediction)
    horizons, stations = aq.detailed_metrics(name, truth, prediction, data["stations"])
    pd.DataFrame(horizons).to_csv(run_dir / "horizon_metrics.csv", index=False)
    pd.DataFrame(stations).to_csv(run_dir / "station_metrics.csv", index=False)
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    print(f"Completed {run_name}: validation MAE {record['mae']:.3f}", flush=True)
    return record


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUTPUT / "experiment_plan.json"
    plan = {
        "models": MODELS, "seeds": SEEDS, "candidate_learning_rates": RATES,
        "settings": SETTINGS,
        "selection_rule": "Lowest validation MAE at seed 612, separately for each model; repeat its rate at seeds 613 and 614.",
        "test_policy": "No test predictions or test scores in this experiment. Original test results already exist and are not an unseen benchmark for further tuning.",
        "versions": {"keras": keras.__version__, "tensorflow": aq.tf.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "training_code_sha256": hashlib.sha256((HERE / "air_quality_project.py").read_bytes()).hexdigest(),
    }
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != plan:
        raise RuntimeError("Experiment plan changed; use a different output directory")
    manifest_path.write_text(json.dumps(plan, indent=2) + "\n")
    data = aq.prepare_data(aq.load_raw_data())
    # Remove test arrays so the experiment cannot accidentally use them.
    del data["test"], data["test_times"]
    mean = float(data["means"][data["pm25_index"]])
    std = float(data["stds"][data["pm25_index"]])
    truth, persistence, seasonal = aq.get_targets_and_baselines(data["validation"], data["pm25_index"])
    truth = aq.invert_pm25(truth, mean, std)
    threshold = float(np.percentile(aq.invert_pm25(data["train"][:, :, data["pm25_index"]], mean, std), 90))
    baselines = [aq.metric_summary(name, truth, aq.invert_pm25(prediction, mean, std), threshold)
                 for name, prediction in [("persistence", persistence), ("seasonal", seasonal)]]
    pd.DataFrame(baselines).to_csv(OUTPUT / "validation_baselines.csv", index=False)

    records = []
    for name in MODELS:
        for rate in RATES:
            records.append(train_one(name, rate, SEEDS[0], data, truth, threshold))
    comparisons = pd.DataFrame([{key: value for key, value in record.items() if key != "settings"} for record in records])
    comparisons.to_csv(OUTPUT / "setting_comparison.csv", index=False)
    chosen = {name: min((record for record in records if record["model"] == name), key=lambda row: row["mae"])["learning_rate"]
              for name in MODELS}
    (OUTPUT / "selected_settings.json").write_text(json.dumps(chosen, indent=2) + "\n")
    for name in MODELS:
        for seed in SEEDS[1:]:
            records.append(train_one(name, chosen[name], seed, data, truth, threshold))

    rows = pd.DataFrame([{key: value for key, value in record.items() if key != "settings"} for record in records])
    rows.to_csv(OUTPUT / "all_runs.csv", index=False)
    repeats = rows.loc[[row.learning_rate == chosen[row.model] for row in rows.itertuples()]]
    summary = repeats.groupby("model").agg(
        seeds=("seed", "count"), validation_mae_mean=("mae", "mean"),
        validation_mae_std=("mae", "std"), validation_mae_min=("mae", "min"),
        validation_mae_max=("mae", "max"), validation_rmse_mean=("rmse", "mean"),
        high_pollution_mae_mean=("high_pollution_mae", "mean"),
    )
    summary.to_csv(OUTPUT / "repeatability_summary.csv")
    print("\nValidation repeatability summary", flush=True)
    print(summary.to_string(), flush=True)


if __name__ == "__main__":
    main()
