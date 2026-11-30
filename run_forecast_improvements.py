#!/usr/bin/env python3
"""Run the four planned PM2.5 forecasting variants and score the frozen choice."""

import argparse
import hashlib
import json
import platform
import tempfile
import time

import air_quality_project as aq
import run_validation_experiments as reference
from air_quality_project import keras, layers, np, pd, tf

OUTPUT = aq.HERE / "results" / "forecast_improvements"
MODEL = "temporal_transformer"
SETTINGS = reference.SETTINGS
SEEDS = reference.SEEDS
VARIANTS = "ABCD"


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@keras.saving.register_keras_serializable(package="air_quality")
class PM25Changes(layers.Layer):
    def __init__(self, pm25_index, **kwargs):
        super().__init__(**kwargs)
        self.pm25_index = pm25_index

    def call(self, inputs):
        pm = inputs[..., self.pm25_index:self.pm25_index + 1]
        changes = [
            tf.concat([tf.zeros_like(pm[:, :lag]), pm[:, lag:] - pm[:, :-lag]], axis=1)
            for lag in (1, 6)
        ]
        return tf.concat([inputs, *changes], axis=-1)

    def get_config(self):
        return {**super().get_config(), "pm25_index": self.pm25_index}


def build_model(variant, data, rate):
    features = len(data["feature_names"])
    stations = len(data["stations"])
    pm = data["pm25_index"]
    if variant == "A":
        return aq.build_transformer_model(
            stations, features, pm, SETTINGS["model_dim"], SETTINGS["num_heads"],
            SETTINGS["ff_dim"], SETTINGS["temporal_blocks"], SETTINGS["spatial_blocks"],
            SETTINGS["dropout"], rate, False, MODEL,
        )

    inputs = keras.Input((aq.INPUT_HOURS, stations, features), name="history")
    history = PM25Changes(pm, name="pm25_changes")(inputs) if variant in "CD" else inputs
    station_history = layers.Permute((2, 1, 3), name="stations_first")(history)
    encoder = aq.build_temporal_encoder(
        int(history.shape[-1]), SETTINGS["model_dim"], SETTINGS["num_heads"],
        SETTINGS["ff_dim"], SETTINGS["temporal_blocks"], SETTINGS["dropout"],
    )
    if variant in "BD":
        last_hour = layers.Cropping1D((aq.INPUT_HOURS - 1, 0))(
            encoder.get_layer("temporal_output_norm").output
        )
        encoder = keras.Model(encoder.input, layers.Flatten()(last_hour), name=encoder.name)

    contexts = layers.TimeDistributed(encoder, name="shared_station_encoding")(station_history)
    corrections = layers.Dense(
        aq.FORECAST_HOURS, kernel_initializer="zeros", bias_initializer="zeros",
        name="station_forecast_corrections",
    )(contexts)
    corrections = layers.Permute((2, 1), name="forecast_corrections")(corrections)
    persistence = aq.LastValueForecast(pm, aq.FORECAST_HOURS, name="last_value_baseline")(inputs)
    outputs = layers.Add(name="forecast")([persistence, corrections])
    return aq.compile_model(keras.Model(inputs, outputs, name=MODEL), rate)


def smoke_test(data, rate):
    sample = np.zeros((1, aq.INPUT_HOURS, 2, 1), dtype=np.float32)
    sample[0, :, 0, 0] = np.arange(aq.INPUT_HOURS)
    changes = PM25Changes(0)(sample).numpy()[0, :, :, 1:]
    for channel, lag in enumerate((1, 6)):
        np.testing.assert_array_equal(changes[:lag, 0, channel], 0)
        np.testing.assert_array_equal(changes[lag:, 0, channel], lag)
    np.testing.assert_array_equal(changes[:, 1, :], 0)

    indices = list(range(len(data["feature_names"])))
    pm = data["pm25_index"]
    dataset = aq.make_window_dataset(data["train"][:100], indices, pm, 2, 1, False)
    inputs, targets = next(iter(dataset))
    np.testing.assert_array_equal(inputs[0], data["train"][:aq.INPUT_HOURS])
    np.testing.assert_array_equal(targets[0], data["train"][aq.INPUT_HOURS:aq.TOTAL_WINDOW, :, pm])
    persistence = np.repeat(inputs.numpy()[:, -1:, :, pm], aq.FORECAST_HOURS, axis=1)
    with tempfile.TemporaryDirectory() as temporary:
        for variant in VARIANTS:
            keras.backend.clear_session()
            aq.set_reproducibility(SEEDS[0])
            model = build_model(variant, data, rate)
            np.testing.assert_allclose(model(inputs, training=False), persistence)
            assert np.isfinite(model.train_on_batch(inputs, targets)).all()
            checkpoint = f"{temporary}/{variant}.keras"
            model.save(checkpoint)
            restored = keras.models.load_model(checkpoint)
            np.testing.assert_allclose(
                restored(inputs, training=False), model(inputs, training=False), atol=1e-6
            )
            print(f"Variant {variant} passed the training and reload check.", flush=True)


def paths(variant, seed, rate):
    if variant == "A":
        name = f"validation_{MODEL}_lr{rate:g}_seed{seed}"
        directory = reference.OUTPUT / name
    else:
        name = f"improvement_{variant}_lr{rate:g}_seed{seed}"
        directory = OUTPUT / name
    return directory, aq.MODELS_DIR / name / f"{MODEL}.keras"


def validation_metrics(variant, seed, rate, truth, threshold):
    directory, checkpoint = paths(variant, seed, rate)
    record = read_json(directory / "record.json")
    history = pd.read_csv(directory / f"{MODEL}_history.csv")
    assert checkpoint.is_file()
    assert record["seed"] == seed and record["learning_rate"] == rate
    assert record["settings"] == SETTINGS and record["evaluation_split"] == "validation"
    with np.load(directory / "validation_predictions.npz") as saved:
        predictions = saved["predictions"]
    assert predictions.shape == truth.shape == (4321, 24, 12)
    assert np.isfinite(predictions).all()
    scores = aq.metric_summary(variant, truth, predictions, threshold)
    for metric in ("mae", "rmse", "high_pollution_mae"):
        np.testing.assert_allclose(scores[metric], record[metric], rtol=0, atol=0.001)
    assert record["best_epoch"] == int(history[SETTINGS["monitor"]].argmin()) + 1
    assert record["epochs_run"] == len(history)
    return scores, predictions


def fit_variant(variant, seed, rate, data, to_original, truth, threshold, metadata):
    directory, checkpoint = paths(variant, seed, rate)
    record_path = directory / "record.json"
    settings = {
        **metadata, "variant": variant, "seed": seed, "learning_rate": rate,
        "settings": SETTINGS, "evaluation_split": "validation", "stations": data["stations"],
    }
    if record_path.exists():
        previous = read_json(record_path)
        if any(previous[key] != value for key, value in settings.items()):
            raise RuntimeError(f"Settings differ from the completed run in {directory}")
        if previous["checkpoint_sha256"] != digest(checkpoint):
            raise RuntimeError(f"Checkpoint differs from the completed run in {directory}")
        for label, count in (("horizon", 24), ("station", 12)):
            assert len(pd.read_csv(directory / f"{label}_metrics.csv")) == count
        validation_metrics(variant, seed, rate, truth, threshold)
        return

    directory.mkdir(parents=True, exist_ok=True)
    keras.backend.clear_session()
    aq.set_reproducibility(seed)
    print(f"Training variant {variant}, seed {seed}, learning rate {rate:g}", flush=True)
    model = build_model(variant, data, rate)
    indices = list(range(len(data["feature_names"])))
    started = time.perf_counter()
    history, scaled = aq.train_neural_model(
        MODEL, model, data, indices, SETTINGS["batch_size"], SETTINGS["train_stride"],
        SETTINGS["epochs"], SETTINGS["patience"], directory, seed=seed,
        evaluation_split="validation", monitor=SETTINGS["monitor"],
    )
    prediction = to_original(scaled)
    assert prediction.shape == truth.shape == (4321, 24, 12)
    scores = aq.metric_summary(variant, truth, prediction, threshold)
    np.savez_compressed(directory / "validation_predictions.npz", predictions=prediction)
    horizons, stations = aq.detailed_metrics(variant, truth, prediction, data["stations"])
    pd.DataFrame(horizons).to_csv(directory / "horizon_metrics.csv", index=False)
    pd.DataFrame(stations).to_csv(directory / "station_metrics.csv", index=False)
    write_json(record_path, {
        **settings, **scores, "checkpoint_sha256": digest(checkpoint),
        "seconds": time.perf_counter() - started,
        "epochs_run": len(history["loss"]),
        "best_epoch": int(np.argmin(history[SETTINGS["monitor"]]) + 1),
    })
    validation_metrics(variant, seed, rate, truth, threshold)
    print(f"Variant {variant}, seed {seed}, validation MAE {scores['mae']:.3f}", flush=True)


def freeze_selection(rate, data, raw, to_original, truth, threshold):
    rows = []
    observed_errors = {}
    observed = raw.pivot(index="timestamp", columns="station", values="PM2.5")
    observed = observed.reindex(index=data["validation_times"], columns=data["stations"])
    mask, _, _ = aq.get_targets_and_baselines(observed.notna().to_numpy()[..., None], 0)

    for variant in VARIANTS:
        for seed in SEEDS:
            scores, prediction = validation_metrics(variant, seed, rate, truth, threshold)
            rows.append({"seed": seed, **scores})
            observed_errors[variant, seed] = float(np.abs(prediction[mask] - truth[mask]).mean())

    runs = pd.DataFrame(rows).rename(columns={"model": "variant"})
    paired = runs.pivot(index="variant", columns="seed", values="mae")
    differences = paired - paired.loc["A"]
    summary = runs.groupby("variant").agg(
        mean_mae=("mae", "mean"), sample_sd_mae=("mae", "std"),
        mean_rmse=("rmse", "mean"), mean_high_pollution_mae=("high_pollution_mae", "mean"),
    )
    summary["paired_wins"] = (differences < 0).sum(axis=1)
    summary["qualifies"] = (
        (summary.mean_mae <= 0.99 * summary.loc["A", "mean_mae"]) & (summary.paired_wins >= 2)
    )
    qualified = summary.loc[summary.qualifies, "mean_mae"].sort_index()
    choice = qualified.idxmin() if len(qualified) else "A"
    # Check that the two representative checkpoints reproduce their saved scores.
    indices = list(range(len(data["feature_names"])))
    windows = aq.make_window_dataset(
        data["validation"], indices, data["pm25_index"], SETTINGS["batch_size"], 1, False
    )
    inputs = windows.map(lambda history, targets: history)
    for variant in dict.fromkeys(("A", choice)):
        directory, checkpoint = paths(variant, SEEDS[0], rate)
        model = keras.models.load_model(checkpoint, compile=False)
        predicted = to_original(model.predict(inputs, verbose=0))
        with np.load(directory / "validation_predictions.npz") as saved:
            np.testing.assert_allclose(predicted, saved["predictions"], rtol=1e-5, atol=1e-3)

    diagnostic = {variant: {str(seed): observed_errors[variant, seed] for seed in SEEDS}
                  for variant in dict.fromkeys(("A", choice))}
    observed_difference = float(np.mean(list(diagnostic[choice].values()))
                                - np.mean(list(diagnostic["A"].values())))
    selection = {
        "variant": choice, "learning_rate": rate, "representative_seed": SEEDS[0],
        "validation_scores": summary.to_dict(orient="index"),
        "paired_mae_differences": differences.to_dict(orient="index"),
        "representative_checkpoint_sha256": {
            variant: digest(paths(variant, SEEDS[0], rate)[1]) for variant in VARIANTS
        },
        "lstm_reference": pd.read_csv(
            reference.OUTPUT / "repeatability_summary.csv"
        ).set_index("model").loc["lstm"].to_dict(),
        "observed_validation_targets": int(mask.sum()),
        "observed_target_mae": diagnostic,
        "observed_target_mean_mae_change": observed_difference,
        "observed_target_reversal": choice != "A" and observed_difference > 0,
    }
    frozen = OUTPUT / "frozen_selection.json"
    if frozen.exists() and read_json(frozen) != json.loads(json.dumps(selection)):
        raise RuntimeError("The calculated selection differs from the frozen choice")
    runs.to_csv(OUTPUT / "validation_runs.csv", index=False)
    summary.to_csv(OUTPUT / "validation_summary.csv")
    differences.to_csv(OUTPUT / "paired_mae_differences.csv")
    write_json(frozen, selection)
    print(summary.to_string(), flush=True)
    print(f"Frozen choice: {choice}", flush=True)


def evaluate_frozen(data, to_original, threshold):
    selection = read_json(OUTPUT / "frozen_selection.json")
    choice = selection["variant"]
    rate = selection["learning_rate"]
    seed = selection["representative_seed"]
    directory = OUTPUT / "frozen_evaluation"
    if (directory / "verification.json").exists():
        for filename, expected in read_json(directory / "verification.json")["sha256"].items():
            assert digest(directory / filename) == expected
        print(pd.read_csv(directory / "test_comparison.csv").to_string(index=False))
        return

    indices = list(range(len(data["feature_names"])))
    dataset = aq.make_window_dataset(data["test"], indices, data["pm25_index"], 64, 1, False)
    inputs = dataset.map(lambda history, targets: history)
    targets, persistence, _ = aq.get_targets_and_baselines(data["test"], data["pm25_index"])
    truth = to_original(targets)
    assert truth.shape == (4249, 24, 12)
    predictions = {"persistence": to_original(persistence)}

    for variant in dict.fromkeys(("A", choice)):
        _, checkpoint = paths(variant, seed, rate)
        assert digest(checkpoint) == selection["representative_checkpoint_sha256"][variant]
        model = keras.models.load_model(checkpoint, compile=False)
        predictions[variant] = to_original(model.predict(inputs, verbose=0))

    directory.mkdir(exist_ok=True)
    rows, horizons = [], []
    for name, prediction in predictions.items():
        assert prediction.shape == truth.shape and np.isfinite(prediction).all()
        scores = aq.metric_summary(name, truth, prediction, threshold)
        by_hour, _ = aq.detailed_metrics(name, truth, prediction, data["stations"])
        np.testing.assert_allclose(np.mean([row["mae"] for row in by_hour]), scores["mae"], atol=0.001)
        rows.append({"comparison": "frozen", **scores})
        horizons.extend(row for row in by_hour if row["forecast_hour"] in (1, 6, 12, 24))

    comparison = pd.DataFrame(rows)
    control = comparison.loc[comparison.model == "A", "mae"].item()
    historical = pd.read_csv(aq.HERE / "results/full/metrics.csv").drop(
        columns=["mae_improvement_vs_seasonal_percent"]
    )
    historical.insert(0, "comparison", "historical full run")
    comparison = pd.concat([comparison, historical], ignore_index=True)
    comparison["mae_reduction_vs_matched_control_percent"] = 100 * (1 - comparison.mae / control)
    comparison.to_csv(directory / "test_comparison.csv", index=False)
    pd.DataFrame(horizons).to_csv(directory / "test_selected_hours.csv", index=False)
    np.savez_compressed(directory / "test_predictions.npz", targets=truth, **predictions)
    filenames = ("test_comparison.csv", "test_selected_hours.csv", "test_predictions.npz")
    write_json(directory / "verification.json", {
        "passed": True, "prediction_shape": list(truth.shape), "selected_variant": choice,
        "historical_test_period": True,
        "sha256": {filename: digest(directory / filename) for filename in filenames},
    })
    print(comparison.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("validation", "freeze", "frozen-evaluation", "smoke"),
                        default="validation")
    parser.add_argument("--variant", choices=tuple(VARIANTS))
    parser.add_argument("--seed", choices=SEEDS, type=int)
    args = parser.parse_args()
    if args.stage != "validation" and (args.variant or args.seed):
        parser.error("--variant and --seed apply only to validation")

    raw = aq.load_raw_data()
    data = aq.prepare_data(raw)
    pm = data["pm25_index"]
    mean, std = float(data["means"][pm]), float(data["stds"][pm])

    def to_original(values):
        return aq.invert_pm25(values, mean, std)

    threshold = float(np.percentile(to_original(data["train"][:, :, pm]), 90))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "frozen-evaluation":
        evaluate_frozen(data, to_original, threshold)
        return

    del data["test"], data["test_times"]
    if args.stage == "smoke":
        smoke_test(data, 0.001)
        return

    assert read_json(reference.OUTPUT / "verification.json")["passed"]
    rate = read_json(reference.OUTPUT / "selected_settings.json")[MODEL]
    targets, _, _ = aq.get_targets_and_baselines(data["validation"], pm)
    truth = to_original(targets)
    if args.stage == "freeze":
        freeze_selection(rate, data, raw, to_original, truth, threshold)
        return

    metadata = {
        "python": platform.python_version(), "os": platform.platform(),
        "machine": platform.machine(),
        "devices": [device.name for device in tf.config.list_logical_devices()],
        "versions": {"keras": keras.__version__, "tensorflow": tf.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__},
        "code_sha256": digest(aq.HERE / "run_forecast_improvements.py"),
        "training_code_sha256": digest(aq.HERE / "air_quality_project.py"),
    }
    plan = read_json(reference.OUTPUT / "experiment_plan.json")
    assert metadata["versions"] == plan["versions"]
    assert metadata["training_code_sha256"] == plan["training_code_sha256"]
    for variant in args.variant or VARIANTS:
        for seed in [args.seed] if args.seed else SEEDS:
            if variant == "A":
                validation_metrics(variant, seed, rate, truth, threshold)
            else:
                fit_variant(variant, seed, rate, data, to_original, truth, threshold, metadata)


if __name__ == "__main__":
    main()
