"""Compare last-hour Transformers with fixed or learned sharing across stations.

Run after the reference and temporal-variant commands in README.md.
Use --stage historical only after validation has frozen a qualifying gate.
"""
import argparse
import time
from pathlib import Path

import air_quality_project as aq
import run_forecast_improvements as prior
from air_quality_project import keras, layers, np, pd

OUT = aq.HERE / "results" / "station_gate"
SEEDS = prior.SEEDS
CFG = prior.SETTINGS
RATE = 0.001


def build_model(data, variant):
    base = prior.build_model("B", data, RATE)
    local = base.get_layer("shared_station_encoding").output
    spatial = aq.StationEmbedding(name="station_ids")(local)
    spatial = aq.transformer_block(spatial, CFG["model_dim"], CFG["num_heads"],
                                   CFG["ff_dim"], CFG["dropout"], "spatial")
    spatial = layers.LayerNormalization(epsilon=1e-6, name="spatial_context")(spatial)
    context = spatial
    if variant == "gated":
        pair = layers.Concatenate()([local, spatial])
        gate = layers.Dense(1, activation="sigmoid", kernel_initializer="zeros",
                            bias_initializer="zeros", name="station_gate")(pair)
        delta = layers.Subtract()([spatial, local])
        context = layers.Add()([local, layers.Multiply()([gate, delta])])
    correction = base.get_layer("station_forecast_corrections")(context)
    forecast = layers.Add()([base.get_layer("last_value_baseline").output,
                             layers.Permute((2, 1))(correction)])
    return aq.compile_model(keras.Model(base.input, forecast, name=variant), RATE)


def target_arrays(data, raw, split):
    pm = data["pm25_index"]
    measurements = raw.pivot(index="timestamp", columns="station", values="PM2.5")
    measurements = measurements.reindex(index=data[split + "_times"], columns=data["stations"])
    observed, _, _ = aq.get_targets_and_baselines(measurements.to_numpy()[..., None], 0)
    scaled, _, _ = aq.get_targets_and_baselines(data[split], pm)
    truth = aq.invert_pm25(scaled, data["means"][pm], data["stds"][pm])
    mask = np.isfinite(observed)
    np.testing.assert_allclose(truth[mask], observed[mask], atol=0.001)
    return truth, observed


def score(name, seed, prediction, truth, observed):
    assert prediction.shape == truth.shape and np.isfinite(prediction).all()
    mask = np.isfinite(observed)
    peaks = mask & (observed >= 186)
    error = prediction[mask] - observed[mask]
    return dict(model=name, seed=seed, measured_pairs=int(mask.sum()), peak_pairs=int(peaks.sum()),
                mae=float(np.abs(error).mean()), rmse=float(np.sqrt(np.mean(error**2))),
                peak_mae=float(np.abs(prediction[peaks] - observed[peaks]).mean()),
                prediction_count=len(truth), all_target_mae=float(np.abs(prediction - truth).mean()),
                all_target_rmse=float(np.sqrt(np.mean((prediction - truth)**2))))


def settings_record(data):
    return dict(settings=CFG, seeds=SEEDS, learning_rate=RATE, stations=data["stations"],
                hashes={p.name: prior.digest(p) for p in
                        [Path(__file__), Path(prior.__file__), Path(aq.__file__), aq.ZIP_PATH]},
                rule="At least 1% lower mean observed MAE, 2 of 3 paired wins and no worse mean peak MAE against BOTH local and always-spatial.",
                cutoff=186, representative_seed=612)


def validation(data, raw):
    del data["test"], data["test_times"]
    manifest = OUT / "protocol.json"
    settings = settings_record(data)
    if manifest.exists() and prior.read_json(manifest) != settings:
        raise RuntimeError("Protocol changed. Start a separate experiment directory.")
    prior.write_json(manifest, settings)
    truth, observed = target_arrays(data, raw, "validation")
    pm = data["pm25_index"]
    indices = list(range(len(data["feature_names"])))
    rows = []
    horizons = []
    for seed in SEEDS:
        _, persistence, seasonal = aq.get_targets_and_baselines(data["validation"], pm)
        for name, scaled in (("persistence", persistence), ("previous_day", seasonal)):
            pred = aq.invert_pm25(scaled, data["means"][pm], data["stds"][pm])
            rows.append(score(name, seed, pred, truth, observed))
            horizons.extend(horizon_scores(name, seed, pred, observed))
        ref_dir, checkpoint = prior.paths("B", seed, RATE)
        record = prior.read_json(ref_dir / "record.json")
        assert record["checkpoint_sha256"] == prior.digest(checkpoint)
        assert record["training_code_sha256"] == prior.digest(Path(aq.__file__))
        _, prediction = prior.validation_metrics("B", seed, RATE, truth, 186)
        rows.append(score("local", seed, prediction, truth, observed))
        horizons.extend(horizon_scores("local", seed, prediction, observed))
        lstm_dir = prior.reference.OUTPUT / f"validation_lstm_lr0.001_seed{seed}"
        with np.load(lstm_dir / "validation_predictions.npz") as saved:
            rows.append(score("lstm", seed, saved["predictions"], truth, observed))
            horizons.extend(horizon_scores("lstm", seed, saved["predictions"], observed))
        for variant in ("always_spatial", "gated"):
            run = OUT / f"station_gate_{variant}_{seed}"
            run.mkdir(exist_ok=True)
            checkpoint = aq.MODELS_DIR / run.name / f"{variant}.keras"
            result = run / "verified.json"
            if result.exists():
                record = prior.read_json(result)
                assert prior.digest(checkpoint) == record["checkpoint_sha256"]
                with np.load(run / "predictions.npz") as saved:
                    rows.append(score(variant, seed, saved["predictions"], truth, observed))
                    horizons.extend(horizon_scores(variant, seed, saved["predictions"], observed))
                continue
            keras.backend.clear_session()
            aq.set_reproducibility(seed)
            model = build_model(data, variant)
            sample = data["train"][None, :aq.INPUT_HOURS]
            initial = model(sample, training=False).numpy()
            np.testing.assert_allclose(initial, np.repeat(sample[:, -1:, :, pm], 24, axis=1))
            if variant == "gated":
                gate = keras.Model(model.input, model.get_layer("station_gate").output)
                np.testing.assert_array_equal(gate(sample), np.full((1, 12, 1), 0.5))
            started = time.perf_counter()
            history, scaled = aq.train_neural_model(
                variant, model, data, indices, CFG["batch_size"], CFG["train_stride"],
                CFG["epochs"], CFG["patience"], run, seed=seed,
                monitor=CFG["monitor"], evaluation_split="validation")
            prediction = aq.invert_pm25(scaled, data["means"][pm], data["stds"][pm])
            restored = keras.models.load_model(checkpoint, compile=False)
            first = data["validation"][None, :aq.INPUT_HOURS]
            np.testing.assert_allclose(restored(first) * data["stds"][pm] + data["means"][pm],
                                       prediction[:1], atol=0.001)
            scores = score(variant, seed, prediction, truth, observed)
            rows.append(scores)
            horizons.extend(horizon_scores(variant, seed, prediction, observed))
            np.savez_compressed(run / "predictions.npz", predictions=prediction)
            prior.write_json(result, dict(scores=scores, checkpoint_sha256=prior.digest(checkpoint),
                                          parameters=model.count_params(), epochs=len(history["loss"]),
                                          best_epoch=int(np.argmin(history[CFG["monitor"]])) + 1,
                                          seconds=time.perf_counter() - started))
    runs = pd.DataFrame(rows)
    runs.to_csv(OUT / "validation_runs.csv", index=False)
    pd.DataFrame(horizons).to_csv(OUT / "validation_horizons.csv", index=False)
    summary = runs.groupby("model")[["mae", "rmse", "peak_mae", "all_target_mae"]].mean()
    summary.to_csv(OUT / "validation_summary.csv")
    paired = runs.pivot(index="seed", columns="model", values="mae")
    qualifies = all(summary.loc["gated","mae"] <= 0.99 * summary.loc[c,"mae"]
                    and (paired.gated < paired[c]).sum() >= 2
                    and summary.loc["gated","peak_mae"] <= summary.loc[c,"peak_mae"]
                    for c in ("local", "always_spatial"))
    selection = {"qualifies": bool(qualifies), "seed": 612,
                 "paired_mae_difference": (paired.sub(paired.gated, axis=0) * -1).to_dict()}
    prior.write_json(OUT / "selection.json", selection)
    print(summary.to_string(), flush=True)


def horizon_scores(name, seed, prediction, observed):
    mae = np.nanmean(np.abs(prediction - observed), axis=(0, 2))
    return [dict(model=name, seed=seed, hour=hour, mae=float(value))
            for hour, value in enumerate(mae, 1)]


def diagnose(data, raw):
    truth, observed = target_arrays(data, raw, "validation")
    pm = data["pm25_index"]
    std, mean = data["stds"][pm], data["means"][pm]
    indices = list(range(len(data["feature_names"])))
    train = aq.make_window_dataset(data["train"], indices, pm, 64, CFG["train_stride"], False)
    val = aq.make_window_dataset(data["validation"], indices, pm, 64, 1, False)
    rows, station_rows = [], []
    for seed in SEEDS:
        run_name = f"station_gate_gated_{seed}"
        run = OUT / run_name
        checkpoint = aq.MODELS_DIR / run_name / "gated.keras"
        digest = prior.digest(checkpoint)
        assert digest == prior.read_json(run / "verified.json")["checkpoint_sha256"]
        model = keras.models.load_model(checkpoint, compile=False)
        gate = model.get_layer("station_gate").output
        local = model.get_layer("shared_station_encoding").output
        spatial = model.get_layer("spatial_context").output
        head = model.get_layer("station_forecast_corrections")
        baseline = model.get_layer("last_value_baseline").output
        gate_model = keras.Model(model.input, gate)
        train_gates = gate_model.predict(train.map(lambda x, y: x), verbose=0)
        fixed = train_gates.mean(axis=0)
        assert np.all((fixed >= 0) & (fixed <= 1))
        inspect = keras.Model(model.input, [local, spatial, gate, baseline])
        adaptive, stable, gates = [], [], []
        for x, _ in val:
            left, right, weights, last = inspect(x, training=False)
            gates.append(weights.numpy())
            for weight, predictions in ((weights, adaptive), (fixed, stable)):
                context = left + weight * (right - left)
                scaled = head(context).numpy().transpose(0, 2, 1) + last.numpy()
                predictions.append(aq.invert_pm25(scaled, mean, std))
        adaptive = np.concatenate(adaptive)
        stable = np.concatenate(stable)
        with np.load(run / "predictions.npz") as saved:
            np.testing.assert_allclose(adaptive, saved["predictions"], atol=0.001, rtol=0)
        stats = np.percentile(np.concatenate(gates), [10, 50, 90], axis=0)
        for index, station in enumerate(data["stations"]):
            station_rows.append(dict(seed=seed, station=station, train_windows=len(train_gates),
                                     checkpoint_sha256=digest, fixed_weight=fixed[index, 0],
                                     p10=stats[0, index, 0], p50=stats[1, index, 0],
                                     p90=stats[2, index, 0]))
        rows.extend([score("adaptive", seed, adaptive, truth, observed),
                     score("fixed_replay", seed, stable, truth, observed)])
        print(f"Finished fixed-weight diagnostic for seed {seed}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "fixed_weight_scores.csv", index=False)
    pd.DataFrame(station_rows).to_csv(OUT / "fixed_weight_by_station.csv", index=False)


def historical(data, raw):
    if not prior.read_json(OUT / "selection.json")["qualifies"]:
        print("Validation rule did not qualify the gate for historical evaluation.")
        return
    truth, observed = target_arrays(data, raw, "test")
    pm = data["pm25_index"]
    dataset = aq.make_window_dataset(data["test"], list(range(len(data["feature_names"]))),
                                     pm, 64, 1, False).map(lambda x, y: x)
    _, persistence, _ = aq.get_targets_and_baselines(data["test"], pm)
    paths = {"local": prior.paths("B", 612, RATE)[1],
             "lstm": aq.MODELS_DIR / "validation_lstm_lr0.001_seed612/lstm.keras"}
    for name in ("always_spatial", "gated"):
        directory = f"station_gate_{name}_612"
        paths[name] = aq.MODELS_DIR / directory / f"{name}.keras"
        assert prior.digest(paths[name]) == prior.read_json(OUT / directory / "verified.json")["checkpoint_sha256"]
    rows = []
    for name in ["persistence", *paths]:
        scaled = persistence if name == "persistence" else keras.models.load_model(
            paths[name], compile=False).predict(dataset, verbose=0)
        pred = aq.invert_pm25(scaled, data["means"][pm], data["stds"][pm])
        rows.append(score(name, 612, pred, truth, observed))
        for hour in (1, 6, 12, 24):
            rows[-1][f"hour_{hour}_mae"] = float(np.nanmean(np.abs(pred[:,hour-1] - observed[:,hour-1])))
    pd.DataFrame(rows).to_csv(OUT / "historical_comparison.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["validation", "diagnostic", "historical"], default="validation")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    frame = aq.load_raw_data()
    prepared = aq.prepare_data(frame)
    {"validation": validation, "diagnostic": diagnose, "historical": historical}[args.stage](prepared, frame)
