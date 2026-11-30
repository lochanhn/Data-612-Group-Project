#!/usr/bin/env python3
"""Train and evaluate multi-site PM2.5 forecasting models."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import sys
import urllib.request
import zipfile
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
import tensorflow as tf
from keras import layers


HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
RAW_DIR = DATA_DIR / "raw"
MODELS_DIR = HERE / "models"

DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00501/"
    "PRSA2017_Data_20130301-20170228.zip"
)
ZIP_PATH = RAW_DIR / "beijing_air_quality.zip"
EXTRACT_DIR = RAW_DIR / "beijing_air_quality"

INPUT_HOURS = 72
FORECAST_HOURS = 24
TOTAL_WINDOW = INPUT_HOURS + FORECAST_HOURS
SEED = 612

TRAIN_END = pd.Timestamp("2016-03-01 00:00:00")
VALIDATION_END = pd.Timestamp("2016-09-01 00:00:00")

POLLUTANT_FEATURES = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
WEATHER_FEATURES = ["TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
NUMERIC_FEATURES = POLLUTANT_FEATURES + WEATHER_FEATURES
CALENDAR_FEATURES = [
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
    "year_day_sin",
    "year_day_cos",
]

DISPLAY_NAMES = {
    "persistence": "Persistence",
    "seasonal": "Previous-day seasonal",
    "lstm": "LSTM",
    "temporal_transformer": "Temporal Transformer",
    "spatiotemporal_transformer": "Spatio-temporal Transformer",
    "no_weather": "No-weather model",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=["smoke", "full"],
        default="full",
        help="Smoke mode uses shorter slices and one epoch.",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--train-stride", type=int, default=None)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["lstm", "temporal_transformer", "spatiotemporal_transformer", "no_weather"],
        default=None,
        help="Train only selected neural models. Baselines always run.",
    )
    return parser.parse_args()


def set_reproducibility(seed: int = SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def download_dataset() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if list(EXTRACT_DIR.rglob("PRSA_Data_*.csv")):
        return

    if not ZIP_PATH.exists():
        print(f"Downloading dataset from {DATA_URL}", flush=True)
        urllib.request.urlretrieve(DATA_URL, ZIP_PATH)

    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {ZIP_PATH.name}", flush=True)
    with zipfile.ZipFile(ZIP_PATH) as archive:
        archive.extractall(EXTRACT_DIR)


def load_raw_data() -> pd.DataFrame:
    download_dataset()
    files = sorted(EXTRACT_DIR.rglob("PRSA_Data_*.csv"))
    if len(files) != 12:
        raise RuntimeError(f"Expected 12 station files, found {len(files)}")

    frames = []
    for path in files:
        frame = pd.read_csv(path)
        frame["timestamp"] = pd.to_datetime(
            frame[["year", "month", "day", "hour"]]
        )
        frames.append(frame[["timestamp", "station", *NUMERIC_FEATURES, "wd"]])

    data = pd.concat(frames, ignore_index=True)
    data = data.sort_values(["station", "timestamp"]).reset_index(drop=True)
    if data.duplicated(["timestamp", "station"]).any():
        raise RuntimeError("Duplicate timestamp/station rows were found")
    return data


def prepare_data(raw: pd.DataFrame) -> dict:
    stations = sorted(raw["station"].unique().tolist())
    start = raw["timestamp"].min()
    end = raw["timestamp"].max()
    hourly_index = pd.date_range(start, end, freq="h")

    station_frames = []
    missing_before = {}
    for station in stations:
        frame = raw.loc[raw["station"] == station].set_index("timestamp")
        frame = frame.reindex(hourly_index)
        frame.index.name = "timestamp"
        frame["station"] = station
        missing_before[station] = int(frame[NUMERIC_FEATURES].isna().sum().sum())
        frame[NUMERIC_FEATURES] = frame[NUMERIC_FEATURES].ffill()
        frame["wd"] = frame["wd"].ffill()
        station_frames.append(frame.reset_index())

    data = pd.concat(station_frames, ignore_index=True)
    train_rows = data["timestamp"] < TRAIN_END

    medians = data.loc[train_rows, NUMERIC_FEATURES].median()
    wind_mode = data.loc[train_rows, "wd"].mode().iloc[0]
    data[NUMERIC_FEATURES] = data[NUMERIC_FEATURES].fillna(medians)
    data["wd"] = data["wd"].fillna(wind_mode)

    wind_categories = sorted(data.loc[train_rows, "wd"].astype(str).unique().tolist())
    wind_feature_names = []
    for category in wind_categories:
        name = f"wd_{category}"
        data[name] = (data["wd"].astype(str) == category).astype(np.float32)
        wind_feature_names.append(name)

    hour = data["timestamp"].dt.hour.to_numpy()
    weekday = data["timestamp"].dt.dayofweek.to_numpy()
    year_day = data["timestamp"].dt.dayofyear.to_numpy()
    data["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    data["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    data["weekday_sin"] = np.sin(2 * np.pi * weekday / 7)
    data["weekday_cos"] = np.cos(2 * np.pi * weekday / 7)
    data["year_day_sin"] = np.sin(2 * np.pi * year_day / 365.25)
    data["year_day_cos"] = np.cos(2 * np.pi * year_day / 365.25)

    feature_names = NUMERIC_FEATURES + wind_feature_names + CALENDAR_FEATURES
    tensors = []
    for feature in feature_names:
        pivot = data.pivot(index="timestamp", columns="station", values=feature)
        pivot = pivot.reindex(index=hourly_index, columns=stations)
        tensors.append(pivot.to_numpy(dtype=np.float32))
    values = np.stack(tensors, axis=-1)

    if not np.isfinite(values).all():
        raise RuntimeError("Preprocessed values contain missing or infinite entries")

    time_train = hourly_index < TRAIN_END
    means = np.zeros(len(feature_names), dtype=np.float32)
    stds = np.ones(len(feature_names), dtype=np.float32)
    numeric_indices = [feature_names.index(name) for name in NUMERIC_FEATURES]
    for index in numeric_indices:
        training_values = values[time_train, :, index]
        means[index] = float(training_values.mean())
        std = float(training_values.std())
        stds[index] = std if std > 1e-6 else 1.0

    scaled = (values - means[None, None, :]) / stds[None, None, :]
    pm25_index = feature_names.index("PM2.5")

    train = scaled[hourly_index < TRAIN_END]
    validation = scaled[
        (hourly_index >= TRAIN_END) & (hourly_index < VALIDATION_END)
    ]
    test = scaled[hourly_index >= VALIDATION_END]

    train_times = hourly_index[hourly_index < TRAIN_END]
    validation_times = hourly_index[
        (hourly_index >= TRAIN_END) & (hourly_index < VALIDATION_END)
    ]
    test_times = hourly_index[hourly_index >= VALIDATION_END]

    for name, array in {"train": train, "validation": validation, "test": test}.items():
        if len(array) < TOTAL_WINDOW:
            raise RuntimeError(f"{name} split is too short for a {TOTAL_WINDOW}-hour window")

    return {
        "train": train.astype(np.float32),
        "validation": validation.astype(np.float32),
        "test": test.astype(np.float32),
        "train_times": train_times,
        "validation_times": validation_times,
        "test_times": test_times,
        "stations": stations,
        "feature_names": feature_names,
        "wind_feature_names": wind_feature_names,
        "pm25_index": pm25_index,
        "means": means,
        "stds": stds,
        "missing_before": missing_before,
        "wind_categories": wind_categories,
    }


def limit_for_smoke(data: dict) -> dict:
    limited = dict(data)
    limits = {"train": 1_500, "validation": 700, "test": 700}
    time_keys = {
        "train": "train_times",
        "validation": "validation_times",
        "test": "test_times",
    }
    for split, limit in limits.items():
        limited[split] = data[split][:limit]
        limited[time_keys[split]] = data[time_keys[split]][:limit]
    return limited


def make_window_dataset(
    array: np.ndarray,
    feature_indices: list[int],
    pm25_global_index: int,
    batch_size: int,
    stride: int,
    shuffle: bool,
    seed: int = SEED,
) -> tf.data.Dataset:
    selected = array[:, :, feature_indices]
    pm25_local_index = feature_indices.index(pm25_global_index)
    dataset = keras.utils.timeseries_dataset_from_array(
        data=selected,
        targets=None,
        sequence_length=TOTAL_WINDOW,
        sequence_stride=stride,
        shuffle=shuffle,
        seed=seed,
        batch_size=batch_size,
    )

    def split_window(sequence):
        inputs = sequence[:, :INPUT_HOURS, :, :]
        targets = sequence[:, INPUT_HOURS:, :, pm25_local_index]
        return inputs, targets

    return dataset.map(
        split_window, num_parallel_calls=tf.data.AUTOTUNE
    ).prefetch(tf.data.AUTOTUNE)


@keras.saving.register_keras_serializable(package="AirQuality")
class LearnedPositionEmbedding(layers.Layer):
    def build(self, input_shape):
        self.embedding = self.add_weight(
            name="position_embedding",
            shape=(input_shape[1], input_shape[2]),
            initializer="glorot_uniform",
            trainable=True,
        )

    def call(self, inputs):
        return inputs + self.embedding[None, :, :]


@keras.saving.register_keras_serializable(package="AirQuality")
class StationEmbedding(layers.Layer):
    def build(self, input_shape):
        self.embedding = self.add_weight(
            name="station_embedding",
            shape=(input_shape[1], input_shape[2]),
            initializer="glorot_uniform",
            trainable=True,
        )

    def call(self, inputs):
        return inputs + self.embedding[None, :, :]


@keras.saving.register_keras_serializable(package="AirQuality")
class LastValueForecast(layers.Layer):
    def __init__(self, target_feature_index: int, horizon: int, **kwargs):
        super().__init__(**kwargs)
        self.target_feature_index = target_feature_index
        self.horizon = horizon

    def call(self, inputs):
        last_value = inputs[:, -1, :, self.target_feature_index]
        last_value = keras.ops.expand_dims(last_value, axis=1)
        return keras.ops.repeat(last_value, self.horizon, axis=1)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "target_feature_index": self.target_feature_index,
                "horizon": self.horizon,
            }
        )
        return config


def transformer_block(
    inputs,
    model_dim: int,
    num_heads: int,
    ff_dim: int,
    dropout: float,
    name: str,
):
    normalized = layers.LayerNormalization(epsilon=1e-6, name=f"{name}_attn_norm")(
        inputs
    )
    attention = layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=model_dim // num_heads,
        dropout=dropout,
        name=f"{name}_attention",
    )(normalized, normalized)
    attention = layers.Dropout(dropout, name=f"{name}_attn_dropout")(attention)
    residual = layers.Add(name=f"{name}_attn_add")([inputs, attention])

    normalized = layers.LayerNormalization(epsilon=1e-6, name=f"{name}_ff_norm")(
        residual
    )
    feed_forward = layers.Dense(
        ff_dim, activation="gelu", name=f"{name}_ff_dense_1"
    )(normalized)
    feed_forward = layers.Dropout(dropout, name=f"{name}_ff_dropout")(
        feed_forward
    )
    feed_forward = layers.Dense(model_dim, name=f"{name}_ff_dense_2")(
        feed_forward
    )
    return layers.Add(name=f"{name}_ff_add")([residual, feed_forward])


def build_temporal_encoder(
    num_features: int,
    model_dim: int,
    num_heads: int,
    ff_dim: int,
    temporal_blocks: int,
    dropout: float,
) -> keras.Model:
    inputs = keras.Input((INPUT_HOURS, num_features), name="station_history")
    x = layers.Dense(model_dim, name="input_projection")(inputs)
    x = LearnedPositionEmbedding(name="time_embedding")(x)
    for index in range(temporal_blocks):
        x = transformer_block(
            x, model_dim, num_heads, ff_dim, dropout, f"temporal_{index + 1}"
        )
    x = layers.LayerNormalization(epsilon=1e-6, name="temporal_output_norm")(x)
    outputs = layers.GlobalAveragePooling1D(name="temporal_pooling")(x)
    return keras.Model(inputs, outputs, name="shared_temporal_encoder")


def compile_model(model: keras.Model, learning_rate: float) -> keras.Model:
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=keras.losses.Huber(),
        metrics=[keras.metrics.MeanAbsoluteError(name="scaled_mae")],
    )
    return model


def build_lstm_model(
    num_stations: int,
    num_features: int,
    target_feature_index: int,
    units: int,
    dropout: float,
    learning_rate: float,
) -> keras.Model:
    inputs = keras.Input(
        (INPUT_HOURS, num_stations, num_features), name="history"
    )
    x = layers.Reshape((INPUT_HOURS, num_stations * num_features))(inputs)
    x = layers.LSTM(units, dropout=dropout, name="lstm_encoder")(x)
    x = layers.Dense(
        FORECAST_HOURS * num_stations,
        kernel_initializer="zeros",
        bias_initializer="zeros",
        name="forecast_correction_dense",
    )(x)
    correction = layers.Reshape(
        (FORECAST_HOURS, num_stations), name="forecast_correction"
    )(x)
    baseline = LastValueForecast(
        target_feature_index, FORECAST_HOURS, name="last_value_baseline"
    )(inputs)
    outputs = layers.Add(name="forecast")([baseline, correction])
    return compile_model(keras.Model(inputs, outputs, name="lstm"), learning_rate)


def build_transformer_model(
    num_stations: int,
    num_features: int,
    target_feature_index: int,
    model_dim: int,
    num_heads: int,
    ff_dim: int,
    temporal_blocks: int,
    spatial_blocks: int,
    dropout: float,
    learning_rate: float,
    use_spatial_attention: bool,
    model_name: str,
) -> keras.Model:
    inputs = keras.Input(
        (INPUT_HOURS, num_stations, num_features), name="history"
    )
    station_sequences = layers.Permute((2, 1, 3), name="stations_first")(inputs)
    temporal_encoder = build_temporal_encoder(
        num_features,
        model_dim,
        num_heads,
        ff_dim,
        temporal_blocks,
        dropout,
    )
    contexts = layers.TimeDistributed(
        temporal_encoder, name="shared_station_encoding"
    )(station_sequences)

    if use_spatial_attention:
        contexts = StationEmbedding(name="station_embedding")(contexts)
        for index in range(spatial_blocks):
            contexts = transformer_block(
                contexts,
                model_dim,
                num_heads,
                ff_dim,
                dropout,
                f"spatial_{index + 1}",
            )
        contexts = layers.LayerNormalization(
            epsilon=1e-6, name="spatial_output_norm"
        )(contexts)

    corrections = layers.Dense(
        FORECAST_HOURS,
        kernel_initializer="zeros",
        bias_initializer="zeros",
        name="station_forecast_corrections",
    )(contexts)
    corrections = layers.Permute((2, 1), name="forecast_corrections")(corrections)
    baseline = LastValueForecast(
        target_feature_index, FORECAST_HOURS, name="last_value_baseline"
    )(inputs)
    outputs = layers.Add(name="forecast")([baseline, corrections])
    model = keras.Model(inputs, outputs, name=model_name)
    return compile_model(model, learning_rate)


def get_targets_and_baselines(
    split: np.ndarray,
    pm25_index: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    count = len(split) - TOTAL_WINDOW + 1
    targets = np.stack(
        [
            split[INPUT_HOURS + hour : INPUT_HOURS + hour + count, :, pm25_index]
            for hour in range(FORECAST_HOURS)
        ],
        axis=1,
    )
    last_value = split[
        INPUT_HOURS - 1 : INPUT_HOURS - 1 + count, :, pm25_index
    ]
    persistence = np.repeat(last_value[:, None, :], FORECAST_HOURS, axis=1)
    seasonal = np.stack(
        [
            split[
                INPUT_HOURS - FORECAST_HOURS + hour :
                INPUT_HOURS - FORECAST_HOURS + hour + count,
                :,
                pm25_index,
            ]
            for hour in range(FORECAST_HOURS)
        ],
        axis=1,
    )
    return targets, persistence, seasonal


def invert_pm25(values: np.ndarray, mean: float, std: float) -> np.ndarray:
    return values * std + mean


def metric_summary(
    model_name: str,
    truth: np.ndarray,
    prediction: np.ndarray,
    high_threshold: float,
) -> dict:
    errors = prediction - truth
    absolute_errors = np.abs(errors)
    squared_errors = np.square(errors)
    high_mask = truth >= high_threshold
    return {
        "model": model_name,
        "mae": float(absolute_errors.mean()),
        "rmse": float(np.sqrt(squared_errors.mean())),
        "high_pollution_mae": (
            float(absolute_errors[high_mask].mean()) if high_mask.any() else math.nan
        ),
        "high_pollution_threshold": float(high_threshold),
        "prediction_count": int(truth.shape[0]),
    }


def detailed_metrics(
    model_name: str,
    truth: np.ndarray,
    prediction: np.ndarray,
    stations: list[str],
) -> tuple[list[dict], list[dict]]:
    horizon_rows = []
    for horizon in range(FORECAST_HOURS):
        errors = prediction[:, horizon, :] - truth[:, horizon, :]
        horizon_rows.append(
            {
                "model": model_name,
                "forecast_hour": horizon + 1,
                "mae": float(np.abs(errors).mean()),
                "rmse": float(np.sqrt(np.square(errors).mean())),
            }
        )

    station_rows = []
    for index, station in enumerate(stations):
        errors = prediction[:, :, index] - truth[:, :, index]
        station_rows.append(
            {
                "model": model_name,
                "station": station,
                "mae": float(np.abs(errors).mean()),
                "rmse": float(np.sqrt(np.square(errors).mean())),
            }
        )
    return horizon_rows, station_rows


def save_model_summary(model: keras.Model, path: Path) -> None:
    lines = []
    model.summary(print_fn=lines.append, expand_nested=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def plot_results(
    results_dir: Path,
    metrics: pd.DataFrame,
    horizon_metrics: pd.DataFrame,
    station_metrics: pd.DataFrame,
    histories: dict,
    truth: np.ndarray,
    predictions: dict[str, np.ndarray],
    stations: list[str],
) -> None:
    sns.set_theme(style="whitegrid")
    plots_dir = results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    plot_metrics = metrics.copy()
    plot_horizons = horizon_metrics.copy()
    plot_stations = station_metrics.copy()
    for frame in [plot_metrics, plot_horizons, plot_stations]:
        frame["model"] = frame["model"].map(DISPLAY_NAMES)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.barplot(data=plot_metrics, x="model", y="mae", ax=axes[0], color="#2f7d78")
    sns.barplot(data=plot_metrics, x="model", y="rmse", ax=axes[1], color="#d9824a")
    axes[0].set_title("Test MAE")
    axes[1].set_title("Test RMSE")
    for axis in axes:
        axis.set_xlabel("")
        axis.tick_params(axis="x", rotation=28)
    figure.tight_layout()
    figure.savefig(plots_dir / "model_comparison.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 5))
    sns.lineplot(
        data=plot_horizons,
        x="forecast_hour",
        y="mae",
        hue="model",
        marker="o",
        ax=axis,
    )
    axis.set_title("MAE by Forecast Horizon")
    axis.set_xlabel("Forecast hour")
    axis.set_ylabel("MAE")
    figure.tight_layout()
    figure.savefig(plots_dir / "horizon_mae.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(11, 5))
    sns.barplot(
        data=plot_stations,
        x="station",
        y="mae",
        hue="model",
        ax=axis,
    )
    axis.set_xlabel("")
    axis.tick_params(axis="x", rotation=40)
    axis.legend(
        title="Model",
        loc="upper center",
        bbox_to_anchor=(0.5, 1.18),
        ncol=3,
        frameon=False,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    figure.savefig(plots_dir / "station_mae.png", dpi=180)
    plt.close(figure)

    if histories:
        figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        for model_name, history in histories.items():
            label = DISPLAY_NAMES[model_name]
            axes[0].plot(history["loss"], label=label)
            axes[1].plot(history["val_loss"], label=label)
        axes[0].set_title("Training Loss")
        axes[1].set_title("Validation Loss")
        for axis in axes:
            axis.set_xlabel("Epoch")
            axis.set_ylabel("Huber loss")
            axis.legend(fontsize=8)
        figure.tight_layout()
        figure.savefig(plots_dir / "training_history.png", dpi=180)
        plt.close(figure)

    example_index = int(np.argmax(truth.mean(axis=(1, 2))))
    station_index = int(np.argmax(truth[example_index].mean(axis=0)))
    figure, axis = plt.subplots(figsize=(10, 5))
    hours = np.arange(1, FORECAST_HOURS + 1)
    axis.plot(
        hours,
        truth[example_index, :, station_index],
        color="black",
        linewidth=2.5,
        label="Actual",
    )
    for model_name, prediction in predictions.items():
        axis.plot(
            hours,
            prediction[example_index, :, station_index],
            linewidth=1.5,
            label=DISPLAY_NAMES[model_name],
        )
    axis.set_title(f"Representative High-Pollution Forecast: {stations[station_index]}")
    axis.set_xlabel("Forecast hour")
    axis.set_ylabel("PM2.5")
    axis.legend(ncol=2, fontsize=8)
    figure.tight_layout()
    figure.savefig(plots_dir / "forecast_example.png", dpi=180)
    plt.close(figure)


def train_neural_model(
    name: str,
    model: keras.Model,
    data: dict,
    feature_indices: list[int],
    batch_size: int,
    train_stride: int,
    epochs: int,
    patience: int,
    results_dir: Path,
    seed: int = SEED,
    evaluation_split: str = "test",
    monitor: str = "val_loss",
) -> tuple[dict, np.ndarray]:
    if evaluation_split not in {"validation", "test"}:
        raise ValueError("Evaluation split must be validation or test")
    print(f"\nTraining {name}", flush=True)
    train_dataset = make_window_dataset(
        data["train"],
        feature_indices,
        data["pm25_index"],
        batch_size,
        train_stride,
        True,
        seed=seed,
    )
    validation_dataset = make_window_dataset(
        data["validation"],
        feature_indices,
        data["pm25_index"],
        batch_size,
        1,
        False,
    )
    evaluation_dataset = make_window_dataset(
        data[evaluation_split],
        feature_indices,
        data["pm25_index"],
        batch_size,
        1,
        False,
    )

    model_dir = MODELS_DIR / results_dir.name
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"{name}.keras"
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor=monitor, patience=patience, restore_best_weights=True
        ),
        keras.callbacks.ModelCheckpoint(
            model_path, monitor=monitor, save_best_only=True
        ),
        keras.callbacks.CSVLogger(results_dir / f"{name}_history.csv"),
    ]

    save_model_summary(model, results_dir / f"{name}_summary.txt")
    history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=epochs,
        callbacks=callbacks,
        shuffle=False,
        verbose=2,
    )
    model.save(model_path)

    inputs_only = evaluation_dataset.map(
        lambda inputs, targets: inputs, num_parallel_calls=tf.data.AUTOTUNE
    )
    predictions = model.predict(inputs_only, verbose=0)
    if not np.isfinite(predictions).all():
        raise RuntimeError(f"{name} produced missing or infinite predictions")
    return history.history, predictions


def build_settings(args: argparse.Namespace) -> dict:
    if args.mode == "smoke":
        return {
            "epochs": args.epochs or 1,
            "batch_size": args.batch_size or 32,
            "train_stride": args.train_stride or 4,
            "patience": 1,
            "model_dim": 32,
            "num_heads": 2,
            "ff_dim": 64,
            "temporal_blocks": 1,
            "spatial_blocks": 1,
            "lstm_units": 32,
            "dropout": 0.1,
            "learning_rate": 1e-3,
        }
    return {
        "epochs": args.epochs or 25,
        "batch_size": args.batch_size or 64,
        "train_stride": args.train_stride or 1,
        "patience": 4,
        "model_dim": 64,
        "num_heads": 4,
        "ff_dim": 128,
        "temporal_blocks": 2,
        "spatial_blocks": 1,
        "lstm_units": 64,
        "dropout": 0.1,
        "learning_rate": 1e-3,
    }


def main() -> None:
    args = parse_args()
    set_reproducibility()
    settings = build_settings(args)
    requested_models = args.models or [
        "lstm",
        "temporal_transformer",
        "spatiotemporal_transformer",
        "no_weather",
    ]

    results_dir = HERE / "results" / args.mode
    results_dir.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading and preprocessing the UCI dataset", flush=True)
    data = prepare_data(load_raw_data())
    if args.mode == "smoke":
        data = limit_for_smoke(data)

    all_feature_indices = list(range(len(data["feature_names"])))
    no_weather_names = POLLUTANT_FEATURES + CALENDAR_FEATURES
    no_weather_indices = [
        data["feature_names"].index(name) for name in no_weather_names
    ]

    split_sizes = {
        split: int(len(data[split])) for split in ["train", "validation", "test"]
    }
    window_counts = {
        split: int(len(data[split]) - TOTAL_WINDOW + 1)
        for split in ["train", "validation", "test"]
    }
    effective_training_windows = (
        window_counts["train"] + settings["train_stride"] - 1
    ) // settings["train_stride"]
    metadata = {
        "mode": args.mode,
        "seed": SEED,
        "settings": settings,
        "requested_models": requested_models,
        "stations": data["stations"],
        "feature_names": data["feature_names"],
        "no_weather_feature_names": no_weather_names,
        "wind_categories": data["wind_categories"],
        "split_sizes": split_sizes,
        "window_counts": window_counts,
        "effective_training_windows": effective_training_windows,
        "input_shape": [INPUT_HOURS, len(data["stations"]), len(data["feature_names"])],
        "output_shape": [FORECAST_HOURS, len(data["stations"])],
        "missing_numeric_values_before_imputation": data["missing_before"],
        "training_feature_means": data["means"].tolist(),
        "training_feature_stds": data["stds"].tolist(),
        "versions": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "tensorflow": tf.__version__,
            "keras": keras.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "tensorflow_devices": [device.name for device in tf.config.list_physical_devices()],
    }
    (results_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print(f"Stations: {len(data['stations'])}", flush=True)
    print(f"Features: {len(data['feature_names'])}", flush=True)
    print(f"Split sizes: {split_sizes}", flush=True)
    print(f"Window counts: {window_counts}", flush=True)

    scaled_truth, scaled_persistence, scaled_seasonal = get_targets_and_baselines(
        data["test"], data["pm25_index"]
    )
    pm25_mean = float(data["means"][data["pm25_index"]])
    pm25_std = float(data["stds"][data["pm25_index"]])
    truth = invert_pm25(scaled_truth, pm25_mean, pm25_std)
    high_threshold = float(
        np.percentile(
            invert_pm25(
                data["train"][:, :, data["pm25_index"]], pm25_mean, pm25_std
            ),
            90,
        )
    )

    predictions = {
        "persistence": invert_pm25(scaled_persistence, pm25_mean, pm25_std),
        "seasonal": invert_pm25(scaled_seasonal, pm25_mean, pm25_std),
    }
    histories = {}

    for name in requested_models:
        keras.backend.clear_session()
        set_reproducibility()
        feature_indices = (
            no_weather_indices if name == "no_weather" else all_feature_indices
        )
        num_features = len(feature_indices)
        target_feature_index = feature_indices.index(data["pm25_index"])

        if name == "lstm":
            model = build_lstm_model(
                len(data["stations"]),
                num_features,
                target_feature_index,
                settings["lstm_units"],
                settings["dropout"],
                settings["learning_rate"],
            )
        elif name == "temporal_transformer":
            model = build_transformer_model(
                len(data["stations"]),
                num_features,
                target_feature_index,
                settings["model_dim"],
                settings["num_heads"],
                settings["ff_dim"],
                settings["temporal_blocks"],
                settings["spatial_blocks"],
                settings["dropout"],
                settings["learning_rate"],
                False,
                name,
            )
        else:
            model = build_transformer_model(
                len(data["stations"]),
                num_features,
                target_feature_index,
                settings["model_dim"],
                settings["num_heads"],
                settings["ff_dim"],
                settings["temporal_blocks"],
                settings["spatial_blocks"],
                settings["dropout"],
                settings["learning_rate"],
                True,
                name,
            )

        history, scaled_prediction = train_neural_model(
            name,
            model,
            data,
            feature_indices,
            settings["batch_size"],
            settings["train_stride"],
            settings["epochs"],
            settings["patience"],
            results_dir,
        )
        histories[name] = {key: [float(v) for v in values] for key, values in history.items()}
        predictions[name] = invert_pm25(scaled_prediction, pm25_mean, pm25_std)

    metric_rows = []
    horizon_rows = []
    station_rows = []
    for name, prediction in predictions.items():
        if prediction.shape != truth.shape:
            raise RuntimeError(
                f"Prediction shape for {name} is {prediction.shape}, expected {truth.shape}"
            )
        metric_rows.append(metric_summary(name, truth, prediction, high_threshold))
        model_horizons, model_stations = detailed_metrics(
            name, truth, prediction, data["stations"]
        )
        horizon_rows.extend(model_horizons)
        station_rows.extend(model_stations)

    metrics = pd.DataFrame(metric_rows).sort_values("mae").reset_index(drop=True)
    seasonal_mae = float(metrics.loc[metrics["model"] == "seasonal", "mae"].iloc[0])
    metrics["mae_improvement_vs_seasonal_percent"] = (
        (seasonal_mae - metrics["mae"]) / seasonal_mae * 100
    )
    horizon_metrics = pd.DataFrame(horizon_rows)
    station_metrics = pd.DataFrame(station_rows)

    metrics.to_csv(results_dir / "metrics.csv", index=False)
    horizon_metrics.to_csv(results_dir / "horizon_metrics.csv", index=False)
    station_metrics.to_csv(results_dir / "station_metrics.csv", index=False)
    (results_dir / "histories.json").write_text(
        json.dumps(histories, indent=2), encoding="utf-8"
    )

    plot_results(
        results_dir,
        metrics,
        horizon_metrics,
        station_metrics,
        histories,
        truth,
        predictions,
        data["stations"],
    )

    print("\nFinal test results", flush=True)
    print(metrics.to_string(index=False), flush=True)
    print(f"\nSaved results to {results_dir}", flush=True)


if __name__ == "__main__":
    main()
