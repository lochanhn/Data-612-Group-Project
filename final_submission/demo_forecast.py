#!/usr/bin/env python3
"""Generate a 24-hour forecast from the saved Beijing project models."""

import argparse

import air_quality_project as aq


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--station", default="Gucheng")
    parser.add_argument("--start", default="2017-01-01 00:00",
                        help="First forecast hour in the historical test period")
    args = parser.parse_args()
    checkpoint_dir = aq.MODELS_DIR / "full"
    model_names = ("spatiotemporal_transformer", "lstm")
    for name in model_names:
        if not (checkpoint_dir / f"{name}.keras").is_file():
            parser.exit(1, "Missing checkpoint. Run air_quality_project.py --mode full --train-stride 2 first.\n")

    data = aq.prepare_data(aq.load_raw_data())
    try:
        station = data["stations"].index(args.station)
        start = aq.pd.Timestamp(args.start)
        index = data["test_times"].get_loc(start)
    except (KeyError, ValueError):
        parser.error("Use a known station and an exact hourly timestamp in the test period.")
    if index < aq.INPUT_HOURS or index + aq.FORECAST_HOURS > len(data["test"]):
        parser.error("The timestamp must allow 72 hours of history and 24 forecast hours in the test split.")

    pm = data["pm25_index"]
    mean, std = float(data["means"][pm]), float(data["stds"][pm])
    history = data["test"][index - aq.INPUT_HOURS:index]
    actual = aq.invert_pm25(data["test"][index:index + aq.FORECAST_HOURS, station, pm], mean, std)
    last = aq.invert_pm25(history[-1, station, pm], mean, std)
    forecasts = {}
    for name in model_names:
        model = aq.keras.models.load_model(checkpoint_dir / f"{name}.keras", compile=False)
        scaled = model(history[None], training=False).numpy()
        if scaled.shape != (1, aq.FORECAST_HOURS, len(data["stations"])) or not aq.np.isfinite(scaled).all():
            raise RuntimeError(f"Unexpected predictions from {name}")
        forecasts[name] = aq.invert_pm25(scaled[0, :, station], mean, std)

    transformer = forecasts["spatiotemporal_transformer"]
    lstm = forecasts["lstm"]
    print(f"Station {args.station} | first forecast hour {start} | PM2.5 in µg/m³")
    print(f"Input shape {history.shape} | output from each model ({aq.FORECAST_HOURS}, {len(data['stations'])})")
    print(f"{'Hour':>4} {'Target*':>10} {'Persistence':>12} {'Transformer':>12} {'LSTM':>10}")
    for i in range(aq.FORECAST_HOURS):
        print(f"{i + 1:>4} {actual[i]:>10.1f} {last:>12.1f} {transformer[i]:>12.1f} {lstm[i]:>10.1f}")
    print("*Historical target after preprocessing. Future targets are used only for comparison.")
    print("This window's MAE")
    for name, prediction in [("Persistence", last), ("Transformer", transformer), ("LSTM", lstm)]:
        print(f"  {name:12s} {aq.np.abs(actual - prediction).mean():.2f} µg/m³")


if __name__ == "__main__":
    main()
