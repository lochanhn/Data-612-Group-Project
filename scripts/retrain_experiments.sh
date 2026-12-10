#!/bin/sh
# Run from a dedicated extracted submission directory with dependencies installed.
set -eu

if [ ! -f air_quality_project.py ] || [ ! -f data/raw/beijing_air_quality.zip ]; then
    echo 'Run this from an extracted source and data archive.' >&2
    exit 1
fi

if [ -d .git ] || [ -e archived_results ]; then
    echo 'Start in a fresh extracted directory to preserve the reference outputs.' >&2
    exit 1
fi

mkdir archived_results
for run in full validation_experiments forecast_improvements station_gate; do
    if [ -d "results/$run" ]; then
        mv "results/$run" archived_results/
    fi
done

python -V
python -m pip freeze
python air_quality_project.py --mode full --train-stride 2
python run_validation_experiments.py
python verify_validation_experiments.py
python run_forecast_improvements.py --stage smoke
python run_forecast_improvements.py
python run_forecast_improvements.py --stage freeze
python run_forecast_improvements.py --stage frozen-evaluation
python run_station_gate_experiment.py
python run_station_gate_experiment.py --stage diagnostic
python -m scripts.summarize_station_gate
python run_station_gate_experiment.py --stage historical
