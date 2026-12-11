# DATA 612 Group Project — Beijing PM2.5 Forecasting

Lochan Hulibele Nagesh, Haneesh Kilaru, and Abhinav Citigori

We use the previous 72 hours of pollution and weather observations to predict hourly PM2.5 over the next 24 hours at 12 Beijing stations. The project compares simple forecasts, an LSTM, a temporal Transformer, and a Transformer with cross-station attention.

## Start here

| Item | File |
|---|---|
| Final report | [PDF](final_submission/Final%20Report/DATA612_Final_Report.pdf) and [Markdown source](final_submission/Final%20Report/final_report.md) |
| Code, data and trained models | [Download the source and data ZIP](https://github.com/lochanhn/Data-612-Group-Project/blob/main/final_submission/Final%20Report/DATA612_Source_and_Data.zip?raw=true) |
| Presentation and demo | [Final PowerPoint with notes](https://github.com/lochanhn/Data-612-Group-Project/blob/main/final_submission/Final%20Presentation/DATA612_Final_21_Slides%20%281%29.pptx) and [demo video](https://github.com/lochanhn/Data-612-Group-Project/blob/main/final_submission/Final%20Presentation/DATA612_Backup_Demo.mp4) in the private team repository |
| Main Python pipeline | [air_quality_project.py](air_quality_project.py) |
| Evaluation evidence | [Historical test](results/full/metrics.csv), [measured targets only](results/full/observed_target_metrics.csv), [adaptive sharing validation](results/station_gate/validation_summary.csv) |
| Course requirements | [Presentation and report rubric](docs/requirements/Project_Presentation_and_Report_Requirements.pdf) |

For grading, extract the source and data ZIP and follow the installation steps below from the extracted directory. The ZIP contains the UCI data, trained checkpoints, Python source, and result tables. Running the verification commands requires access only to the extracted files and the installed Python dependencies.

## Results at a glance

All scores below are mean absolute error (MAE) in µg/m³. Lower is better.

| Original test comparison | Overall MAE | High-pollution MAE |
|---|---:|---:|
| Previous-day seasonal | 72.23 | 123.22 |
| Persistence | 51.01 | 91.99 |
| LSTM | **44.12** | **87.75** |
| Temporal Transformer | 47.45 | 96.28 |
| Spatio-temporal Transformer | 47.72 | 91.40 |
| Spatio-temporal Transformer without weather | 49.20 | 88.03 |

Station attention reduced high-pollution error relative to the temporal Transformer. In a follow-up with matched training settings, using the last encoded hour lowered mean validation MAE from 29.84 to 28.97 across three seeds. On the original test dates, its error changed from 46.96 to 46.75 overall and from 98.05 to 108.79 on high-pollution hours. The follow-up reused the original test dates after selecting its variant on validation.

In the adaptive-sharing experiment, the always-spatial Transformer had the lowest three-seed mean validation MAE at 28.00 µg/m³. Adaptive sharing scored 28.36 and reduced high-pollution MAE from 116.86 to 108.70 relative to the always-spatial model. Persistence had the lowest high-pollution error in that validation period. The adaptive model missed the predefined rule for historical scoring. See [the validation comparison](results/station_gate/validation_summary.csv).

## Repository map

GitHub contains the presentation and grading materials. The ZIP bundles the files needed to review and run the code.

| Path | Contents |
|---|---|
| [final_submission/](final_submission/) | Final Presentation, Final Report, and the [live demo script](final_submission/demo_forecast.py). |
| [scripts/](scripts/) | Data audits, exploratory analysis, retraining, and the optional Zaratan job script. Run `python -m scripts.exploratory_analysis` from the project root to regenerate the training-data plots. |
| [air_quality_project.py](air_quality_project.py) | Data loading, preprocessing, chronological splits, models, training, evaluation, and plots. |
| [run_validation_experiments.py](run_validation_experiments.py) and [verify_validation_experiments.py](verify_validation_experiments.py) | Learning-rate comparisons, repeats across seeds, and verification of predictions and checkpoints. |
| [run_forecast_improvements.py](run_forecast_improvements.py) | Temporal Transformer variants, validation-based selection, and frozen evaluation. |
| [run_station_gate_experiment.py](run_station_gate_experiment.py) | Three-seed adaptive station-sharing comparison and fixed-weight replay. |
| [replay_evaluation.py](final_submission/replay_evaluation.py) | Verify the historical and adaptive validation tables from saved checkpoints. |
| [results/](results/) | [Exploration](results/eda/), [original experiments](results/full/), [reference trials](results/validation_experiments/), [forecast improvements](results/forecast_improvements/), and [adaptive sharing](results/station_gate/). |
| `data/raw/` and `models/` | Local dataset cache and checkpoints. The source and data ZIP also includes the UCI archive and the original checkpoints. |
| [requirements.txt](requirements.txt) | Python dependencies for the experiments and demo. |

The training commands below run from the project root. The published result tables are included. Start from a fresh extraction when reproducing training or its per-run verification outputs.

## Install and run the live demo

Download and extract the source and data ZIP, then run these commands from the extracted directory. The experiments used Python 3.11.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m final_submission.demo_forecast
```

The demo prints 24 hourly predictions for Gucheng starting January 1, 2017, and compares persistence, the trained spatio-temporal Transformer, and the trained LSTM. It prints MAE for that window. An alternate station can be selected with `--station Dongsi`. The `--start` argument accepts an exact hour with at least 72 earlier hours and 24 target hours inside the historical test split.

The demo needs `models/full/spatiotemporal_transformer.keras` and `models/full/lstm.keras`. Both are included in the submission archive. If working from a fresh Git clone, extract the tracked source and data ZIP and enter the extracted folder. The project extracts the included UCI ZIP automatically. When the archive is absent, the loader downloads the data directly from UCI.

## Replay the saved historical comparison

From the extracted submission ZIP, in the environment above, run:

```sh
python -m scripts.audit_curation
python -m final_submission.replay_evaluation --all-models
```

Replay uses the original checkpoints. It checks the published MAE values and prints results limited to measured PM2.5 targets alongside the original results, which include filled targets.

To recompute the adaptive station-sharing table from the bundled checkpoints across all three seeds, run:

```sh
python -m final_submission.replay_evaluation --adaptive-validation
```

Both replay commands use saved weights. The adaptive comparison uses the validation dates, and the original comparison uses the historical test dates. Allow several minutes on CPU for both replays together.

## Reproduce the experiments

For end-to-end retraining, extract the source and data archive into a fresh
directory and install the dependencies. From that directory run
`sh scripts/retrain_experiments.sh > retraining.log 2>&1`. The command moves the packaged
reference summaries to `archived_results/` first. Full retraining includes
the original, repeated-validation and adaptive-sharing experiments and is
substantially slower than replaying saved checkpoints.

For a fast pipeline check using a small subset, run `python air_quality_project.py --mode smoke`. For full training and evaluation, run the following in a separate working copy so the results you already have stay available.

```sh
python air_quality_project.py --mode full --train-stride 2
```

The original comparison writes plots and score tables to `results/full/`. The dataset is split chronologically into training (Mar 2013–Feb 2016), validation (Mar–Aug 2016), and test (Sep 2016–Feb 2017). Standardization uses training-period statistics, and model training uses the validation period for early stopping.

For fresh follow-up runs, move the saved result snapshots in the working copy to a separate directory before training. This clears the prior frozen selection and run metadata from the working output paths. Skip this move when resuming your own interrupted training run.

```sh
mkdir -p previous_results
for folder in validation_experiments forecast_improvements; do
  if [ -d "results/$folder" ]; then
    mv "results/$folder" previous_results/
  fi
done

python run_validation_experiments.py
python verify_validation_experiments.py
python run_forecast_improvements.py --stage smoke
python run_forecast_improvements.py
python run_forecast_improvements.py --stage freeze
python run_forecast_improvements.py --stage frozen-evaluation
```

Full training runs multiple model fits and takes time on CPU. The scripts record seeds and settings. Scores can vary with hardware and library versions. The archive includes the original result summaries for comparison.

## Reproduce the adaptive station-sharing experiment

After generating the validation and temporal-variant checkpoints in the sequence above, run:

```sh
python run_station_gate_experiment.py
python run_station_gate_experiment.py --stage diagnostic
python -m scripts.summarize_station_gate
python run_station_gate_experiment.py --stage historical
```

The runner reuses the three verified local Transformer fits and trains the two new architectures at the same seeds. The diagnostic compares the learned sharing weights with each station's average weight on its training inputs. Results go to `results/station_gate/`. Historical scoring checks the frozen validation decision before evaluating a challenger. For a fresh rerun, start in a new extracted directory and keep the packaged station-sharing summaries for comparison.

## Build the final report

With Pandoc and XeLaTeX installed, run from the project directory:

```sh
pandoc 'final_submission/Final Report/final_report.md' --number-sections --pdf-engine=xelatex \
  --resource-path='final_submission/Final Report' \
  -V 'mainfont=Times New Roman' -V colorlinks=true \
  -o 'final_submission/Final Report/DATA612_Final_Report.pdf'
```

## Dataset and references

The Beijing Multi-Site Air Quality dataset is distributed under CC BY 4.0. [UCI dataset and citation](https://doi.org/10.24432/C5RK5G)

The architecture draws on the original Transformer and AirFormer. The report lists all references and explains how the models were adapted. [Attention Is All You Need](https://arxiv.org/abs/1706.03762), [AirFormer](https://arxiv.org/abs/2211.15979)
