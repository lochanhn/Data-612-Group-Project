# DATA 612 Group Project — Beijing PM2.5 Forecasting

Lochan Hulibele Nagesh, Haneesh Kilaru, and Abhinav Citigori

We use the previous 72 hours of pollution and weather observations to predict hourly PM2.5 over the next 24 hours at 12 Beijing stations. The project compares simple forecasts, an LSTM, a temporal Transformer, and a Transformer with cross-station attention.

## Final deliverables

- [Final Presentation](final_submission/Final%20Presentation/) contains the PowerPoint with speaker notes.
- [Final Report](final_submission/Final%20Report/) contains the PDF, Markdown source, and the source and data ZIP. The ZIP includes the dataset and two trained models for running the demo.
- [Course requirements](docs/requirements/Project_Presentation_and_Report_Requirements.pdf) describe the presentation, report, and submission criteria.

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

## Project map

| Path | Contents |
|---|---|
| [final_submission/](final_submission/) | Final Presentation, Final Report, and the [live demo script](final_submission/demo_forecast.py). |
| [docs/plans/](docs/plans/) | Original implementation plan and completed forecast improvement plan. |
| [docs/archive/](docs/archive/) | Earlier project versions, grouped by [proposal](docs/archive/proposal/), [interim report](docs/archive/interim-report/), and [original report](docs/archive/original-report/). Each has its Markdown source and PDF. |
| [scripts/](scripts/) | Exploratory analysis, earlier PDF builders, and the optional Zaratan job script. Run `python -m scripts.exploratory_analysis` from the project root to regenerate the training-data plots. |
| [air_quality_project.py](air_quality_project.py) | Data loading, preprocessing, chronological splits, models, training, evaluation, and plots. |
| [run_validation_experiments.py](run_validation_experiments.py) and [verify_validation_experiments.py](verify_validation_experiments.py) | Learning-rate comparisons, repeats across seeds, and verification of predictions and checkpoints. |
| [run_forecast_improvements.py](run_forecast_improvements.py) | Temporal Transformer variants, validation-based selection, and frozen evaluation. |
| [results/](results/) | [Exploration](results/eda/), [original experiments](results/full/), [reference trials](results/validation_experiments/), and [forecast improvements](results/forecast_improvements/). |
| `data/raw/` and `models/` | Local dataset cache and checkpoints. The source and data ZIP also includes the UCI archive and the two demo checkpoints. |
| [requirements.txt](requirements.txt) | Python dependencies for the experiments and demo. |

The training commands below run from the project root. The archived integrity manifest records file paths from the original experiment layout.

## Install and run the live demo

Run these commands from the project directory or the root of the extracted source/data ZIP. The experiments used Python 3.11.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m final_submission.demo_forecast
```

The demo prints 24 hourly predictions for Gucheng starting January 1, 2017, and compares persistence, the trained spatio-temporal Transformer, and the trained LSTM. It prints MAE for that window. An alternate station can be selected with `--station Dongsi`. The `--start` argument accepts an exact hour with at least 72 earlier hours and 24 target hours inside the historical test split.

The demo needs `models/full/spatiotemporal_transformer.keras` and `models/full/lstm.keras`. Both are included in the submission archive. If working from Git alone, generate them with the original training command below. The project extracts the included UCI ZIP automatically. When the archive is absent, the loader downloads the data directly from UCI.

## Reproduce the experiments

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
