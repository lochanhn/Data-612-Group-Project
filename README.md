# DATA 612 Air Quality Project

This project forecasts the next 24 hours of PM2.5 at 12 Beijing monitoring stations from the previous 72 hours of observations.

## Run the experiment

Install the packages in `requirements.txt`, then run:

```bash
python air_quality_project.py --mode full --train-stride 2
```

The dataset is downloaded automatically when it is not already available. Trained models are saved under `models/full`, and tables and figures are saved under `results/full`.

For a quick code check, use:

```bash
python air_quality_project.py --mode smoke
```

## Build the report

With Pandoc and XeLaTeX installed, run:

```bash
python build_report.py
```

The PDF is written to `output/pdf/DATA612_Air_Quality_Project_Report.pdf`.
