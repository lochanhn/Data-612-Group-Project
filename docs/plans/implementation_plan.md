# Air Quality Project: Implementation Plan

## Objective

Build and evaluate a spatio-temporal Transformer that uses the previous 72 hours of pollutant, weather, calendar, and station information to forecast the next 24 hours of PM2.5 at all 12 Beijing monitoring stations.

The project will answer three questions:

1. Does the spatio-temporal Transformer improve on simple persistence and seasonal forecasts?
2. Does spatial attention improve on a Transformer that treats stations independently?
3. How much do weather variables contribute to forecast accuracy?

## Current status: complete

The complete pipeline and full experiment have been finished. The final results use the complete chronological training, validation, and test periods. The validation period controlled early stopping, and the test period was reserved for final evaluation. The Markdown report and its PDF have also been completed and checked page by page.

### Work completed

- Downloaded and extracted the official UCI Beijing Multi-Site Air Quality dataset.
- Implemented preprocessing, chronological splitting, training-only imputation and scaling, and lazy window generation.
- Implemented the persistence and previous-day seasonal baselines.
- Implemented the LSTM, temporal-only Transformer, spatio-temporal Transformer, and no-weather ablation.
- Added evaluation metrics, plots, model summaries, saved settings, and reproducibility information.
- Added smoke and full-run command options.
- Created a draft Zaratan SLURM file for optional GPU use. Its GPU resource flag must be checked against the current Zaratan instructions before it is submitted.
- Completed an end-to-end smoke test on the local MacBook CPU.
- Completed the full experiment locally with 13,105 stride-2 training windows, all 4,321 validation windows, and all 4,249 test windows.
- Loaded and verified all four saved Keras models after training.
- Cross-checked all tables and figures and completed the final report.

### Smoke-test record

The smoke test used all 12 stations and 33 input features. It used 1,500 training hours, 700 validation hours, and 700 test hours, producing 1,405 training windows and 605 windows in each of the validation and test sets.

| Model | MAE | RMSE | High-pollution MAE |
|---|---:|---:|---:|
| LSTM | 29.156 | 44.946 | 92.346 |
| Spatio-temporal Transformer | 29.413 | 45.132 | 93.403 |
| Spatio-temporal Transformer without weather | 29.452 | 44.887 | 95.984 |
| Persistence | 29.591 | 45.591 | 90.941 |
| Temporal-only Transformer | 29.646 | 45.413 | 90.838 |
| Previous-day seasonal forecast | 39.903 | 56.706 | 103.687 |

These one-epoch values are saved under `results/smoke/`. Smoke-test models are saved under `models/smoke/`. The high-pollution threshold in this test was 197.0 micrograms per cubic meter.

### Final experiment record

| Model | MAE | RMSE | High-pollution MAE |
|---|---:|---:|---:|
| LSTM | 44.120 | 72.203 | 87.749 |
| Temporal-only Transformer | 47.447 | 76.559 | 96.277 |
| Spatio-temporal Transformer | 47.723 | 77.448 | 91.398 |
| Spatio-temporal Transformer without weather | 49.202 | 77.421 | 88.031 |
| Persistence | 51.007 | 84.263 | 91.989 |
| Previous-day seasonal forecast | 72.231 | 106.162 | 123.219 |

The proposed model beat both simple baselines. It did not beat the temporal-only Transformer on average MAE, but it reduced high-pollution MAE by 5.07%. Weather inputs improved the proposed model's overall MAE by 3.01%. Zaratan was not needed because the complete run finished successfully on the local MacBook CPU.

## Final deliverables

- `air_quality_project.py`: complete data, training, evaluation, and plotting pipeline.
- `requirements.txt`: reproducible Python dependencies.
- `scripts/run_zaratan.slurm`: optional Zaratan GPU job.
- `results/`: metrics, plots, training histories, settings, and model summaries.
- `docs/archive/original-report/report.md`: final report based only on generated results.
- `docs/archive/original-report/DATA612_Air_Quality_Project_Report.pdf`: final PDF report.

## Technical design

### Dataset

- Source: UCI Beijing Multi-Site Air Quality dataset, ID 501.
- Period: March 2013 through February 2017.
- Stations: 12.
- Target: PM2.5 concentration at every station.
- Input window: 72 hours.
- Forecast window: 24 hours.

### Leakage-safe preprocessing

1. Download and extract the official UCI ZIP file.
2. Combine station files by timestamp and station.
3. Sort chronologically and verify a common hourly index.
4. Forward-fill missing values using earlier observations only.
5. Replace remaining missing numeric values with training-period medians.
6. Replace remaining wind-direction values with the training-period mode.
7. One-hot encode wind direction using categories found in training.
8. Add cyclical hour, weekday, and day-of-year features.
9. Fit feature scaling statistics using the training period only.
10. Create windows separately inside the training, validation, and test periods.

### Chronological split

- Training: March 2013 through February 2016.
- Validation: March 2016 through August 2016.
- Test: September 2016 through February 2017.

### Models

1. **Last-value persistence:** repeat the most recent PM2.5 value for all 24 forecast hours.
2. **Previous-day seasonal forecast:** use the last 24 observed PM2.5 values as the next 24-hour forecast.
3. **LSTM:** flatten station features at each hour, encode the 72-hour sequence, and predict all stations and horizons.
4. **Temporal-only Transformer:** apply a shared temporal encoder to each station independently.
5. **Spatio-temporal Transformer:** apply the shared temporal encoder, station embeddings, and spatial self-attention across the 12 stations.
6. **No-weather ablation:** train the complete spatio-temporal model without weather or wind features.

### Transformer design

- Hidden dimension: 64.
- Attention heads: 4.
- Feed-forward dimension: 128.
- Temporal blocks: 2.
- Spatial blocks: 1.
- Dropout: 0.1.
- Optimizer: Adam.
- Training loss: Huber loss on standardized PM2.5.
- Early stopping: validation loss with best weights restored.

The temporal encoder is shared across stations. This limits the parameter count and gives every station the same feature extractor. The spatial block then lets each station attend to all other station representations. A dense regression head returns a tensor with shape `24 x 12`.

### Memory strategy

The complete set of overlapping windows would require several gigabytes if copied into memory. The pipeline will retain the time-by-station array once and use `tf.data` to create windows lazily. Test targets and predictions are small enough to retain for evaluation.

### Evaluation

- Overall MAE and RMSE in original PM2.5 units.
- MAE and RMSE for each of the 24 forecast horizons.
- MAE and RMSE for each monitoring station.
- Percentage improvement over the previous-day seasonal baseline.
- Training and validation loss curves.
- Actual-versus-predicted plots for representative test periods.
- Error during high-pollution observations.

### Verification

- Assert expected input and output tensor shapes.
- Assert that every split is chronological and non-overlapping.
- Assert that scaling and imputation statistics come from training only.
- Assert that no window crosses a split boundary.
- Assert that predictions contain no missing or infinite values.
- Save random seeds, package versions, model settings, and data dimensions.
- Run a smoke test before the full experiment.

## Compute plan

### Local MacBook

The Apple M4 CPU and 16 GB memory were sufficient for preprocessing, baselines, smoke tests, and the full experiment because data windows were streamed. The full run completed locally with early stopping.

### Zaratan fallback

Zaratan was not required for the final experiment. The draft SLURM file remains available for optional repeated experiments, but its GPU resource flag should be checked against current cluster instructions before use.

## Execution checklist

- [x] Create the project folders and dependency file.
- [x] Implement dataset download and extraction.
- [x] Implement chronological preprocessing and checks.
- [x] Implement lazy window datasets.
- [x] Implement persistence and seasonal baselines.
- [x] Implement the LSTM baseline.
- [x] Implement the temporal-only Transformer.
- [x] Implement the spatio-temporal Transformer.
- [x] Implement the no-weather ablation.
- [x] Add evaluation tables and plots.
- [x] Add local smoke and full-run commands.
- [x] Create a draft optional Zaratan SLURM job.
- [x] Determine that Zaratan is not required for the final run.
- [x] Run and verify the smoke test.
- [x] Run the complete experiment.
- [x] Cross-check all saved metrics and figures.
- [x] Write the final Markdown report from the actual results.
- [x] Convert the final report to PDF and inspect every page.
