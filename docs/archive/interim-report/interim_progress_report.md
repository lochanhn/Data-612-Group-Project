---
title: "Data 612 - Interim Project Report"
subtitle: "Multi-Site PM2.5 Forecasting with a Spatio-Temporal Transformer"
author: |
  \begin{tabular}{c}
  Lochan Hulibele Nagesh \\[2pt]
  Haneesh Kilaru \\[2pt]
  Abhinav Citigori
  \end{tabular}
date: "Submission Date - October 29, 2026"
fontsize: 10pt
geometry: margin=0.76in
header-includes:
  - |
    \usepackage{booktabs}
    \usepackage{float}
    \usepackage{caption}
    \linespread{1.00}
---

# Introduction and problem statement

This project addresses short-term air-quality forecasting. The goal is to predict PM2.5 concentrations for the next 24 hours at 12 monitoring stations in Beijing by using the previous 72 hours of pollutant, weather, calendar, and station data.

PM2.5 is important because fine particles can enter the respiratory system and are associated with serious health effects. A useful forecast can give residents and public agencies additional time to respond to periods of poor air quality. The problem also has a natural spatial component: pollution recorded at one station may be related to conditions at other stations. Our project therefore studies whether a model that learns both time patterns and relationships among stations can improve prediction accuracy.

# Objectives and scope

The project has four main objectives:

1. Build a reproducible pipeline for preparing multi-station hourly air-quality data.
2. Develop a spatio-temporal Transformer that predicts PM2.5 for all 12 stations and all 24 forecast hours.
3. Compare the proposed model with persistence, previous-day seasonal, LSTM, and temporal-only Transformer baselines.
4. Measure the effect of spatial attention and weather variables through controlled comparisons.

The work covers data preparation, model training, comparison experiments, and error analysis by forecast hour, station, and pollution level. It uses historical data from one city and does not attempt to build a live warning system.

# Methodology

## Data and preprocessing

We use the Beijing Multi-Site Air Quality dataset from the UCI Machine Learning Repository [1]. It contains hourly measurements from March 2013 through February 2017 at 12 stations. The variables include six pollutants, temperature, pressure, dew point, rainfall, wind direction, and wind speed.

The station files are combined on a common hourly time index. Missing numeric values are forward-filled within each station using only earlier observations. Remaining values are replaced with medians calculated from the training period. Wind direction is one-hot encoded, and cyclical variables represent hour of day, weekday, and day of year. Continuous features are standardized using training-period statistics only.

The split is chronological:

| Portion | Period | Hours | Available windows |
|:--|:--|--:|--:|
| Training | March 2013--February 2016 | 26,304 | 26,209 |
| Validation | March 2016--August 2016 | 4,416 | 4,321 |
| Test | September 2016--February 2017 | 4,344 | 4,249 |

Each input has the shape `72 hours x 12 stations x 33 features`. Each target has the shape `24 hours x 12 stations`. Windows are created separately inside each split so no target value enters its own history and no window crosses a split boundary.

## Models and system design

The experiment includes six models:

- **Persistence:** repeats the most recent PM2.5 value.
- **Previous-day seasonal forecast:** reuses the previous 24-hour PM2.5 pattern.
- **LSTM:** encodes the 72-hour sequence and predicts all stations and horizons.
- **Temporal-only Transformer:** applies a shared temporal encoder to each station independently.
- **Spatio-temporal Transformer:** adds station embeddings and attention across the 12 station representations.
- **No-weather ablation:** uses the spatio-temporal model without weather or wind features.

The Transformer follows the main attention and encoder ideas introduced by Vaswani et al. [2]. The separation of temporal and spatial attention is inspired by AirFormer [3], but our implementation is a deterministic adaptation for the 12-station UCI dataset.

The neural models use Keras and TensorFlow, Adam optimization, Huber loss, a batch size of 64, and early stopping based on validation loss. Attention blocks use the Keras MultiHeadAttention layer [4]. The maximum is 25 epochs, with the best validation checkpoint restored. Pandas and NumPy handle data preparation, and Matplotlib and Seaborn generate the figures.

## Evaluation plan

Mean absolute error (MAE) is the primary metric, and root mean squared error (RMSE) is the secondary metric. Lower values indicate better predictions. Model selection and early stopping use the validation period. The evaluation also examines forecast hour, monitoring station, and high-pollution observations, using the training period's 90th-percentile PM2.5 level as the threshold.

# Progress so far

## Prototype completed to date

Data preparation and the first working prototype are complete. Initial experiments have confirmed that the pipeline can load the data, train the models, save checkpoints, and generate predictions. Work completed so far includes:

- Loaded the 12 official UCI station files on a common hourly index.
- Implemented training-only imputation and scaling and created the input features.
- Explored missing values, monthly PM2.5 patterns, and relationships between stations.
- Created chronological splits and generated input windows without copying them all into memory.
- Implemented the two simple baselines and initial versions of the four neural-network experiments.
- Added early stopping, checkpoints, reproducibility records, and error calculations.
- Generated model summaries and training logs.
- Confirmed that saved Keras checkpoints reload and produce the expected output shape.

The working prototype is in `air_quality_project.py`. Model checkpoints are saved under `models/full/`, and experiment records are under `results/full/`.

## Exploratory data analysis

We examined 315,648 station records from the training period, covering 26,304 hours at each of the 12 stations. The figures below were generated directly from these observations. Missing measurements were excluded when calculating monthly means and station correlations.

![](../../../results/eda/training_data_overview.png){width=100%}

*Figure 1. Missing measurements and monthly PM2.5 patterns in the training data, March 2013 through February 2016.*

The left panel shows why missing-value handling is needed. CO has the highest missing rate at 5.74%, while PM2.5 is missing in 2.02% of observations. After the preprocessing steps described above, the prepared training array contains no missing or infinite values.

The right panel shows substantial changes in pollution over time. Monthly mean PM2.5 ranges from about 42.8 to 150.5 micrograms per cubic meter. These changes support using recent history and calendar information as model inputs.

![](../../../results/eda/training_station_correlations.png){width=78%}

*Figure 2. Correlation of observed hourly PM2.5 between the 12 stations during the training period. Values closer to 1 indicate stronger movement together.*

Correlations between different stations range from about 0.78 to 0.97. The stations often experience related pollution patterns, which motivates investigating spatial attention. This relationship alone does not prove a forecasting benefit.

The figures and supporting data are saved under `results/eda/` and can be regenerated with `python -m scripts.exploratory_analysis` from the project root.

## Prototype checks

All four neural-model checkpoints reload and return the expected 24-hour predictions for 12 stations. Input checks confirm 72 hours of history per sample and windows contained within each split. Training logs and saved settings provide records of the initial experiments.

# Challenges and changes

1. **Memory use:** Overlapping windows would require large copies of the data. The pipeline creates them as needed with `tf.data`.
2. **Training cost:** The prototype uses every second training window, giving 13,105 samples. All validation and test windows are retained.
3. **Overfitting:** Training loss sometimes decreased while validation loss increased. Early stopping restores the best validation checkpoint.
4. **Data leakage:** We used chronological splits and training-only preprocessing statistics to prevent later observations from influencing training.

# Remaining work and timeline

The next phase will repeat selected experiments, compare settings using validation data, complete the error analysis, and prepare the final deliverables.

| Target date | Remaining task | Expected output |
|:--|:--|:--|
| By November 6 | Repeat selected experiments and compare model settings using validation data | Stability checks and model comparisons |
| By November 13 | Complete spatial and weather comparisons and analyze errors by horizon, station, and pollution level | Analysis and figures |
| By November 20 | Complete the report, code documentation, slides, and presentation practice | Submission-ready project package |

These milestones target completion by November 20, 2026.

# Individual contributions

## Lochan Hulibele Nagesh

**Completed work:** Developed data-loading and preprocessing steps, checked the chronological split and windows, and ran initial experiments.

**Upcoming responsibilities:** Complete repeatability checks, examine prediction errors, and document the preprocessing and evaluation steps.

## Haneesh Kilaru

**Completed work:** Developed the persistence, seasonal, and LSTM comparisons and prepared the first metric tables.

**Upcoming responsibilities:** Compare repeated runs, analyze horizon and station errors, and verify the final tables and graphs.

## Abhinav Citigori

**Completed work:** Developed the Transformer and spatial-attention design and prepared the initial weather ablation and literature review.

**Upcoming responsibilities:** Complete the ablations, interpret high-pollution behavior, and support the final discussion and presentation.

All three team members will participate in the final review, interpretation of results, and presentation.

# References

[1] S. Chen, "Beijing Multi-Site Air Quality," UCI Machine Learning Repository, 2017. <https://doi.org/10.24432/C5RK5G>

[2] A. Vaswani et al., "Attention Is All You Need," *Advances in Neural Information Processing Systems*, 2017. <https://arxiv.org/abs/1706.03762>

[3] Y. Liang et al., "AirFormer: Predicting Nationwide Air Quality in China with Transformers," *Proceedings of the AAAI Conference on Artificial Intelligence*, 2023. <https://doi.org/10.1609/aaai.v37i12.26676>

[4] Keras, "MultiHeadAttention Layer," Keras 3 API Documentation. <https://keras.io/api/layers/attention_layers/multi_head_attention/>
