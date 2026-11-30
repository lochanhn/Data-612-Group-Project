---
title: "Multi-Site PM2.5 Forecasting with a Spatio-Temporal Transformer"
author: |
  \begin{tabular}{c}
  Lochan Hulibele Nagesh \\[2pt]
  Haneesh Kilaru \\[2pt]
  Abhinav Citigori
  \end{tabular}
date: "DATA 612 - Class Project Proposal"
fontsize: 10pt
geometry: margin=0.85in
header-includes:
  - |
    \usepackage{booktabs}
    \linespread{1.02}
---

# Background and significance

Fine particulate matter, commonly called PM2.5, is an important measure of air quality because these particles can enter the respiratory system and are associated with serious health effects. The World Health Organization identifies air pollution as a major environmental health risk and provides short-term and long-term guideline levels for PM2.5 and other pollutants [1]. Reliable short-term forecasts can give public agencies and residents more time to respond to periods of poor air quality.

Air quality is a spatio-temporal problem. Pollution at one monitoring station depends on its own recent history, weather conditions, and pollution patterns at other locations. A model that treats each station independently may miss information about pollution movement across the city. This project will therefore develop a Transformer that learns both temporal relationships within each station and spatial relationships among multiple stations.

# Problem statement and research questions

The goal is to predict PM2.5 concentrations for the next 24 hours at 12 Beijing monitoring stations from the previous 72 hours of air-quality and meteorological observations. The model input will contain the six recorded pollutants, weather variables, calendar variables, and station identity. Its output will be a 24-hour PM2.5 forecast for every station.

The primary research question is:

> Does combining temporal self-attention with attention across monitoring stations improve 24-hour PM2.5 forecasts compared with seasonal, recurrent, and temporal-only models?

Two supporting questions will also be examined:

1. Does information from other stations improve forecasts beyond a Transformer that models each station independently?
2. How much do meteorological variables contribute to forecast accuracy, particularly at longer forecast horizons?

This is a multi-input, multi-output sequence forecasting problem. The planned contribution is a clear Keras implementation that separates temporal and spatial attention and evaluates each component through controlled comparisons.

# Training data

We will use the **Beijing Multi-Site Air Quality** dataset from the UCI Machine Learning Repository [2]. It contains 420,768 hourly station records collected from March 2013 through February 2017. Measurements come from 12 monitoring stations and include PM2.5, PM10, sulfur dioxide, nitrogen dioxide, carbon monoxide, ozone, temperature, atmospheric pressure, dew-point temperature, rainfall, wind direction, and wind speed. The compressed download is approximately 7.8 MB and is licensed under Creative Commons Attribution 4.0.

The dataset can be downloaded directly from UCI or loaded in Python with `ucimlrepo` using dataset ID 501. The original files will be retained, and the download source will be recorded so the experiment can be reproduced.

## Planned preprocessing

Rows will be converted to hourly timestamps, ordered by time and station, and reshaped into a common time-by-station table. Short missing sequences will be forward-filled using only earlier observations. Remaining missing values will be replaced with medians calculated from the training period. This order prevents validation or test observations from being used during imputation.

Wind direction will be converted to numeric indicator variables. Hour of day and day of year will be represented using sine and cosine terms. Continuous variables will be standardized using training-set statistics only. Sliding windows will then create samples with the following dimensions:

```text
input:  previous 72 hours x 12 stations x features
target: next 24 hours x 12 stations of PM2.5
```

The split will be chronological: March 2013 through February 2016 for training, March through August 2016 for validation, and September 2016 through February 2017 for testing. Windows will be created separately within each portion to prevent a target value from entering its own input history.

# Proposed spatio-temporal Transformer

The project will use Python, TensorFlow, and Keras. Pandas and NumPy will prepare the data, scikit-learn will support evaluation, and Matplotlib or Seaborn will create graphs.

The model will first project the input features to a shared hidden dimension and add time-position and station embeddings. A temporal Transformer encoder will process the 72-hour history for each station using shared weights. Its blocks will contain multi-head self-attention, residual connections, layer normalization, dropout, and a feed-forward network [3]. The resulting station representations will then pass through a spatial attention block, allowing each station to use information from the other 11 stations. A regression head will produce 24 future PM2.5 values for each station.

Initial settings will use a hidden dimension of 64, four attention heads, a feed-forward dimension of 128, two temporal blocks, one spatial block, and dropout of 0.1. The model will use the Adam optimizer and Huber loss, with early stopping based on validation MAE. Hyperparameters will be adjusted only from validation performance.

The design is inspired by the factorized treatment of space and time in AirFormer [4], but it will not reproduce AirFormer's nationwide architecture or stochastic latent-variable stage. Instead, the idea will be adapted into a deterministic model for the 12-station UCI dataset. The Transformer blocks will use the documented Keras `MultiHeadAttention` layer [5].

# Validation, comparison, and verification

The primary metric will be **mean absolute error (MAE)** in micrograms per cubic meter. **Root mean squared error (RMSE)** will be reported as a secondary metric because it emphasizes large mistakes during pollution spikes. Both measures will be reported overall, by forecast horizon, and by station.

| Model or experiment | Purpose |
|:--|:--|
| Previous-hour persistence | Basic short-term reference. |
| Previous-day seasonal forecast | Tests whether the model improves on the daily cycle. |
| LSTM | Recurrent neural-network baseline. |
| Temporal-only Transformer | Removes information exchange among stations. |
| Spatio-temporal Transformer | Complete proposed model. |
| No-weather ablation | Measures the value of meteorological inputs. |

Model selection and early stopping will use only the validation period. The test period will be evaluated once after settings are fixed. Results will include training curves, actual-versus-predicted plots, MAE by the 24 forecast horizons, error by station, and examples of high-pollution periods. The full model will be considered successful if it reduces test MAE relative to the seasonal forecast and provides a measurable improvement over the temporal-only Transformer.

Verification will confirm tensor shapes, chronological ordering, absence of train-test overlap, use of training-only scaling statistics, and correct inverse transformation of predictions. Missing-value counts will be checked after preprocessing. Fixed random seeds, package versions, model settings, and final results will be saved. A short end-to-end run will be completed locally before full training. The Zaratan GPU cluster can then be used for the main models and repeated experiments.

# Expected outcome and scope

The expected outcome is a reproducible forecasting pipeline and a clear test of whether cross-station attention improves PM2.5 prediction. The final report will discuss overall accuracy, variation across stations and horizons, behavior during pollution peaks, and the results of both ablation experiments.

The project will use the historical UCI data and will not claim to be a live warning system. It will not attempt nationwide forecasting, causal analysis, or the complete AirFormer architecture. This scope preserves the main research challenge--learning temporal and spatial dependence--while keeping the project feasible within the course schedule.

# References

[1] World Health Organization, *WHO Global Air Quality Guidelines: Particulate Matter, Ozone, Nitrogen Dioxide, Sulfur Dioxide and Carbon Monoxide*, 2021. <https://www.who.int/publications/i/item/9789240034228>

[2] S. Chen, "Beijing Multi-Site Air Quality," UCI Machine Learning Repository, 2017. <https://doi.org/10.24432/C5RK5G>

[3] A. Vaswani et al., "Attention Is All You Need," *Advances in Neural Information Processing Systems*, 2017. <https://arxiv.org/abs/1706.03762>

[4] Y. Liang et al., "AirFormer: Predicting Nationwide Air Quality in China with Transformers," *Proceedings of the AAAI Conference on Artificial Intelligence*, 2023. <https://doi.org/10.1609/aaai.v37i12.26676>

[5] Keras, "MultiHeadAttention Layer," Keras 3 API Documentation. <https://keras.io/api/layers/attention_layers/multi_head_attention/>
