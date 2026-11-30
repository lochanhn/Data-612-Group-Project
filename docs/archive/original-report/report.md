---
title: "Multi-Site PM2.5 Forecasting with a Spatio-Temporal Transformer"
author: |
  \begin{tabular}{c}
  Lochan Hulibele Nagesh \\[2pt]
  Haneesh Kilaru \\[2pt]
  Abhinav Citigori
  \end{tabular}
date: "DATA 612 - Class Project Report"
fontsize: 10pt
geometry: margin=0.78in
header-includes:
  - |
    \usepackage{booktabs}
    \usepackage{float}
    \usepackage{caption}
    \linespread{1.02}
---

# Summary

This project studies 24-hour PM2.5 forecasting at 12 monitoring stations in Beijing. The input to each model is the previous 72 hours of pollutant, weather, calendar, and station data. The main model first learns patterns across time at each station and then applies attention across stations. This design tests whether measurements from other locations help predict local air quality.

The experiment used a chronological training, validation, and test split. Model selection and early stopping used the validation period only, and the test period was reserved for final evaluation. We compared two simple forecasts, an LSTM, a temporal-only Transformer, the proposed spatio-temporal Transformer, and a version of the proposed model without weather variables.

All four neural networks improved on the persistence and previous-day seasonal forecasts. The LSTM produced the lowest overall test MAE at 44.12. The spatio-temporal Transformer reached an MAE of 47.72, improving on persistence by 6.44% and the seasonal forecast by 33.93%. Spatial attention did not improve average MAE over the temporal-only Transformer, but it reduced error during high-pollution observations by 5.07%. Therefore, the main hypothesis was only partly supported: cross-station attention was useful during difficult pollution periods, but not for average test performance.

# Problem and significance

PM2.5 consists of fine airborne particles that can enter the respiratory system. The World Health Organization identifies air pollution as a major environmental health risk [1]. A useful short-term forecast can give residents and public agencies more time to respond when pollution is expected to rise.

Air quality has both temporal and spatial structure. A station's current values depend on its own recent measurements, while wind, weather, and pollution at nearby stations may provide information about what will happen next. The question examined in this project is:

> Does a Transformer that combines temporal attention within stations and spatial attention across stations improve 24-hour PM2.5 forecasts?

Two related questions were also tested:

1. Does the spatial attention block improve on a Transformer that processes stations independently?
2. Do weather variables improve the spatio-temporal model?

# Data and preprocessing

We used the Beijing Multi-Site Air Quality dataset from the UCI Machine Learning Repository [2]. It contains hourly observations from March 2013 through February 2017 at 12 stations. The recorded variables include PM2.5, PM10, SO2, NO2, CO, O3, temperature, pressure, dew point, rainfall, wind direction, and wind speed.

The station files were combined and placed on a common hourly time index. Missing numeric values were first forward-filled within each station, so only earlier measurements were used. Any values still missing were replaced with medians calculated from the training period. Wind direction was converted to indicator variables. Sine and cosine variables represented hour of day, weekday, and day of year. Continuous variables were standardized using training-period means and standard deviations.

Each sample has the following shape:

```text
Input:  72 hours x 12 stations x 33 features
Output: 24 hours x 12 stations of PM2.5
```

The split was chronological and windows were created separately inside each period:

| Portion | Dates | Hours | Available windows |
|:--|:--|--:|--:|
| Training | March 2013--February 2016 | 26,304 | 26,209 |
| Validation | March 2016--August 2016 | 4,416 | 4,321 |
| Test | September 2016--February 2017 | 4,344 | 4,249 |

Every second overlapping training window was used, giving 13,105 training samples. Every validation and test window was retained. This reduced repeated computation from highly overlapping training sequences while preserving the full validation and test periods.

# Models

## Baselines

The **persistence forecast** repeats the most recent PM2.5 value for all 24 future hours. The **previous-day seasonal forecast** uses the last observed 24-hour PM2.5 pattern as the next day's prediction. These baselines show whether the neural networks add value beyond recent values and a daily pattern.

## LSTM

The LSTM receives the 72-hour history after the station and feature dimensions are flattened at each time step. Its final hidden state produces a 24 by 12 forecast correction. The correction is added to the persistence forecast. The model has 136,736 trainable parameters. LSTMs are included because they are a standard recurrent approach for sequence modeling [5].

## Temporal-only Transformer

The temporal Transformer uses the same encoder for all stations. Each station's 72-hour sequence is projected to a hidden dimension of 64, receives a learned position embedding, and passes through two Transformer encoder blocks. Each block contains multi-head attention, residual connections, layer normalization, and a feed-forward network [3]. The station representations are used to predict a correction to the persistence forecast. No information is exchanged between stations in this model.

## Spatio-temporal Transformer

The proposed model begins with the shared temporal encoder. It then adds a learned station embedding and applies a spatial Transformer block across the 12 station representations. This lets the representation for one station attend to the other stations before the forecast is produced. The model has 109,784 trainable parameters. The separation of temporal and spatial attention was inspired by the general factorized design used in AirFormer, but the present model is a deterministic and smaller adaptation for this dataset [4].

For scaled dot-product attention, queries, keys, and values are combined as

$$
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V.
$$

Temporal attention applies this operation across hours. Spatial attention applies it across station representations.

## No-weather ablation

The ablation keeps the same spatio-temporal architecture but removes temperature, pressure, dew point, rain, wind speed, and wind-direction indicators. It retains the six pollutants and calendar variables. Comparing it with the complete model measures the value of weather information.

# Training and evaluation

The neural models used Adam with a learning rate of 0.001, Huber loss, a batch size of 64, and dropout of 0.1. The maximum was 25 epochs. Early stopping monitored validation Huber loss with patience of four epochs and restored the best saved weights. Each neural model stopped after six epochs, with epoch 2 giving the lowest validation loss. A fixed random seed of 612 was used.

The primary metric was mean absolute error:

$$
\operatorname{MAE}=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|.
$$

Root mean squared error was also reported because it gives more weight to large errors:

$$
\operatorname{RMSE}=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}.
$$

Both metrics were calculated after converting predictions back to the original PM2.5 scale. High-pollution performance was measured on test targets at or above 186, the 90th percentile of PM2.5 in the training period.

The validation set was used during training, but the test set was not. The test period was used only after the best validation weights had been restored. This keeps the reported test results separate from model selection.

\newpage

# Results

| Model | MAE | RMSE | High-pollution MAE | MAE improvement over seasonal |
|:--|--:|--:|--:|--:|
| LSTM | **44.12** | **72.20** | **87.75** | **38.92%** |
| Temporal-only Transformer | 47.45 | 76.56 | 96.28 | 34.31% |
| Spatio-temporal Transformer | 47.72 | 77.45 | 91.40 | 33.93% |
| Spatio-temporal Transformer without weather | 49.20 | 77.42 | 88.03 | 31.88% |
| Persistence | 51.01 | 84.26 | 91.99 | 29.38% |
| Previous-day seasonal | 72.23 | 106.16 | 123.22 | 0.00% |

![](../../../results/full/plots/model_comparison.png){width=96%}

*Figure 1. Overall MAE and RMSE on the untouched test period.*

## Overall comparison

The LSTM was the strongest model, lowering MAE by 13.50% relative to persistence and 38.92% relative to the seasonal forecast. The proposed spatio-temporal Transformer also clearly beat both baselines. Its MAE was 6.44% lower than persistence and 33.93% lower than the seasonal forecast.

The temporal-only Transformer had an MAE of 47.45, compared with 47.72 for the spatio-temporal model. This is a difference of 0.28 PM2.5 units, or 0.58% relative to the temporal model. Therefore, spatial attention did not improve average MAE in this experiment.

The result changes during high-pollution observations. The spatio-temporal model's high-pollution MAE was 91.40, compared with 96.28 for the temporal-only model. This is a 5.07% improvement. Cross-station information appears more useful when pollution is high and conditions across the city may be related.

## Forecast horizon

![](../../../results/full/plots/horizon_mae.png){width=90%}

*Figure 2. MAE at each forecast hour.*

Errors increased with forecast distance for persistence and all neural models. At hour 1, their MAEs were close, ranging from 11.38 to 11.57. At hour 24, the LSTM reached 60.71, the temporal Transformer reached 64.28, and the spatio-temporal Transformer reached 64.85. The LSTM's advantage became clearer at longer horizons. The previous-day seasonal model stayed near 72 across the horizon and was only competitive with persistence at the final hour.

## Station differences

![](../../../results/full/plots/station_mae.png){width=96%}

*Figure 3. Test MAE for each monitoring station.*

Performance varied by location. Dongsi was the most difficult station for every neural model. The LSTM ranged from an MAE of 36.59 at Huairou to 49.08 at Dongsi. The spatio-temporal Transformer ranged from 39.44 at Dingling to 53.99 at Dongsi. This variation shows that a single overall score does not describe every station equally well.

## Weather ablation

Removing weather inputs increased the spatio-temporal model's overall MAE from 47.72 to 49.20. The full feature set therefore improved average MAE by 3.01% relative to the no-weather version. Weather variables were helpful overall, although the no-weather model had a lower high-pollution MAE. The effect of weather was not uniform across all conditions.

## Training behavior and pollution peaks

![](../../../results/full/plots/training_history.png){width=94%}

*Figure 4. Training and validation Huber loss.*

Training loss continued to decrease for all neural models, while validation loss was lowest early and then rose. Early stopping prevented the later overfit weights from being used. All models restored their epoch-2 checkpoint.

![](../../../results/full/plots/forecast_example.png){width=94%}

*Figure 5. A representative high-pollution test forecast at Gucheng.*

The example shows a general limitation shared by the learned models: they produced smooth forecasts and did not fully capture a sudden increase above 500. The persistence forecast also missed the shape of the event, while the previous-day seasonal forecast followed a different pattern. This helps explain why high-pollution MAE remained much larger than overall MAE.

# Discussion

The experiment supports three main conclusions. First, learned sequence models added clear value over both simple forecasts. Second, the LSTM was the best model for this dataset and split. A more complex attention model is not automatically more accurate. Third, spatial attention showed a focused benefit during high-pollution periods even though it did not improve average MAE.

The main hypothesis was therefore only partly validated. The proposed model met the first success condition by improving substantially over the seasonal forecast, but it did not meet the planned condition of beating the temporal-only Transformer on overall MAE. The high-pollution result still provides evidence that relationships between stations can matter. Future work could use station coordinates, distance-aware attention, wind-directed connections, or a loss that places more emphasis on pollution peaks.

There are several limitations. The experiment used one city, one chronological test period, one random seed, and a limited set of settings. The model used historical weather observations rather than forecasts of future weather. Station identity was learned, but geographic distance was not supplied directly. Forward filling may also smooth some missing intervals. Finally, the representative event shows that all models tended to underpredict sharp changes.

# Conclusion

This project produced a complete and reproducible multi-station forecasting pipeline. It used leakage-safe chronological splits, training-only preprocessing statistics, validation-based early stopping, an untouched final test period, multiple baselines, a spatial ablation, and evaluation by model, horizon, station, and pollution level.

The LSTM achieved the best overall result with an MAE of 44.12. The proposed spatio-temporal Transformer achieved an MAE of 47.72 and outperformed persistence and the previous-day seasonal forecast. Spatial attention did not improve average MAE over the temporal-only Transformer, but it reduced high-pollution error by about 5.1%. The final result is a mixed but useful finding: cross-station attention helped most during difficult pollution conditions, while the simpler LSTM remained the strongest general predictor.

# Reproducibility

The final experiment was run on an Apple M4 CPU using Python 3.11.13, TensorFlow 2.20.0, Keras 3.15.1, NumPy 2.3.3, pandas 2.3.3, and scikit-learn 1.7.2. The command was:

```bash
python air_quality_project.py --mode full --train-stride 2
```

The code automatically loads the UCI data if it is not already present. Final model files are under `models/full/`. Metrics, histories, model summaries, settings, and figures are under `results/full/`.

# References

[1] World Health Organization, *WHO Global Air Quality Guidelines: Particulate Matter, Ozone, Nitrogen Dioxide, Sulfur Dioxide and Carbon Monoxide*, 2021. <https://www.who.int/publications/i/item/9789240034228>

[2] S. Chen, "Beijing Multi-Site Air Quality," UCI Machine Learning Repository, 2017. <https://doi.org/10.24432/C5RK5G>

[3] A. Vaswani et al., "Attention Is All You Need," *Advances in Neural Information Processing Systems*, 2017. <https://arxiv.org/abs/1706.03762>

[4] Y. Liang et al., "AirFormer: Predicting Nationwide Air Quality in China with Transformers," *Proceedings of the AAAI Conference on Artificial Intelligence*, 2023. <https://doi.org/10.1609/aaai.v37i12.26676>

[5] S. Hochreiter and J. Schmidhuber, "Long Short-Term Memory," *Neural Computation*, vol. 9, no. 8, 1997. <https://doi.org/10.1162/neco.1997.9.8.1735>
