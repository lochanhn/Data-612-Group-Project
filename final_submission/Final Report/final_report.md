---
title: "Multi-Site PM2.5 Forecasting in Beijing"
subtitle: "A comparison of time and station attention"
author:
  - Lochan Hulibele Nagesh
  - Haneesh Kilaru
  - Abhinav Citigori
date: "DATA 612 Group Project"
fontsize: 11pt
geometry: margin=0.75in
header-includes:
  - |
    \usepackage{booktabs}
    \usepackage{float}
    \floatplacement{figure}{H}
---

# Abstract

We forecast hourly PM2.5 for the next 24 hours at 12 Beijing monitoring stations using the preceding 72 hours of pollution and weather measurements. **Our main contribution is adaptive station sharing. The Transformer learns how much to rely on a station’s own history and how much to use information from the monitoring network, separately for each station and forecast start time.** On validation across three seeds, adaptive sharing lowered high-pollution mean absolute error (MAE) from 116.86 to 108.70 µg/m³ relative to always using cross-station attention, while overall MAE rose from 28.00 to 28.36 µg/m³. Persistence had the lowest high-pollution error in that period. In the original historical test comparison, the LSTM achieved the lowest overall MAE, 44.12 µg/m³, 13.5% below persistence. The original spatio-temporal Transformer reached 47.72 µg/m³, 6.4% below persistence. The results show that the effect of cross-station information depends on which forecast errors matter.

# Problem statement

PM2.5 is an air pollutant associated with health risks [1]. An hourly forecast a day ahead gives residents and agencies time to respond when concentrations are expected to rise. Predictions based on one station’s history may miss patterns shared by other stations. We asked whether learning relationships across stations improves 24-hour forecasts, how much weather measurements contribute, and whether an emphasis on recent hours improves a temporal Transformer.

# Related work

Vaswani et al. [3] introduced the Transformer and scaled dot-product attention. We adapt its encoder blocks to hourly numerical observations and predict all 24 future hours with a regression head. AirFormer [4] applies separate temporal and spatial attention to nationwide air-quality forecasting. That separation motivated our design for Beijing’s 12 stations. We use a shared temporal encoder, learned station identifiers and a deterministic head that predicts corrections to persistence. The LSTM of Hochreiter and Schmidhuber [5] provides a recurrent comparison.

Zheng et al. [6] combined local and regional air-quality predictions using weather-dependent weights. Our adaptive experiment learns the weight from the station’s local and network representations and applies it inside the model before making a forecast. Shukla and Goel [7] found little improvement from adding a station graph on the same monitoring network under a shorter input history and a different model. Their results motivate measuring spatial benefits by forecast hour and pollution level. We use the literature to motivate our model and compare performance under one common forecasting protocol.

# Data preparation

The UCI Beijing Multi-Site Air Quality dataset [2] provides 420,768 hourly station records from 12 monitoring sites. The records cover March 2013 through February 2017 and include six pollutants and six weather variables. The Beijing Municipal Environmental Monitoring Center supplied the pollution measurements, which were matched to nearby China Meteorological Administration weather stations [2]. We joined the station files on a common hourly index. We carried observations forward within each station and filled remaining numeric gaps with training medians. Wind direction was carried forward and remaining gaps used the training mode. We encoded wind direction with training categories and represented hour, weekday and day of year with sine and cosine. Numeric scaling used training means and standard deviations.

The audit found zero duplicate station-hour keys. We processed and retained all 420,768 station-hour rows. The 382,168 complete rows and 38,600 rows with at least one gap are counts before filling. The audit counted 72,205 missing numeric cells and 1,822 missing wind directions. These totals count individual cells and can include several gaps in one row. All model inputs were finite after preparation.

| Split | Rows retained | Complete before filling | Measured PM2.5 | Filled PM2.5 |
|:--|--:|--:|--:|--:|
| Training | 315,648 | 284,217 | 309,276 | 6,372 |
| Validation | 52,992 | 49,600 | 51,690 | 1,302 |
| Test | 52,128 | 48,351 | 51,063 | 1,065 |
| **Total** | **420,768** | **382,168** | **412,029** | **8,739** |

Training-only exploration used observed readings. Monthly mean PM2.5 ranged from 42.8 to 150.5 µg/m³, and pairwise correlations between stations ranged from 0.78 to 0.97. These patterns motivated calendar features and a direct test of whether sharing station histories improves forecasts. The 33 inputs comprise six pollutants, five numeric weather measurements, 16 wind-direction indicators and six calendar features. We excluded row identifiers and used timestamps and station labels to align the input.

Each example contains a 72 × 12 × 33 input tensor and a 24 × 12 PM2.5 target. Each window belongs entirely to one chronological split. The original runs used every second training window (13,105 examples), and the follow-up used every fourth (6,553 examples). Evaluation used every available window in the corresponding period. Forecast windows overlap, so a single observed station-hour can count as a target at several horizons.

| Split | Period | Hours | Available windows |
|:--|:--|--:|--:|
| Training | Mar 2013–Feb 2016 | 26,304 | 26,209 |
| Validation | Mar–Aug 2016 | 4,416 | 4,321 |
| Test | Sep 2016–Feb 2017 | 4,344 | 4,249 |

# Architecture and significance

The persistence baseline repeats the latest measurement for each station, and the previous-day baseline reuses the last 24 hours. Each neural model starts from the persistence forecast and learns a correction for each future hour. The correction head starts with zero weights and biases, so its initial predictions reproduce persistence.

\begin{center}
\small
\begin{tabular}{@{}ll@{}}
\toprule
Stage & Output \\
\midrule
Hourly station inputs & $72\times12\times33$ \\
Shared temporal encoder and mean pooling & $12\times64$ \\
Station embeddings and spatial attention & $12\times64$ \\
Dense forecast correction and reshape & $24\times12$ \\
Add latest PM2.5 at each station & $24\times12$ forecast \\
\bottomrule
\end{tabular}
\end{center}

The temporal encoder projects each hourly feature vector to width 64 and adds learned time positions. Two encoder blocks use four attention heads, layer normalization, residual connections and a 128-unit feed-forward layer with GELU. Scaled dot-product attention combines values $V$ using weights derived from queries $Q$ and keys $K$.

$$
\operatorname{Attention}(Q,K,V)=
\operatorname{softmax}(QK^\top/\sqrt{d_k})V.
$$

In the original temporal Transformer, the mean of the 72 encoded hours becomes each station’s representation. The spatio-temporal version adds a station embedding and one attention block over the 12 representations. The temporal-only comparison isolates the effect of the station block and station embeddings together. A weather ablation keeps the spatial design and removes the meteorological variables. The LSTM receives the flattened station features at each hour and predicts corrections from its last hidden state. The temporal and spatial Transformers have 75,416 and 109,784 parameters, respectively. The LSTM has 136,736 parameters.

![Original spatial Transformer. The latest PM2.5 reading feeds the forecast directly. The attention path learns a correction for each hour and station.](../../results/full/plots/architecture.png){width=92% fig-pos=H}

## Project novelty

**The model learns when to rely on a station’s own history and when to draw more heavily on other stations.** The shared encoder first produces a local summary $l$ from that station’s history. Cross-station attention produces a network summary $s$. A sigmoid layer reads both summaries and outputs a weight $g$ between 0 and 1. The blend $(1-g)l+gs$ goes into the forecast head, which predicts 24 hourly corrections to persistence. A weight near 0 favors the local summary and a weight near 1 favors the network summary. The model can assign different weights to two stations at the same forecast time and to the same station on different days.

This adapts the idea of combining local and regional information [4, 6] at the level of a station’s learned representation. The gate adds 129 parameters to the always-spatial Transformer and uses one weight for all 24 horizons of a station’s forecast. The experiment holds the temporal encoder design and training settings fixed across the local-only, always-spatial and adaptive models. A separate replay holds the fitted adaptive model fixed and changes only whether the sharing weight can vary over time.

# Training and evaluation

We implemented the models in Python 3.11 using Keras 3.15.1 and TensorFlow 2.20.0. pandas and NumPy handled data preparation and scoring. Matplotlib and Seaborn produced the plots. The experiments ran on an Apple M4 CPU.

The original experiment used Adam at a learning rate of 0.001, Huber loss, batches of 64, dropout of 0.1 and seed 612. Training allowed up to 25 epochs and restored the weights with the lowest validation loss after four epochs without improvement. The follow-up compared learning rates 0.001 and 0.0005 on validation and used 0.001 for the four temporal variants. These fits used a 12-epoch cap and patience of three, with validation MAE for early stopping. We ran each configuration at seeds 612, 613 and 614. A challenger qualified if its mean validation MAE was at least 1% below the matching control and it beat the control in at least two paired seeds.

MAE averages the absolute difference between a forecast and its target. Root mean squared error (RMSE) gives heavier weight to large errors. Both are reported in µg/m³ after reversing standardization. High-pollution MAE includes targets at or above 186 µg/m³, the training period's 90th percentile. Forecast-hour comparisons average across locations and windows. The historical test period was held out during the original training. It had already been scored when the follow-up began, so the follow-up comparison on those dates is retrospective. We chose the variant using the validation results before scoring the follow-up test comparison. Seed 612 was fixed in the experiment plan.

# Results

## Original test comparison

All errors in the table are in µg/m³. Lower values indicate better performance.

| Model | MAE | RMSE | High-pollution MAE |
|:--|--:|--:|--:|
| Previous-day seasonal | 72.23 | 106.16 | 123.22 |
| Persistence | 51.01 | 84.26 | 91.99 |
| Spatio-temporal without weather | 49.20 | 77.42 | 88.03 |
| Spatio-temporal Transformer | 47.72 | 77.45 | 91.40 |
| Temporal Transformer | 47.45 | 76.56 | 96.28 |
| LSTM | **44.12** | **72.20** | **87.75** |

The spatio-temporal Transformer beat persistence by 3.28 µg/m³. Its average error was 0.28 higher than the temporal Transformer, while its high-pollution error was 4.88 lower. Adding weather to the spatial model lowered overall error from 49.20 to 47.72, with higher high-pollution error. The LSTM had the lowest error on both measures. At hour 24 the LSTM reached an MAE of 60.71, compared with 64.85 for the spatio-temporal Transformer and 72.22 for persistence.

Using only the 1,198,450 forecast-target pairs with measured PM2.5 (of 1,223,712 total), the LSTM, temporal Transformer, spatial Transformer and persistence had MAEs of 44.41, 47.67, 48.07 and 51.46 µg/m³, respectively. Across 187,680 measured high-pollution pairs, the spatial and temporal Transformer MAEs were 91.71 and 96.01 µg/m³. The LSTM still led on overall MAE, and the trade-off between temporal and spatial attention remained.

\clearpage

![Historical test MAE by forecast hour. Error rises with the forecast horizon, and the LSTM finishes with the lowest hour-24 error.](../../results/full/plots/horizon_mae.png){width=76% fig-pos=H}

## Follow-up temporal Transformer

The follow-up compares four versions of the temporal Transformer. The control averages the encoded hours. One variant uses the last encoded hour, which can still attend to the entire input. A second adds the change in standardized PM2.5 over the previous one and six hours within each window. A fourth applies both changes. The two differences are zero for their respective first one and six hours. This setup tests whether information about recent changes helps the forecast.

| Method | Mean validation MAE | Seed SD | Wins vs. control |
|:--|--:|--:|--:|
| Mean of encoded hours (control) | 29.84 | 0.22 | – |
| Last encoded hour | **28.97** | **0.08** | **3/3** |
| Mean and PM2.5 changes | 30.13 | 0.52 | 1/3 |
| Last hour and PM2.5 changes | 29.34 | 0.52 | 2/3 |

The last-hour variant had the lowest mean validation MAE. On the 1,213,376 originally observed targets, it reduced three-seed mean MAE by 0.90 µg/m³. The LSTM reference averaged 29.60 across three seeds on validation. The rankings from validation and the historical test period differ, so the comparisons should be interpreted in their respective periods.

| Frozen test comparison (seed 612) | MAE | RMSE | High-pollution MAE |
|:--|--:|--:|--:|
| Matched temporal control | 46.96 | **75.23** | **98.05** |
| Last encoded hour | **46.75** | 75.71 | 108.79 |

The selected variant lowered overall historical test MAE by about 0.2 µg/m³ (0.44%). RMSE rose by 0.48, and high-pollution MAE rose by 10.74. Its biggest gain among the reported forecast hours was at hour 6, where MAE fell from 37.22 to 36.35. At hour 24, MAE rose from 63.11 to 63.38. The original LSTM run still had the lowest historical test MAE across the project.

![An example Gucheng event from the original test period. The plotted models miss the full size of the observed peak.](../../results/full/plots/forecast_example.png){width=55% fig-pos=H}

## Adaptive station sharing

All three Transformer variants use the last-hour encoder. The local control uses its station’s history, the always-spatial control uses the station-attention output, and the adaptive model uses the learned blend. The adaptive model has 109,913 parameters.

![The adaptive model combines the local representation with the output of station attention. Both routes use the same temporal encoder.](../../results/station_gate/adaptive_architecture.png){width=78% fig-pos=H}

The table gives three-seed mean errors in µg/m³ from 1,213,376 measured validation forecast-target pairs, including 45,531 measured high-pollution pairs. The validation rule required at least a 1% MAE reduction, two paired seed wins and no increase in mean peak MAE against both Transformer controls.

| Model | MAE | RMSE | High-pollution MAE |
|:--|--:|--:|--:|
| Persistence | 32.48 | 51.87 | 77.44 |
| Previous-day seasonal | 44.09 | 65.57 | 110.38 |
| LSTM | 29.35 | 45.61 | 122.36 |
| Local Transformer | 28.59 | 44.01 | 122.17 |
| Always-spatial Transformer | 28.00 | 42.90 | 116.86 |
| Adaptive sharing | 28.36 | 42.92 | 108.70 |

**Adaptive sharing lowered high-pollution validation MAE by 7.0% relative to always-spatial attention.** It also improved on the local Transformer on both error measures. Always-spatial attention had the lowest overall validation MAE and beat the adaptive model on that metric at all three seeds. Persistence had the lowest high-pollution MAE during this period. The adaptive model fell short of the preset validation rule, so its evaluation ended at validation. The original historical comparison remains the basis for the overall test ranking.

We replayed each fitted adaptive model using a constant sharing weight for each station, calculated from its training forecasts. Letting the weight vary reduced MAE by an average of 0.28 µg/m³ across the three seeds and improved MAE in every seed. The replay held all trained model parameters fixed and changed only the sharing weights supplied to the output head.

![MAE by forecast hour on measured validation targets, averaged across three seeds.](../../results/station_gate/validation_horizon_mae.png){width=65% fig-pos=H}

# Live demonstration

The demo takes a station and forecast start time, loads the trained checkpoints and prints 24 hourly predictions in µg/m³ alongside the historical targets. The presentation uses Gucheng on January 1, 2017. Its MAE was 59.00 for persistence, 64.57 for the spatial Transformer and 93.01 for the LSTM. This one-day example shows how to run and interpret a forecast. The full historical comparison above measures performance across the complete test period.

Run `python -m final_submission.demo_forecast` from the extracted archive.

# Limitations and future work

**Generalization across seasons and sites.** The dataset covers one city, and the adaptive model was scored on one six-month validation period. Repeating training with three seeds measures sensitivity to initialization and training order within that period. Overlapping windows can also share the same measured targets. A follow-up should lock model settings before evaluation on a later, untouched period that includes multiple seasons. Reporting errors by season and station, with uncertainty estimated over contiguous blocks of days, would show how stable the results are.

**Sudden pollution spikes and missing readings.** The models can underestimate rapid rises, as the Gucheng example shows. Carrying the last reading forward can also smooth input peaks during gaps. Measured-only scoring removes filled readings from the error calculation, while missing inputs still require handling. A follow-up could give the model a missing-reading indicator and the time since its last measurement, then compare a loss that gives more weight to high-pollution errors. Overall MAE, high-pollution MAE and RMSE would show whether better peak forecasts come at the cost of larger errors elsewhere.

**Weather and station context.** The model uses past weather, learned station identifiers and a single sharing weight for all 24 forecast hours. Future experiments could test weather forecasts issued before prediction time, distance and wind direction between stations, or sharing weights that vary by forecast hour. Compare each change with the LSTM, persistence and both Transformer controls under the same protocol. The target for a follow-up is lower high-pollution error while preserving overall accuracy on a new holdout.

# Group contributions

The three group members jointly designed the forecasting approach, model comparisons and evaluation. Work was divided across three parallel areas.

- **Lochan Hulibele Nagesh** worked on dataset preparation, chronology and window checks, and initial experiment runs.
- **Haneesh Kilaru** worked on the persistence, seasonal and LSTM comparisons and the initial results tables.
- **Abhinav Citigori** worked on the Transformer and weather comparisons and the related-work review.

# Source code, data and reproduction

The standalone `DATA612_Source_and_Data.zip` includes the original UCI data, dependencies, source, checkpoints and results. Start with `air_quality_project.py` for data preparation, training and evaluation. The follow-up runners and retraining command are listed in the bundled README.

After extracting the ZIP, use Python 3.11 to install the dependencies and replay the historical test and three-seed adaptive validation comparisons from the saved checkpoints.

```sh
python -m pip install -r requirements.txt
python -m final_submission.replay_evaluation --all-models
python -m final_submission.replay_evaluation --adaptive-validation
```

[Private project repository](https://github.com/lochanhn/Data-612-Group-Project)

# References

1. World Health Organization. *WHO Global Air Quality Guidelines*. 2021. <https://www.who.int/publications/i/item/9789240034228>
2. S. Chen. *Beijing Multi-Site Air Quality*. UCI Machine Learning Repository, 2017. CC BY 4.0. <https://doi.org/10.24432/C5RK5G>
3. A. Vaswani et al. *Attention Is All You Need*. NeurIPS, 2017. <https://arxiv.org/abs/1706.03762>
4. Y. Liang et al. *AirFormer: Predicting Nationwide Air Quality in China with Transformers*. AAAI, 2023. <https://doi.org/10.1609/aaai.v37i12.26676>
5. S. Hochreiter and J. Schmidhuber. *Long Short-Term Memory*. Neural Computation, 1997. <https://doi.org/10.1162/neco.1997.9.8.1735>
6. Y. Zheng et al. *Forecasting Fine-Grained Air Quality Based on Big Data*. KDD, 2015. <https://doi.org/10.1145/2783258.2788573>
7. S. Shukla and G. Goel. *Does a Station Graph Help? Multi-Horizon PM2.5 Forecasting at Twelve Beijing Monitoring Stations*. IJCSE, 2026. <https://ijcseonline.org/index.php/j/article/view/7606>
