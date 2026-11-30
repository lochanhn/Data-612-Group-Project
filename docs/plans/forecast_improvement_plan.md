# Beijing air quality forecasts — implementation plan

## What the team is trying to improve

At each of 12 Beijing stations, we know the last 72 hours of pollution and weather readings. We want to predict PM2.5 at that station for each of the next 24 hours. One forecast therefore contains 24 × 12 numbers. MAE is the average distance between a prediction and its target, measured in µg/m³. Lower is better. It is an error measure, not a percentage.

| Original test period, September 2016 through February 2017 | MAE |
|---|---:|
| Repeat the same hours from the previous day | 72.23 |
| Repeat the latest reading | 51.01 |
| LSTM | 44.12 |
| Temporal Transformer | 47.45 |
| Transformer using time and station relationships | 47.72 |
| Same station-and-time model without weather | 49.20 |

The original temporal Transformer reduced error by about 7% versus repeating the latest reading. The LSTM reduced it by about 13.5%. The project already demonstrates a useful Transformer and has a credible competitor. The next question is whether the Transformer can better recognize a rise or fall in pollution. Beating the LSTM is a separate, harder goal. Record either outcome.

The strongest lead comes from the implementation. The temporal encoder averages 72 encoded hours into one vector. Its forecast already starts from the latest PM2.5 reading, but only the averaged vector determines how much to move away from that reading. An average can make a recent change harder to distinguish. Test whether emphasizing the end of the input helps. A second lead is to include explicit short-term changes so the model does not have to infer them from hourly levels. Both are hypotheses.

## Starting point and boundaries

- Work in the Group Project directory. Existing entry points are air_quality_project.py, run_validation_experiments.py and verify_validation_experiments.py. The original scores are in results/full/metrics.csv.
- Three of 16 planned validation fits have a completed record. At seed 612, LSTM MAE was 29.346 at learning rate 0.001 and 29.468 at 0.0005. The temporal Transformer scored 29.950 at 0.001. Repeating the latest reading scored 32.563 on this period. These scores cover March–August 2016. Comparing 29.346 against the winter-inclusive test score of 44.12 would give a misleading impression of improvement.
- The training period ends in February 2016. Use the original chronological partitions, sorted station order, 72-hour input, 24-hour horizon, original preprocessing and existing metrics. No future observed weather or future station readings may enter model inputs. Fit any new scaling statistics exclusively to training data.
- Keep all existing full-run and validation artifacts. The validation manifest hashes air_quality_project.py. Preserve that module byte-for-byte throughout the follow-up. Put experimental code in a separate Python module and import its existing helpers. Keep report and presentation work paused.
- The historical test scores are known. Do not use them to choose a configuration, seed, blend or stopping point. This dataset cannot supply a second genuinely unseen copy of that same test period.

## Step 1 — finish the controlled reference experiment

From the project directory, using the existing Mac environment, run these in order:

```sh
../.venv/bin/python run_validation_experiments.py
../.venv/bin/python verify_validation_experiments.py
```

Run the verifier only after the runner exits successfully. The runner checks its manifest and skips completed records. A checkpoint without a completed record is a partial run. Let the runner restart that fit. If the manifest differs, identify the difference before proceeding. Do not delete the manifest or substitute incomplete measurements.

The existing design compares two learning rates at seed 612 for each of four models. It repeats the selected rate at seeds 613 and 614. Expect 16 distinct fits, four selected settings, and one three-seed summary per model. Require verification.json to report success. Save the temporal Transformer's selected learning rate for step 2. Use the three matching temporal runs as the control and retain the LSTM as a benchmark.

## Step 2 — test two ideas in four combinations

Use the temporal Transformer with all original features as the starting model. Make just two switches. The four rows below specify the complete search.

| ID | Encoder output used to predict corrections | Additional input channels per station |
|---|---|---|
| A | Mean across all 72 encoded hours | None |
| B | Last encoded hour | None |
| C | Mean across all 72 encoded hours | 1-hour and 6-hour PM2.5 changes |
| D | Last encoded hour | 1-hour and 6-hour PM2.5 changes |

**Pooling switch.** For B and D, take the last vector after temporal_output_norm. Each encoded hour can already attend to all 72 input hours. Use a serializable Keras operation such as Cropping1D((71, 0)) followed by Flatten. Keep the station-wise shared encoder, existing position embeddings, correction head, and last-value residual forecast. Retain the original pooling for A and C. No spatial block in these four rows.

**Trend switch.** For C and D, form two additional channels inside each 72-hour input window. For station s, hour t and lag k in {1,6}, use scaled_PM[t,s] minus scaled_PM[t-k,s] when t >= k, otherwise zero. This is the change in units of the original training PM2.5 standard deviation. Use the existing scaled PM2.5 channel. Concatenate the changes after existing features, never to the targets. Implement once as a registered, serializable input layer before station encoding. Build the residual forecast from the original PM2.5 channel. Unit check with a window whose PM increases by one scaled unit per hour at one station and is constant at another. Expect 1 and 6 after the respective warm-up at the first station, and zeros at the second.

**Training and storage.** For identical hardware and software reuse verified A predictions at the selected learning rate from step 1. For B, C and D run seeds 612, 613 and 614 each, nine new fits in total. If moving step 2 to Zaratan after completing step 1 on Mac, rerun A for all three seeds on the GPU as well and use those as the paired controls. Use the same backend and precision within the comparison. Do not combine Mac and GPU seeds to construct one model average.

Use the step 1 selected temporal learning rate for every row. Hold constant Adam, Huber loss, maximum 12 epochs, batch 64, training stride 4, patience 3, dropout 0.1, width 64, four heads, feed-forward width 128 and two temporal blocks. Set the seed before building the model and pass it to the training dataset shuffle. Monitor val_scaled_mae and restore best weights. Call train_neural_model with evaluation_split="validation" explicitly. Validation stride is 1. Use exactly the same 4,321 validation origins for every row.

Create run_forecast_improvements.py with explicit flags for variant, seed and stage (validation or frozen evaluation). Default to validation. For validation, remove the test arrays as in the existing runner. Use results/forecast_improvements/<unique_run_name>/ with matching model directory and prefix each run name with improvement_ to avoid collisions. Record the settings, code hash, package versions, hardware, epoch history, checkpoint, ordered station names, and validation predictions in original units. Write a completion record last. On restart, skip only if the settings match and required artifacts exist and pass checks.

Before training all rows, run one batch forward and backward on training windows for each switch combination. Check input/target alignment, finite loss, prediction shape (batch, 24, 12), successful checkpoint reload and equal predictions before/after reload. With a fresh zero-initialized correction head, every horizon should initially repeat the most recent station reading. Discard smoke-test weights and reset seeds before scored fits.

## Step 3 — choose the result before opening the test data

1. For each seed and variant, calculate validation MAE, RMSE and MAE when the target exceeds the existing training-derived high-pollution cutoff, using the exact inequality in metric_summary. Also calculate MAE by station and forecast hour. Check all predictions are finite and have shape (4321, 24, 12). Recompute the MAE from saved predictions and targets. Require agreement with the stored value within 0.001 µg/m³.
2. For each variant, average its three per-seed MAEs. Show the sample standard deviation and the three paired differences against A. For context list the LSTM's three-seed validation result from step 1, labelled by backend if different. A standard deviation across three seeds describes training variability, not uncertainty across seasons.
3. Predeclare a practical decision rule. A challenger qualifies only if its mean MAE is at least 1% lower than A's and its MAE beats A at two or more of the three matched seeds. The 1% threshold is a project choice to avoid promoting a negligible gain. Select the qualifying variant with lowest unrounded mean MAE. Break an exact tie in B, C, D order. If none qualifies, retain A. Report any deterioration on high-pollution readings alongside the overall change.
4. Save a frozen selection record with the scores, decision, common learning rate, and seed 612 as the representative checkpoint for every variant. Do not select the luckiest seed. Interpret B versus A as the pooling effect, C versus A as the trend effect, and D versus B and C as the effect of combining the two changes.
5. As a scoring check, retain a raw PM2.5 observation mask before forward filling. Align it by forecast timestamp and station, and repeat validation MAE using only originally observed targets for A and the selected variant. Report the count and any reversal. Keep the existing all-target metric for historical comparability. The mask is for diagnosis and must never enter future inputs.

## Step 4 — run the frozen comparison once and stop

After recording the choice, use the frozen seed-612 checkpoint for A and for the selected model on the original 4,249 test windows. If A was retained, score it once. Use the original train-fitted scaler. Do not retrain, blend checkpoints, or change settings based on these outcomes. Distinguish this retrospective comparison from evaluation on a new unseen dataset.

Save one table containing the matched control, selected configuration, persistence and historical full-run comparators clearly labelled. Give MAE in original units, RMSE, high-pollution MAE and relative change against the matched control. The historical full runs used a different training budget. Attribute the effect of the new design using the matched control. Show hours 1, 6, 12 and 24 and verify that per-horizon MAEs average to the overall MAE on the complete tensor. Report whether validation improvement carried into the later period. A flat or worse result is a valid completion. Stop after recording the results. Report and slides are a separate task.

## Where to run this

**Mac route.** The project already has a working local environment. One completed temporal validation fit took about four minutes; this is one observed time, not an estimate for every model. Start here unless keeping the laptop available for repeated jobs is inconvenient.

**Zaratan route.** The advantage is running several independent trials or working while the laptop is off. Use these steps if the team chooses the cluster:

1. Locate the Zaratan welcome email sent to the UMD account. Check the course allocation and GPU access. Connect from a terminal using `ssh YOUR_DIRECTORY_ID@login.zaratan.umd.edu`. Verify the first-login fingerprint against UMD’s published list. Use campus VPN or follow the Duo prompt. Only the account holder enters credentials and approves MFA. [UMD connection guide](https://hpcc.umd.edu/getting-started/connecting/)
2. On the cluster create a work directory with `mkdir -p ~/pm25-project`. From the Mac project directory transfer the Python files, requirements.txt and data/raw using rsync over SSH. For example, after the new runner exists, use `rsync -av *.py requirements.txt data YOUR_DIRECTORY_ID@login.zaratan.umd.edu:~/pm25-project/`. Transfer the verified selected settings separately if step 1 ran locally. Keep a separate directory for cluster outputs when copying results back.
3. Create a fresh Linux environment in the cluster work directory. Use the course-supported Python and TensorFlow GPU environment if provided. Match the versions in requirements.txt where supported. Check the Python/CUDA modules available on the cluster before creating the environment. Capture Python, Keras, TensorFlow, driver and GPU versions. Conduct a one-batch probe inside a Slurm GPU allocation and verify TensorFlow lists a GPU. If not, fix the environment before scheduling the grid. Do not run training on a login node.
4. Make a separate Slurm script for the new runner. The existing scripts/run_zaratan.slurm launches the original full experiment and writes to the original output paths. For the new job, set the working directory to ~/pm25-project, activate the verified environment, and launch one validation variant and seed per job. Request one GPU of a type available to the course allocation. UMD documents the syntax `sbatch -A ACCOUNT --gpus=TYPE:1 SCRIPT`. Substitute the actual allocation and GPU type. Set CPU, memory and wall time using the pilot as a guide. Use `squeue -u "$USER"` to check the queue. Run the summary and selection only after all required records are complete. [UMD job submission](https://hpcc.umd.edu/kb/submitting-jobs/)
5. Copy the experiment results and checkpoints back and verify counts, metrics and checkpoint reloads before using them. If allocation or queue access is unavailable, the same bounded experiment can run on the Mac.

## Completion checklist

- [x] Finish and verify all 16 existing reference fits.
- [x] Implement the two switches, run the synthetic trend check and checkpoint smoke tests.
- [x] Complete the four-row validation comparison at three matched seeds.
- [x] Audit predictions and write the frozen selection record.
- [x] Run the observed-target diagnostic and one frozen historical test comparison.
- [x] Return the actual MAE change, high-pollution trade-off, hardware used and paths to saved evidence. Stop before report or slide work.

The Mac CPU runs are complete. The latest-hour variant (B) won all three paired validation comparisons. Its mean validation MAE fell from 29.84 to 28.97 µg/m³. The observed-only check agreed. On the historical test period, MAE fell from 46.96 to 46.75 µg/m³, while MAE on high-pollution readings rose from 98.05 to 108.79 µg/m³.

- [Reference verification](../../results/validation_experiments/verification.json)
- [Validation summary](../../results/forecast_improvements/validation_summary.csv)
- [Frozen selection and observed-target check](../../results/forecast_improvements/frozen_selection.json)
- [Historical test comparison](../../results/forecast_improvements/frozen_evaluation/test_comparison.csv)
- [Historical test scores by selected forecast hour](../../results/forecast_improvements/frozen_evaluation/test_selected_hours.csv)
