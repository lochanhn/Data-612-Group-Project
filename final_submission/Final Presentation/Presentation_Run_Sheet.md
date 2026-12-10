# DATA 612 presentation run sheet

The session is **20 minutes of presentation, including the demo, then 7 minutes of Q&A**. Use PowerPoint Presenter View for the spoken script. The presenter assignments and actions below are for rehearsal.

| Presentation clock | Speaker | Slides | What to cover |
| --- | --- | --- | --- |
| 0:00–5:55 | Lochan | 1–5 | Opening question, project overview, problem and proposed solution |
| 5:55–13:15 | Haneesh | 6–10 | Tools, architecture and live demo. Aim to start the demo at 10:55. |
| 13:15–20:00 | Abhinav | 11–14 | Evaluation, baseline comparisons, follow-up, limitations and closing |
| 20:00–27:00 | All three | Q&A | Share questions by topic |

The notes contain about 2,020 words. At 112 words per minute, the spoken portion runs about 18 minutes. The remaining time covers pointing to the diagram and results, slide changes, handoffs and the terminal run. Treat the times as rehearsal targets. If the first two speakers run long, read hour 1 and hour 17 in the demo and move straight to the one-day scores. Keep the closing and the full-test comparisons.

## Live demo on slide 10

Run the existing Python forecast from the terminal. It loads the two trained checkpoints and uses a historical window. This is fast enough for a live presentation and shows the model doing the actual prediction.

### Set up before presenting

1. Use the laptop you plan to present from. In the project folder, confirm these paths exist.
   - `models/full/spatiotemporal_transformer.keras`
   - `models/full/lstm.keras`
   - `data/raw/` with the prepared dataset or the included UCI archive
2. If you are using a fresh checkout, extract the source and data ZIP from **Final Report** into a working directory and use that as the project folder. The ZIP has the checkpoints and the dataset. Follow the README to install the dependencies in a Python environment, activate it, and use `python -m final_submission.demo_forecast`.
3. Run the command below once during rehearsal. Confirm it prints Gucheng, the January 1, 2017 start, and all 24 rows. Increase the terminal font until it can be read from the back of the room. Open the backup MP4 locally and check both picture and audio on the room setup.

From the existing Group Project folder on Lochan’s Mac:

```bash
../.venv/bin/python -m final_submission.demo_forecast
```

### During the presentation

1. On slide 10, read the first paragraph of the notes. Switch to the terminal and press Enter on the prepared command. The checked run completed in **8.4 seconds**. Allow around 15 seconds for the switch and run.
2. Point to **hour 1** and read across Target, Persistence, Transformer and LSTM. The readings are 497.0, 513.0, 511.6 and 504.1 µg/m³. Then point to **hour 17**, where the target reached 608.0 and the Transformer forecast 487.9.
3. Point to the one-day MAEs at the bottom. Persistence scored 59.00, the Transformer 64.57 and the LSTM 93.01. A single day demonstrates how the model runs and where it can miss. Abhinav’s next slides compare performance across the test period.
4. If the run fails or stalls, start [the 75-second narrated backup video](DATA612_Backup_Demo.mp4). It shows the captured command and its output, including the same two hours and scores. After playback, hand the presentation to Abhinav.

## Q&A reference

| Question | Answer |
| --- | --- |
| What are we predicting? | The next 24 hourly PM2.5 concentrations at each of 12 Beijing stations from the prior 72 hours of pollutant, weather and calendar data. |
| Why does the forecast head predict a correction? | The most recent reading gives a simple starting guess. The network learns how much to raise or lower it separately for each station and hour. |
| How do the models use other stations? | The time encoder builds one summary per site. Station attention lets each summary draw on the other sites before the forecast head outputs a correction. |
| Can the models see future measurements? | They receive the 72 hours before the forecast starts. The target values are used to score predictions. Windows stay within their chronological split, and scaling values come from training. |
| What should we say when persistence wins the demo? | That is the outcome on one Gucheng day. Across the original test period, the LSTM had the lowest overall MAE at 44.12 compared with 51.01 for persistence. |
| Did station attention help? | In the original test comparison, adding station attention raised overall MAE slightly from 47.45 to 47.72 and lowered high-pollution MAE from 96.28 to 91.40. |
| Did Zaratan produce the reported results? | The reported experiments ran on an Apple M4 CPU. Zaratan HPC provides a GPU option through Slurm. |


## Q&A on the adaptive-sharing follow-up

The follow-up gave each station a learned weight for blending its own history with information from all 12 stations. On validation, always using station attention had the lowest overall error at 28.00 µg/m³. Adaptive sharing lowered high-pollution MAE from 116.86 to 108.70 versus always using station attention, with a higher overall MAE of 28.36. The separate historical test table in the deck still supports the LSTM as the best overall model in that comparison.
