# Concepts for newcomers

This page explains, in plain words, the weather and machine-learning ideas used in the repository. You do not need
to know weather forecasting beforehand; each section gives an example and names the module involved.

## 0. What question does the project answer?

> **Which weather forecast can you trust in Vietnam, and how much better is a blend of them?**

For four cities (Hanoi, Da Nang, Ho Chi Minh City, Da Lat), the project forecasts every day for 1 to 5 days ahead:

- the **daily mean temperature** (°C), as a distribution (a central value and an interval);
- the **probability of rain** (daily precipitation > 1 mm).

It has two tracks:

| Track | Idea | Modules |
|---|---|---|
| ML on ERA5 | learn from the observed weather history (LightGBM, Ridge / logistic regression) | `features`, `models`, `validation`, `pipeline` |
| Benchmark and blend | score existing forecast models from around the world, then blend them | `nwp_archive`, `foundation`, `blend` |

The second track is the main direction now (roadmap #39): a small ML model trained on one place's history rarely
beats global physics models run on supercomputers, but blending and correcting them for each place does work, and is
useful.

## 1. Why not split train and test at random?

Weather data is a **time series**: today depends strongly on yesterday. A random split lets the model learn from
tomorrow to predict today. Scores look great but mean nothing in practice. This mistake is **look-ahead bias**.

The project uses **walk-forward validation** instead: train on the past, test on the period right after, move
forward and repeat. An **embargo `gap >= horizon`** between train and test keeps their labels from overlapping.

## 2. Lead time and the issue day

A forecast for **target day D** made **N days ahead** (lead N) is issued at the end of day **D − N**. It may only use
what was known then.

Example: a forecast for Friday at lead 3 is issued on Tuesday evening. It cannot know Wednesday's temperature.

Every feature and every forecast source has a **tamper test**: overwrite all data from some day on with absurd
values, run again, and check that the forecasts issued before that day **do not change**. If they change, the code
reads the future. See `test_features_do_not_use_future_data` and `test_forecasts_do_not_use_data_after_the_issue_day`.

## 3. Design and holdout: one real exam

| Period | Used for |
|---|---|
| **Design** | every choice: features, models, thresholds, training window, blending method |
| **Holdout** | scored **once**, on a frozen configuration, after all 5 members agree |

Like studying with practice papers (Design) before the exam (Holdout): if you look at the exam and then change your
answers, the grade means nothing. Each experiment records **how many configurations were tried**, failures included.

- ERA5 track: the holdout starts at `holdout_start = 2025-01-01` (#12).
- Blend track: archived forecasts of many models only start in 2024, so the team is deciding on a separate blend
  holdout from 2026-01-01, applied only **after** the ERA5 holdout has been run (#29).

## 4. Persistence and Climatology: the minimum bar

- **Persistence**: "tomorrow is like today". Simple, but hard to beat at lead 1 for temperature.
- **Climatology**: "what this day of the year usually looks like" (a smooth seasonal curve, fitted only on data
  before the issue day). A model that only knows "summer is hot, winter is cold" will not beat it.
- **Skill score > 0** means beating that bar. Every result is reported against **both**.

## 5. NWP, AI weather models and foundation models

| Kind | Examples | How it works |
|---|---|---|
| **Physics-based NWP** (numerical weather prediction) | ECMWF IFS (Europe), GFS (US), ICON (Germany), JMA (Japan), UKMO (UK), GEM (Canada) | solves the physical equations of the atmosphere on a global grid on supercomputers |
| **AI weather models** | ECMWF AIFS, GraphCast | neural networks trained on decades of reanalysis; much faster to run than NWP |
| **Time-series foundation models** | Chronos-Bolt, TimesFM 2.5 | trained on thousands of arbitrary series; forecasts "zero-shot" from one place's history alone |

The project **does not run** NWP or AI weather models. It reads their archived forecasts, per lead, from Open-Meteo
(`meteo.nwp_archive`), so no GPU is needed. Chronos-Bolt and TimesFM 2.5 run here on a CPU (`meteo.foundation`).

So far: the foundation models only see one place's history and are worse than the NWP models almost everywhere
(experiment [#52](https://github.com/Yii-de/meteo-ml/issues/52)). For temperature they only help in Ho Chi Minh City,
where temperature varies little; TimesFM 2.5 is slightly better than Chronos-Bolt for temperature, not for rain.

## 6. The truth used for scoring: ERA5

**ERA5** is a **reanalysis** by Copernicus / ECMWF: it combines every available observation with a physics model to
rebuild past weather on a regular grid (about 9–25 km), with no missing days. The project pins the `era5_seamless`
source so the series never switches source.

Limit: ERA5 is smooth and can differ from a weather station at one point. Issue #30 checks ERA5 against NOAA GHCN
stations (Noi Bai, Tan Son Hoa, Da Nang).

## 7. `nwp_mean`: the blend's main reference

`nwp_mean` is the **equal-weight mean of the NWP and AI models** forecasting that day. Anyone gets roughly this for
free (weather apps do much the same). So the right question for the blend is not "does it beat Persistence?" (easy)
but **"is it better than `nwp_mean`?"**

A comparison is only fair **on the same days**: a model with 135 days of data can look very good just because those
135 days were easy. Skill against `nwp_mean` is therefore always computed on exactly the days the source has a
forecast.

## 8. How the blend works

**Step 1: bias correction.** Each model is systematically off at each place. In Hanoi, for example, GFS runs about
1 °C warmer than ERA5. Subtracting the recent mean error already helps a lot. Meteorologists call this **MOS**
(model output statistics).

**Step 2: a weighted mix that gives a distribution (EMOS).** EMOS (ensemble model output statistics, Gneiting et al.,
2005) forecasts temperature as a **Gaussian**:

- its **centre** μ is a linear mix of the models, Persistence and Climatology. Models that tend to be right at that
  place get more weight;
- its **width** σ grows when the models **disagree**: the more they argue, the less certain the forecast.

The parameters minimise the **CRPS** (section 9) on the **last 180 days** (a rolling window): model biases change with
the season, so recent data is more relevant. The blend is refit every 30 days.

**Step 3: calibrating the width.** Fitted on its own training days, EMOS sees smaller errors than it will make on new
days, so its interval is too narrow (the 80% interval held only about 70% of days). The blend measures how much
larger its **earlier** errors were than σ (using only days already observed at the issue day) and stretches σ by that
factor (`spread_factor`). After this step the 80% interval holds 77–83% of days in all 4 cities and 5 leads.

**Rain:** logistic regression on the models' rain amounts, the **share of models forecasting rain**, Persistence and
the seasonal rain frequency. The output is a rain probability.

## 9. Scoring probabilistic forecasts

- **CRPS** (continuous ranked probability score): the error of the **whole distribution** against the truth, in °C.
  For a single-valued forecast, CRPS equals the absolute error (MAE). A good distribution is both **in the right
  place** and **only as wide as needed**: too wide is useless, too narrow is often wrong.
- **`crps_skill`** = 1 − CRPS / CRPS(`nwp_mean`). +0.30 means 30% less error than `nwp_mean`.
- **`cover80`**: the share of days whose true temperature falls inside the blend's **80% interval**. A calibrated
  forecast has `cover80` ≈ 0.80; lower is overconfident, higher is too cautious.

## 10. Scoring rain forecasts

- **Brier score**: the mean of (forecast probability − 0 or 1)². Lower is better. Forecasting 70% and getting rain
  costs (1 − 0.7)² = 0.09.
- **`bss`** (Brier skill score) = 1 − Brier / Brier(`nwp_mean`); **`bss_vs_clim`** is the same against Climatology.
- **CSI** (critical success index) = $\frac{TP}{TP + FP + FN}$: the meteorological standard when rain is rare, because
  it ignores the easy dry days forecast correctly (TN).
- **Cost-loss economic value**: how much a user saves by deciding with the model's rain probability (for example,
  whether to cover goods) instead of with climatology alone.

## 11. Reading the leaderboard

`python -m meteo.blend --all` writes `results/blend_leaderboard_design.csv`: one row per (city, lead, source).

| Column | Meaning |
|---|---|
| `rank` | rank by `crps_skill` within the same city and lead (1 = best) |
| `n` | number of days scored; a small `n` means a weaker conclusion |
| `crps_skill`, `bss` | skill against `nwp_mean` on the same days (positive is better) |
| `mae`, `rmse`, `bias` | temperature error (°C); `bias` > 0 means forecasting warmer than reality |
| `crps`, `cover80`, `brier`, `bss_vs_clim` | see sections 9 and 10 |

The latest results are in the [README](https://github.com/Yii-de/meteo-ml/blob/main/README.md) and PR #40.

## 12. Glossary

| Term | Meaning |
|---|---|
| Lead time | how many days ahead the forecast is made |
| Look-ahead bias | accidentally using future information in training or evaluation |
| Walk-forward | train on the past, test on the next period, move forward in time |
| Reanalysis | past weather rebuilt from observations and a physics model (ERA5) |
| NWP | numerical weather prediction with a physics model |
| Zero-shot | using a pretrained model without training it on your data |
| MOS / EMOS | statistics on model output: bias correction / blending into a distribution |
| CRPS | error of a whole forecast distribution |
| Calibration | probabilities and intervals that match how often things really happen |
| Holdout | data kept aside and scored only once, at the end |
