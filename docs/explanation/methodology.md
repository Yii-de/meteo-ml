# Methodology

## The question each forecast answers

At the end of day `t` (the issue time), forecast a quantity of day `t + h`:

- `temp`: the daily mean 2 m temperature (regression);
- `rain`: whether daily precipitation exceeds `rain_threshold_mm` (1 mm), as a probability (classification).

The truth is the ERA5 reanalysis from Open-Meteo, pinned to `era5_seamless` so the series has no source break.

## No look-ahead

Features at time `t` use only observations at `<= t`: lags, backward rolling windows, forward fill. Never negative
shifts, centred windows, back-fill, interpolation or statistics of the whole series. Every feature family has a
test that corrupts all rows after `t`, rebuilds the features and checks that rows `<= t` are unchanged.

## Walk-forward validation

An expanding (or sliding) training window is followed by a test fold; the model is refit for every fold. An embargo
of `gap >= horizon` bars between train and test prevents overlapping labels from leaking. Climatology, calibration
and thresholds are fitted only inside the training fold (thresholds on its tail).

## Design and holdout

| Period | Use |
|---|---|
| Design (`< holdout_start`) | every choice: features, models, thresholds, configurations |
| Holdout (`>= holdout_start`) | evaluated **once**, on the frozen configuration, after all 5 members agree |

The number of configurations tried on the Design period is recorded with every experiment, including negative
results.

## References every model must beat

| Reference | Forecast | Why |
|---|---|---|
| Persistence | the value observed `h` days before | beating it shows the model learned dynamics |
| Climatology | the seasonal mean for that day of the year | beating it shows skill beyond the season |

Scores: MAE, RMSE, bias and the skill score `1 - MSE / MSE_reference` for temperature; Brier score, Brier skill,
PR-AUC, CSI and the cost-loss economic value for rain.

## Forecast sources and lead time

A forecast for target day `D` at lead `N` (1-5 days) is issued at the end of day `D - N` and may only use what was
known then. Archived NWP forecasts are read per lead from Open-Meteo's Previous Runs API (the run made `N` days
before); a zero-shot foundation model gets a context that ends on `D - N`. Every source has a tamper test on the
issue day.

| Family | Sources | Run by |
|---|---|---|
| Physics-based NWP | ECMWF IFS, NOAA GFS, DWD ICON, JMA GSM, UK Met Office, Canada GEM | national weather services, read through Open-Meteo |
| AI weather models | ECMWF AIFS, GraphCast (GFS) | ECMWF and NOAA, read through Open-Meteo |
| Time-series foundation models | Chronos-Bolt, TimesFM 2.5 | run here on CPU, zero-shot |

## The multi-model blend

The blend (`meteo.blend`) turns the sources into one probabilistic
forecast, refit every 30 days on a rolling 180-day window:

- **Temperature: EMOS** (Gneiting et al., 2005). A Gaussian whose mean is a linear mix of the sources, Persistence
  and Climatology, and whose variance grows with the spread between the models. Parameters minimise the CRPS.
- **Spread recalibration.** Fitted on its own training days, EMOS underestimates its error on new days: its 80%
  interval held only about 70% of days. Before each refit, the spread is stretched by the root-mean-square
  standardised error of the blend's earlier out-of-sample forecasts, using only days observed by the issue day.
- **Rain: logistic regression** on the models' rain amounts, the share of models forecasting rain, Persistence and
  the climatological rain frequency.

The headline reference is `nwp_mean`, the equal-weight mean of the NWP and AI models: the forecast anyone already
gets for free. Skill against it is computed on the same days as the source being scored, and the leaderboard ranks
by that skill. Persistence and Climatology stay in every table.

| Score | Meaning |
|---|---|
| CRPS | error of the whole forecast distribution, in °C (equal to the absolute error for a single value) |
| `crps_skill` | `1 - CRPS / CRPS(nwp_mean)` on the same days |
| `cover80` | share of days inside the 80% interval, about 0.80 when calibrated |
| Brier, `bss` | rain probability error, and its skill against `nwp_mean` |

## Is the rain probability reliable?

A rain probability is reliable when, on the days it says 70%, it rains on about 70% of them. The reliability diagram
plots the observed rain frequency against the forecast probability in 10 bins; the diagonal is a perfectly reliable
forecast. Below, every city and lead 1-5 of the Design period (21,840 days per source):

![Reliability diagram of the rain probability](../assets/rain_reliability.png)

The blend follows the diagonal. `nwp_mean` (the share of models forecasting rain) does not: it is a handful of
yes/no votes, and its bins are far from the diagonal and sparsely filled.

The Brier score splits into three parts (Murphy, 1973): `brier = reliability - resolution + uncertainty`.
*Reliability* is the distance to the diagonal (lower is better), *resolution* is how well the forecast separates
wet from dry days (higher is better), and *uncertainty* is the difficulty of the days, the same for every source on
the same days. Brier, skill against `nwp_mean` (`bss`) and the three parts, mean of 4 cities x 5 leads:

| Source | Brier | `bss` vs `nwp_mean` | Reliability | Resolution | Uncertainty |
|---|---|---|---|---|---|
| blend | 0.141 | +0.303 | 0.003 | 0.101 | 0.239 |
| `nwp_mean` | 0.207 | 0 | 0.049 | 0.080 | 0.239 |
| Climatology | 0.176 | +0.109 | 0.005 | 0.067 | 0.239 |
| Persistence | 0.283 | -0.411 | 0.092 | 0.047 | 0.239 |

Brier by city (mean of leads 1-5):

| Source | Hanoi | Da Nang | Ho Chi Minh City | Da Lat |
|---|---|---|---|---|
| blend | 0.153 | 0.171 | 0.101 | 0.137 |
| `nwp_mean` | 0.204 | 0.236 | 0.127 | 0.261 |
| Climatology | 0.214 | 0.212 | 0.129 | 0.148 |
| Persistence | 0.367 | 0.347 | 0.198 | 0.220 |

The blend beats `nwp_mean` in all 4 cities and in all 20 city-lead cells, and beats Climatology in all 4 cities too.
Its skill against `nwp_mean` is +0.25 (Hanoi), +0.28 (Da Nang), +0.21 (Ho Chi Minh City) and +0.48 (Da Lat). Its gain
comes from reliability (0.049 to 0.003) more than from resolution.

Isotonic and Platt calibration on the last days of the training window, and a season feature, were tested
(experiment [#54](https://github.com/Yii-de/meteo-ml/issues/54)). None helped: the logistic regression is already
reliable, so a calibrator fitted on only 45 to 72 days adds noise. They stay off by default
(`rain_calibration=None`, `rain_features=()`). To redraw the figure, run
`python scripts/rain_calibration_experiment.py --out <folder>` then
`python scripts/rain_reliability_plot.py --data <folder> --out docs/assets/rain_reliability.png` (needs the `notebook` extra).

## ERA5 vs GHCN-Daily station verification

Because ERA5 is a gridded reanalysis (~9–25 km), `meteo.stations` checks how closely its daily mean
temperature matches NOAA GHCN-Daily meteorological station observations (`TAVG`) on the Design period
(`2016-01-01` to `2024-12-31`):

| City | Station | Period | n | MAE (°C) | RMSE (°C) | Bias (ERA5 − Station, °C) | Correlation ($r$) | Dry MAE / Bias | Rainy MAE / Bias |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| Hanoi | Noi Bai (`VMM00048820`) | 2016-01-01–2024-12-31 | 3,274 | 1.167 | 1.380 | −0.831 | 0.977 | 1.153 / −0.702 | 1.181 / −0.958 |
| Da Nang | Da Nang (`VMM00048855`) | 2016-01-01–2024-12-31 | 3,275 | 0.919 | 1.095 | −0.643 | 0.964 | 0.885 / −0.582 | 0.989 / −0.767 |
| Ho Chi Minh City | Tan Son Hoa (`VM000048900`) | 2016-01-01–2024-12-31 | 3,274 | 1.163 | 1.332 | −1.126 | 0.871 | 0.976 / −0.933 | 1.296 / −1.263 |

ERA5 tracks day-to-day temperature closely ($r = 0.87\text{--}0.98$) with a systematic cool bias of
−0.64 to −1.13 °C against urban/airport stations (expected for grid-cell averages). When re-scoring
Hanoi `h = 1` temperature forecasts on the same 1,084 Design days (`< 2025-01-01`) ranked by
`crps_skill` against `nwp_mean`, `blend` still beats `nwp_mean` (`crps_skill = +0.028`, CRPS 0.911 vs
0.937 °C) and both baselines (`persistence` −0.813 / 1.698 °C, `climatology` −1.460 / 2.304 °C), but
moves from rank #1 (`crps_skill = +0.513` against ERA5) to rank #3 behind `graphcast` (#1,
`crps_skill = +0.155`) and `icon` (#2, `+0.052`): the blend is fitted to ERA5's cooler grid mean, and `ecmwf_ifs`
(#7, −0.229) comes from the same IFS system that produces ERA5, so both inherit its cool bias.

The same re-scoring (`python -m meteo.stations --with-blend`, `h = 1`, about 1,085 common days per city) gives:

| City | `blend` against ERA5 | `blend` against the station | Best source against the station |
|---|---|---|---|
| Hanoi | #1, +0.513 | #3, +0.028 | `graphcast`, +0.155 |
| Da Nang | #1, +0.543 | #1, +0.403 | `blend` |
| Ho Chi Minh City | #1, +0.679 | #7, −0.342 | `ukmo`, +0.168 (#11 against ERA5) |

In Ho Chi Minh City the blend loses to the raw NWP mean once the truth is the station: ERA5's −1.13 °C bias there is
the largest of the three cities, and a blend trained on ERA5 learns it. Blend scores are therefore skill at
forecasting ERA5; a station-trained blend would be needed to claim skill at the station.

See [Add a forecast source](../how-to/add-forecast-source.md) to put a model on the leaderboard.
