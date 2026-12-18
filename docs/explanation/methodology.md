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
| Time-series foundation model | Chronos-Bolt | run here on CPU, zero-shot |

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
`crps_skill = +0.155`) and `icon` (#2, `+0.052`) because `blend` and `ecmwf_ifs` (#7, −0.229) are
calibrated to ERA5's cooler grid mean.

See [Add a forecast source](../how-to/add-forecast-source.md) to put a model on the leaderboard.
