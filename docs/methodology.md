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

## The multi-model blend (in progress)

The benchmark adds archived forecasts of physics-based and AI weather models by lead time, and a zero-shot
time-series foundation model, as sources. A rolling-window EMOS blend (a Gaussian whose mean is a linear mix of the
sources and whose spread grows with their disagreement, fitted by minimum CRPS) turns them into one probabilistic
temperature forecast, and a logistic model into a rain probability. Its headline reference is the raw mean of the NWP
models, scored on the same days. See [Add a forecast source](benchmark.md) and
[pull request #40](https://github.com/Yii-de/meteo-ml/pull/40).
