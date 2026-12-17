"""Live ML forecast: train on every published bar and forecast the next days (owned by Member 5).

Holdout rule: the models here are trained on the whole history, holdout period included, **only to issue a
real forecast**. Nothing in this module computes a metric or selects a model, threshold or feature; the
model (`FORECAST_MODEL`) and every setting come frozen from the design phase and `config.yaml`.

ERA5 lags about five days, so the days it has not published yet are filled from the Open-Meteo forecast
API (`fetch_recent_weather`). Those bars are only model inputs, never training labels.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from meteo.data import (
    MAX_PAST_DAYS,
    fetch_recent_weather,
    load_weather,
    quality_control,
)
from meteo.features import build_features
from meteo.labels import make_dataset
from meteo.models import make_model

FORECAST_MODEL = "lightgbm"  # best ML model on the design period for both tasks (see results/all_summary.csv)
FORECAST_HORIZONS = (1, 2, 3)  # days ahead shown on the forecast page


BIAS_VARS = ("temp", "dew_point", "humidity", "pressure", "wind_speed", "radiation")  # additive state biases
BIAS_WINDOW = 30  # bars: compare the two sources over the last month they share
BIAS_MIN_OVERLAP = 7  # fewer shared bars than this: too noisy, no correction


def input_bias(
    reference: pd.DataFrame, other: pd.DataFrame, window: int = BIAS_WINDOW, min_overlap: int = BIAS_MIN_OVERLAP
) -> pd.Series:
    """Mean of `other - reference` per variable over their last `window` shared bars (0 when too few).

    Precipitation and wind direction are not corrected: a mean offset is meaningless for them.
    """
    shared = reference.index.intersection(other.index)[-window:]
    if len(shared) < min_overlap:
        return pd.Series(0.0, index=list(BIAS_VARS))
    diff = other.loc[shared, list(BIAS_VARS)] - reference.loc[shared, list(BIAS_VARS)]
    # Each variable needs `min_overlap` values present in both sources, not only shared timestamps.
    return diff.mean().where(diff.count() >= min_overlap, 0.0).fillna(0.0)


def correct_bias(df: pd.DataFrame, bias: pd.Series) -> pd.DataFrame:
    """Subtract `bias` from the state variables of `df`, keeping them in their physical range."""
    out = df.copy()
    for col, b in bias.items():
        out[col] = out[col] - b
    out["humidity"] = out["humidity"].clip(0.0, 100.0)
    out[["wind_speed", "radiation"]] = out[["wind_speed", "radiation"]].clip(lower=0.0)
    # Cap the dew point at the temperature, but leave a missing dew point missing for quality_control.
    over = out["dew_point"] > out["temp"]
    out.loc[over, "dew_point"] = out.loc[over, "temp"]
    return out


def append_recent(history: pd.DataFrame, recent: pd.DataFrame) -> pd.DataFrame:
    """Append `recent` bars that come after the end of `history`; where both have a bar, `history` wins."""
    if history.empty:
        return recent
    newer = recent[recent.index > history.index[-1]]
    return pd.concat([history, newer]).sort_index()


def live_weather(city: str, cfg: dict, timeframe: str = "1d", update: bool = True) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Quality-controlled weather up to the last closed bar, plus the last bar that came from ERA5.

    With `update=True` the ERA5 cache is extended first, then the remaining days come from the forecast API.
    The API differs from ERA5 by a steady offset at many places (e.g. +3.8 °C at Lhasa, -6 % humidity at
    Denver), so its bars are corrected by their mean difference to ERA5 over the last `BIAS_WINDOW` shared
    bars before use (experiment: temperature MAE at +1 day 1.35 -> 1.11 °C over 12 places, design period).
    The correction is stored in `weather.attrs["input_bias"]`.
    """
    history = load_weather(city, cfg, timeframe=timeframe, clean=False, update=update)
    era5_end = history.index[-1]
    days_missing = (pd.Timestamp.now(tz="UTC").normalize() - era5_end.normalize()).days + 1
    steps_per_day = 1 if timeframe == "1d" else 24
    past_days = days_missing + -(-BIAS_WINDOW // steps_per_day)  # reach back far enough to overlap with ERA5
    city_cfg = cfg["cities"][city]
    recent = fetch_recent_weather(
        city_cfg["lat"], city_cfg["lon"], timeframe=timeframe, past_days=min(max(past_days, 1), MAX_PAST_DAYS)
    )
    bias = input_bias(history, recent)
    max_ffill = cfg.get("qc", {}).get("max_ffill", {}).get(timeframe)
    weather, _ = quality_control(append_recent(history, correct_bias(recent, bias)), timeframe, max_ffill=max_ffill)
    weather.attrs["input_bias"] = bias
    return weather, era5_end


@dataclass
class Forecaster:
    """One fitted model per (task, horizon), ready to forecast from any weather frame."""

    models: dict[tuple[str, int], object]
    horizons: tuple[int, ...]
    timeframe: str
    rain_threshold_mm: float


def fit_forecaster(
    weather: pd.DataFrame,
    cfg: dict,
    timeframe: str = "1d",
    horizons: tuple[int, ...] = FORECAST_HORIZONS,
    model: str = FORECAST_MODEL,
    train_end: pd.Timestamp | None = None,
) -> Forecaster:
    """Fit `model` for temperature and rain at every horizon on the labelled bars up to `train_end`."""
    rain_thr = float(cfg.get("rain_threshold_mm", 1.0))
    train_weather = weather if train_end is None else weather[weather.index <= train_end]
    features = build_features(train_weather, rain_threshold_mm=rain_thr, timeframe=timeframe)
    models = {}
    for h in horizons:
        for task in ("temp", "rain"):
            X, y, _ = make_dataset(features, train_weather, task=task, horizon=h, rain_threshold_mm=rain_thr)
            if X.empty:
                raise ValueError("No labelled bar with complete features: the weather history is too short.")
            models[(task, h)] = make_model(model, task=task, rain_threshold_mm=rain_thr).fit(X, y)
    return Forecaster(models, tuple(horizons), timeframe, rain_thr)


def predict(forecaster: Forecaster, weather: pd.DataFrame) -> pd.DataFrame:
    """Forecast temperature and rain probability `h` bars after the last bar of `weather` with complete features.

    Returns one row per horizon, indexed by the target time, with `horizon`, `temp`, `rain_prob`;
    `attrs["issued_from"]` is the bar the forecast starts from.
    """
    features = build_features(weather, rain_threshold_mm=forecaster.rain_threshold_mm, timeframe=forecaster.timeframe)
    complete = features.dropna()
    if complete.empty:
        raise ValueError("No bar has complete features: the weather history is too short.")
    latest = complete.iloc[[-1]]
    issued_from = latest.index[0]
    step = pd.Timedelta(days=1) if forecaster.timeframe == "1d" else pd.Timedelta(hours=1)
    rows = [
        {
            "horizon": h,
            "temp": float(forecaster.models[("temp", h)].predict(latest)[0]),
            "rain_prob": float(forecaster.models[("rain", h)].predict_proba(latest)[0, 1]),
        }
        for h in forecaster.horizons
    ]
    index = pd.DatetimeIndex([issued_from + h * step for h in forecaster.horizons], name="time")
    out = pd.DataFrame(rows, index=index)
    out.attrs["issued_from"] = issued_from
    return out


def forecast(
    weather: pd.DataFrame,
    cfg: dict,
    timeframe: str = "1d",
    horizons: tuple[int, ...] = FORECAST_HORIZONS,
    model: str = FORECAST_MODEL,
    train_end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Fit on the bars up to `train_end` (default: all of `weather`) and forecast from the latest bar."""
    return predict(fit_forecaster(weather, cfg, timeframe, horizons, model, train_end), weather)


def live_forecast(city: str, cfg: dict, update: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Daily weather up to yesterday, the forecast for the next days, and the last ERA5 bar.

    Training labels stop at the last ERA5 bar, so forecast-API bars only ever serve as model inputs.
    """
    weather, era5_end = live_weather(city, cfg, timeframe="1d", update=update)
    return weather, forecast(weather, cfg, timeframe="1d", train_end=era5_end), era5_end
