"""Benchmark archived NWP / AI-model forecasts against ERA5 and blend them into one probabilistic forecast.

For each city and lead time `h` (days), every source forecasts the ERA5 daily value of day `D`:

- `persistence`: the ERA5 value of day `D - h`; `climatology`: a seasonal curve fitted on ERA5 days before
  the training cut-off (two annual harmonics, so it is smooth and needs no day-of-year table);
- every model of `meteo.nwp_archive.NWP_MODELS`, as forecast `h` days before;
- `nwp_mean`: the equal-weight mean of the models available that day (a raw multi-model ensemble);
- `blend`: fitted walk-forward (expanding window, refit every `test_size` days, embargo `gap >= h`):
  - temperature: EMOS (Gneiting et al., 2005), a Gaussian whose mean is a linear blend of the sources and whose
    variance grows with the spread between the models; parameters minimise the CRPS on the training window.
    Fitted on its own training days, EMOS underestimates its error on new days, so the spread is then stretched by
    the root-mean-square standardised error of the blend's earlier out-of-sample forecasts (`spread_factor`);
  - rain (`precip > rain_threshold_mm`): logistic regression on the models' rain amounts, the share of models
    that forecast rain, persistence and the climatological rain frequency. Optionally (`rain_calibration`) the
    probability is calibrated by isotonic regression or Platt scaling on the last days of the training window, and
    `rain_features` adds the share of models above 5 mm and a calendar season.

Scores lead with skill against the raw multi-model mean (`nwp_mean`), the forecast a user can already get for
free: temperature CRPS (equal to the absolute error for a single-valued forecast) and rain Brier score. MAE, RMSE,
bias, the share of days inside the blend's 80% interval and Brier skill vs Climatology follow.

The blend has its own holdout (`blend.holdout_start` in config.yaml, docs/CONTRACTS.md §6). Its Design period
reaches past the ERA5 `holdout_start` only once that holdout has been run (`holdout_released: true`); until then
it stops at `holdout_start` too (`blend_design_end`). `include_holdout=True` is the one-off blend holdout run.

    python -m meteo.blend --city hanoi --horizon 1
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from meteo.validation import train_tail_split, walk_forward_splits

BASELINES: tuple[str, ...] = ("persistence", "climatology")
MIN_MODEL_COVERAGE = 0.5  # a model enters a fold's blend only if it forecast at least this share of training days
MIN_RECAL_DAYS = 60  # earlier out-of-sample days needed before the spread is recalibrated
RECAL_DAYS = 180  # recalibrate on at most this many of the most recent out-of-sample days
Z80 = norm.ppf(0.9)
RAIN_CALIBRATIONS: tuple[str, ...] = ("isotonic", "platt")
RAIN_FEATURES: tuple[str, ...] = ("wet5", "season")
HEAVY_RAIN_MM = 5.0  # "wet5": share of models forecasting more than this many mm
CALIBRATION_SHARE = 0.25  # the last share of a fold's training window is held out to calibrate the rain probability
MIN_CALIBRATION_DAYS = 30  # fewer calibration days than this and the rain probability stays uncalibrated


# ---------------------------------------------------------------------------------------------------------------
# Inputs


def source_table(
    weather: pd.DataFrame, nwp: Mapping[str, pd.DataFrame], horizon: int, *, persistence_lag: int | None = None
) -> pd.DataFrame:
    """One row per target day with ERA5 truth, persistence and every model's `horizon`-day forecast.

    Rows run from the first day any model has a forecast to the last ERA5 day. Persistence is the ERA5 value of
    day `D - persistence_lag` (default `horizon`); a live forecast whose last observation is older than the issue
    day passes a larger lag so that it trains on the same persistence it forecasts with.
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    lag = horizon if persistence_lag is None else persistence_lag
    if lag < horizon:
        raise ValueError("persistence_lag must be >= horizon")
    obs = weather[["temp", "precip"]].asfreq("D")
    cols = {"obs_temp": obs["temp"], "obs_precip": obs["precip"]}
    cols["persistence_temp"] = obs["temp"].shift(lag)
    cols["persistence_precip"] = obs["precip"].shift(lag)
    for name, df in nwp.items():
        cols[f"{name}_temp"] = df[f"temp_d{horizon}"].reindex(obs.index)
        cols[f"{name}_precip"] = df[f"precip_d{horizon}"].reindex(obs.index)
    table = pd.DataFrame(cols)
    model_cols = [f"{m}_temp" for m in nwp]
    has_model = table[model_cols].notna().any(axis=1) if model_cols else pd.Series(False, index=table.index)
    if not has_model.any():
        return table.iloc[:0]
    table = table.loc[has_model.idxmax() :]
    return table[table["obs_temp"].notna() & table["obs_precip"].notna()]


def _harmonics(index: pd.DatetimeIndex) -> np.ndarray:
    angle = 2 * np.pi * (index.day_of_year.to_numpy() - 1) / 365.25
    return np.column_stack([np.ones(len(index)), np.sin(angle), np.cos(angle), np.sin(2 * angle), np.cos(2 * angle)])


@dataclass
class Climatology:
    """Seasonal mean temperature and rain frequency fitted on ERA5 days before a cut-off (two annual harmonics)."""

    temp_coef: np.ndarray
    rain_coef: np.ndarray

    @classmethod
    def fit(cls, weather: pd.DataFrame, before: pd.Timestamp, rain_threshold_mm: float) -> Climatology:
        past = weather.loc[weather.index < before, ["temp", "precip"]].dropna()
        x = _harmonics(past.index)
        temp_coef = np.linalg.lstsq(x, past["temp"].to_numpy(), rcond=None)[0]
        wet = (past["precip"] > rain_threshold_mm).astype(float).to_numpy()
        rain_coef = np.linalg.lstsq(x, wet, rcond=None)[0]
        return cls(temp_coef, rain_coef)

    def temp(self, index: pd.DatetimeIndex) -> np.ndarray:
        return _harmonics(index) @ self.temp_coef

    def rain(self, index: pd.DatetimeIndex) -> np.ndarray:
        return np.clip(_harmonics(index) @ self.rain_coef, 0.01, 0.99)


# ---------------------------------------------------------------------------------------------------------------
# EMOS for temperature


def crps_gaussian(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Closed-form CRPS of N(mu, sigma^2) at y (Gneiting et al., 2005)."""
    z = (y - mu) / sigma
    return sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


@dataclass
class Emos:
    """mu = a + X @ b, sigma^2 = exp(c) + exp(d) * spread^2, fitted by minimum mean CRPS with a small ridge on b."""

    params: np.ndarray
    ridge: float = 1e-3

    @classmethod
    def fit(cls, x: np.ndarray, spread: np.ndarray, y: np.ndarray, ridge: float = 1e-3) -> Emos:
        k = x.shape[1]
        design = np.column_stack([np.ones(len(x)), x])
        ols = np.linalg.lstsq(design, y, rcond=None)[0]
        resid_var = max(float(np.var(y - design @ ols)), 1e-3)
        start = np.concatenate([ols, [np.log(resid_var), np.log(0.1)]])

        def loss(p):
            mu = p[0] + x @ p[1 : k + 1]
            sigma = np.sqrt(np.exp(p[k + 1]) + np.exp(p[k + 2]) * spread**2)
            return crps_gaussian(y, mu, sigma).mean() + ridge * np.sum(p[1 : k + 1] ** 2)

        res = minimize(loss, start, method="L-BFGS-B")
        return cls(res.x if np.isfinite(res.fun) else start, ridge)

    def predict(self, x: np.ndarray, spread: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k = x.shape[1]
        p = self.params
        mu = p[0] + x @ p[1 : k + 1]
        sigma = np.sqrt(np.exp(p[k + 1]) + np.exp(p[k + 2]) * spread**2)
        return mu, sigma


# ---------------------------------------------------------------------------------------------------------------
# Walk-forward


def _filled(block: pd.DataFrame) -> pd.DataFrame:
    """Fill a model's missing forecast with the mean of the other models that day."""
    return block.apply(lambda col: col.fillna(block.mean(axis=1)))


def _features(
    table: pd.DataFrame,
    models: list[str],
    clim: Climatology,
    threshold: float,
    rain_features: Sequence[str] = (),
):
    """Design matrices of the temperature EMOS, its spread, and the rain logistic regression.

    `rain_features` adds columns to the rain matrix: `wet5` (share of models forecasting more than `HEAVY_RAIN_MM`)
    and `season` (annual sine and cosine of the target day, a calendar-only rainy/dry season that needs no
    observation and suits every city).
    """
    temps = _filled(table[[f"{m}_temp" for m in models]])
    rains = _filled(table[[f"{m}_precip" for m in models]])
    clim_temp = clim.temp(table.index)
    x_temp = np.column_stack([temps.to_numpy(), table["persistence_temp"].to_numpy(), clim_temp])
    spread = temps.std(axis=1, ddof=0).fillna(0.0).to_numpy()
    wet_share = (rains > threshold).mean(axis=1).to_numpy()
    columns = [
        np.log1p(rains.clip(lower=0).to_numpy()),
        wet_share,
        (table["persistence_precip"] > threshold).astype(float).to_numpy(),
        clim.rain(table.index),
    ]
    if "wet5" in rain_features:
        columns.append((rains > HEAVY_RAIN_MM).mean(axis=1).to_numpy())
    if "season" in rain_features:
        angle = 2 * np.pi * (table.index.day_of_year.to_numpy() - 1) / 365.25
        columns.extend([np.sin(angle), np.cos(angle)])
    return x_temp, spread, np.column_stack(columns)


class RainModel:
    """Logistic regression for rain, optionally calibrated on the last days of its training window.

    The days are in time order. With a `method` ("isotonic" or "platt") the calibrator is fitted on the last `share`
    of them and the logistic regression on the days before, minus an embargo of `gap` days (the lead time: a
    calibration row reads the persistence of the day `gap` earlier), through the shared `train_tail_split`. The
    calibrator learns from probabilities the logistic regression gives for days it has not seen: isotonic regression
    (monotone, clipped to the range seen) or Platt scaling (a logistic curve on the log-odds).
    Both see only days of the training window, which `walk_forward_blend` ends `horizon` days before the first
    test day, so no test-day label reaches the calibrator.

    The probability stays uncalibrated (the logistic regression fitted on the whole window) when the window has too
    few calibration days or when the head or the tail of the window has only wet or only dry days.
    `fitted` is False when the window has one class only; `predict` then returns None and the caller must fall back.
    """

    def __init__(
        self,
        x: np.ndarray,
        wet: np.ndarray,
        method: str | None = None,
        share: float = CALIBRATION_SHARE,
        min_days: int = MIN_CALIBRATION_DAYS,
        gap: int = 0,
    ):
        if method is not None and method not in RAIN_CALIBRATIONS:
            raise ValueError(f"Unknown rain calibration {method!r}; expected one of {RAIN_CALIBRATIONS} or None.")
        self.method = None
        self._calibrator = None
        self._logit = LogisticRegression(C=1.0, max_iter=1000)
        self.fitted = len(set(wet)) == 2
        if not self.fitted:
            return
        head = tail = None
        if method is not None and int(len(wet) * share) >= min_days:
            try:
                head, tail = train_tail_split(np.arange(len(wet)), val_frac=share, gap=gap)
            except ValueError:  # too few days left to fit the logistic regression before the embargo
                head = tail = None
        if head is None or len(set(wet[head])) < 2 or len(set(wet[tail])) < 2:
            self._logit.fit(x, wet)
            return
        self._logit.fit(x[head], wet[head])
        raw = self._logit.predict_proba(x[tail])[:, 1]
        if method == "isotonic":
            self._calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(raw, wet[tail])
        else:
            self._calibrator = LogisticRegression(max_iter=1000).fit(self._log_odds(raw), wet[tail])
        self.method = method

    @staticmethod
    def _log_odds(p: np.ndarray) -> np.ndarray:
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def predict(self, x: np.ndarray) -> np.ndarray | None:
        """Rain probability of each row, or None when the training window had one class only."""
        if not self.fitted:
            return None
        raw = self._logit.predict_proba(x)[:, 1]
        if self._calibrator is None:
            return raw
        if self.method == "isotonic":
            return np.asarray(self._calibrator.predict(raw), dtype=float)
        return self._calibrator.predict_proba(self._log_odds(raw))[:, 1]


def spread_factor(z: pd.Series, issued: pd.Timestamp, min_days: int = MIN_RECAL_DAYS, days: int = RECAL_DAYS) -> float:
    """Factor that makes the blend's spread match its earlier out-of-sample errors (1.0 without enough history).

    `z` holds standardised errors `(obs - mu) / sigma` of earlier out-of-sample forecasts, indexed by target day.
    Only target days observed by the issue day `issued` are used, so the factor never reads the future. The root
    mean square of `z` is 1 for a calibrated Gaussian; the factor is clipped to [0.5, 3].
    """
    if z.empty:
        return 1.0
    past = z[z.index <= issued].dropna().iloc[-days:]
    if len(past) < min_days:
        return 1.0
    return float(np.clip(np.sqrt(np.mean(past.to_numpy() ** 2)), 0.5, 3.0))


@dataclass
class BlendFit:
    """A fitted blend for one lead time: EMOS for temperature, logistic regression for rain, and its inputs."""

    models: list[str]
    climatology: Climatology
    emos: Emos
    rain: RainModel
    threshold: float
    rain_features: tuple[str, ...] = ()


def fit_blend(
    train: pd.DataFrame,
    weather: pd.DataFrame,
    models: list[str],
    climatology_before: pd.Timestamp,
    threshold: float,
    *,
    rain_calibration: str | None = None,
    rain_features: Sequence[str] = (),
    rain_calibration_share: float = CALIBRATION_SHARE,
    gap: int = 0,
) -> BlendFit | None:
    """Fit the blend on `train` rows (a `source_table` slice); None when no model covers enough of them.

    Climatology uses ERA5 days strictly before `climatology_before`; models forecasting less than
    `MIN_MODEL_COVERAGE` of the training days are left out. `rain_calibration` and `rain_features` are passed to
    `RainModel` and `_features` (see `walk_forward_blend`); `gap` (the lead time) is the embargo before the
    calibration tail.
    """
    clim = Climatology.fit(weather, climatology_before, threshold)
    used = [m for m in models if train[f"{m}_temp"].notna().mean() >= MIN_MODEL_COVERAGE]
    if not used:
        return None
    train = train[train[[f"{m}_temp" for m in used]].notna().any(axis=1) & train["persistence_temp"].notna()]
    if train.empty:
        return None
    xt, st, xr = _features(train, used, clim, threshold, rain_features)
    emos = Emos.fit(xt, st, train["obs_temp"].to_numpy())
    wet = (train["obs_precip"] > threshold).astype(int).to_numpy()
    rain = RainModel(xr, wet, rain_calibration, rain_calibration_share, gap=gap)
    return BlendFit(used, clim, emos, rain, threshold, tuple(rain_features))


def usable_rows(fit: BlendFit, rows: pd.DataFrame) -> pd.DataFrame:
    """The rows the fitted blend can forecast: at least one of its models and Persistence are present."""
    return rows[rows[[f"{m}_temp" for m in fit.models]].notna().any(axis=1) & rows["persistence_temp"].notna()]


def predict_blend(fit: BlendFit, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean and (raw, not recalibrated) standard deviation of temperature, and the rain probability."""
    xt, st, xr = _features(rows, fit.models, fit.climatology, fit.threshold, fit.rain_features)
    mu, sigma = fit.emos.predict(xt, st)
    rain = fit.rain.predict(xr)
    return mu, sigma, rain if rain is not None else fit.climatology.rain(rows.index)


def walk_forward_blend(
    table: pd.DataFrame,
    weather: pd.DataFrame,
    models: list[str],
    horizon: int,
    *,
    rain_threshold_mm: float = 1.0,
    train_min: int = 365,
    test_size: int = 30,
    ensemble: list[str] | None = None,
    window: int | None = None,
    recalibrate: bool = True,
    rain_calibration: str | None = None,
    rain_features: Sequence[str] = (),
    rain_calibration_share: float = CALIBRATION_SHARE,
) -> pd.DataFrame:
    """Out-of-sample forecasts of every source and of the blend, one row per test day.

    `ensemble` (default: all `models`) are the sources averaged into `nwp_mean`, e.g. only the NWP models when a
    foundation model is also blended. `window` (days) fits each fold on the most recent `window` training days
    only, as in rolling-window EMOS: a model with a short archive then enters the blend once it covers that window,
    and seasonal biases are tracked. `None` uses the whole expanding window. `recalibrate` stretches the spread by
    `spread_factor` of the earlier folds (`blend_spread_factor` records it).

    `rain_calibration` (None, "isotonic" or "platt") calibrates the rain probability on the last days of each fold's
    training window (`RainModel`), and `rain_features` ("wet5", "season") adds columns to the rain regression.
    `rain_calibration_share` is the last share of the window used to calibrate. The defaults keep the plain logistic
    regression.
    """
    unknown = [f for f in rain_features if f not in RAIN_FEATURES]
    if unknown:
        raise ValueError(f"Unknown rain feature(s) {unknown}; expected some of {RAIN_FEATURES}.")
    ensemble = models if ensemble is None else ensemble
    threshold = rain_threshold_mm
    rows = []
    z_history = pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
    for fold, (train_idx, test_idx) in enumerate(
        walk_forward_splits(len(table), train_min, test_size, gap=horizon, horizon=horizon)
    ):
        if window is not None:
            train_idx = train_idx[-window:]
        train, test = table.iloc[train_idx], table.iloc[test_idx]
        # Climatology may use every ERA5 day observed before the first test day minus the lead time.
        fit = fit_blend(
            train,
            weather,
            models,
            test.index[0] - pd.Timedelta(days=horizon - 1),
            threshold,
            rain_calibration=rain_calibration,
            rain_features=rain_features,
            rain_calibration_share=rain_calibration_share,
            gap=horizon,
        )
        if fit is None:
            continue
        used, clim = fit.models, fit.climatology
        test = usable_rows(fit, test)
        if test.empty:
            continue
        mu, sigma, rain_prob = predict_blend(fit, test)
        # Days observed by the end of the first issue day of this fold, i.e. target days <= first test day - lead.
        factor = spread_factor(z_history, test.index[0] - pd.Timedelta(days=horizon)) if recalibrate else 1.0
        raw_z = pd.Series((test["obs_temp"].to_numpy() - mu) / sigma, index=test.index)
        z_history = raw_z if z_history.empty else pd.concat([z_history, raw_z])
        out = pd.DataFrame(index=test.index)
        out["fold"] = fold
        out["obs_temp"] = test["obs_temp"]
        out["obs_rain"] = (test["obs_precip"] > threshold).astype(int)
        out["persistence_temp"] = test["persistence_temp"]
        out["persistence_rain"] = (test["persistence_precip"] > threshold).astype(float)
        out["climatology_temp"] = clim.temp(test.index)
        out["climatology_rain"] = clim.rain(test.index)
        for m in models:
            out[f"{m}_temp"] = test[f"{m}_temp"]
            out[f"{m}_rain"] = (test[f"{m}_precip"] > threshold).astype(float).where(test[f"{m}_precip"].notna())
        members = [m for m in used if m in ensemble] or used
        out["nwp_mean_temp"] = test[[f"{m}_temp" for m in members]].mean(axis=1)
        rain = test[[f"{m}_precip" for m in members]]
        out["nwp_mean_rain"] = rain.gt(threshold).astype(float).where(rain.notna()).mean(axis=1)
        out["blend_temp"] = mu
        out["blend_sigma"] = sigma * factor
        out["blend_spread_factor"] = factor
        out["blend_rain"] = rain_prob
        rows.append(out)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows)


def live_blend(
    weather: pd.DataFrame,
    archive: Mapping[str, pd.DataFrame],
    live: Mapping[str, pd.DataFrame],
    *,
    today: pd.Timestamp,
    rain_threshold_mm: float = 1.0,
    window: int = 180,
    ensemble: list[str] | None = None,
    lead_days: tuple[int, ...] = (1, 2, 3, 4, 5),
) -> pd.DataFrame:
    """Blend today's runs into a forecast for `today + N`, one row per lead `N`.

    `weather` holds observations up to the last closed day, `archive` the archived forecasts by lead (training),
    `live` today's runs in the same layout (`nwp_archive.fetch_live_forecasts`). For each lead the blend is fitted
    on the last `window` days with an observation, and its spread is stretched by `spread_factor` of a short
    walk-forward over the most recent days. This issues a live forecast only: it trains on every published day
    (holdout included), while every score of the project comes from the Design period. Persistence is the last
    closed day, `(target - last_obs)` days before the target (one more than the lead, as today has not closed), and
    the blend is trained with that same lag. The last days of `weather` may come from the bias-corrected forecast
    API rather than ERA5 (`meteo.forecast.live_weather`); they serve as observations here too.
    """
    threshold = rain_threshold_mm
    today = pd.Timestamp(today)
    today = (today.tz_localize("UTC") if today.tzinfo is None else today.tz_convert("UTC")).normalize()
    last_obs = weather.index[-1]
    models = list(archive)
    ensemble = models if ensemble is None else ensemble
    rows = []
    for h in lead_days:
        target = today + pd.Timedelta(days=h)
        rec = {"time": target, "horizon": h}
        for m in models:
            frame = live.get(m)
            rec[f"{m}_temp"] = np.nan if frame is None else frame[f"temp_d{h}"].get(target, np.nan)
            rec[f"{m}_precip"] = np.nan if frame is None else frame[f"precip_d{h}"].get(target, np.nan)
        members = [m for m in ensemble if pd.notna(rec.get(f"{m}_temp"))]
        rec["nwp_mean_temp"] = float(np.mean([rec[f"{m}_temp"] for m in members])) if members else np.nan
        wet = [rec[f"{m}_precip"] > threshold for m in members if pd.notna(rec[f"{m}_precip"])]
        rec["nwp_mean_rain"] = float(np.mean(wet)) if wet else np.nan
        table = source_table(weather, archive, h, persistence_lag=(target - last_obs).days)
        fit = fit_blend(table.iloc[-window:], weather, models, today, threshold) if len(table) else None
        point = pd.DataFrame([rec]).set_index("time")
        point["persistence_temp"] = weather["temp"].iloc[-1]
        point["persistence_precip"] = weather["precip"].iloc[-1]
        if fit is None or usable_rows(fit, point).empty:
            rec.update(blend_temp=np.nan, blend_sigma=np.nan, blend_rain=np.nan, spread_factor=np.nan)
            rows.append(rec)
            continue
        mu, sigma, rain = predict_blend(fit, point)
        # Recent out-of-sample errors, from a walk-forward over just enough days to fill the recalibration window.
        tail = table.iloc[-(window + RECAL_DAYS + h) :]
        recent = walk_forward_blend(
            tail, weather, models, h, rain_threshold_mm=threshold, train_min=window, window=window, recalibrate=False
        )
        z = (recent["obs_temp"] - recent["blend_temp"]) / recent["blend_sigma"] if len(recent) else pd.Series()
        factor = spread_factor(z, last_obs)
        rec.update(
            blend_temp=float(mu[0]),
            blend_sigma=float(sigma[0] * factor),
            blend_rain=float(rain[0]),
            spread_factor=factor,
            models_used=",".join(fit.models),
        )
        rows.append(rec)
    out = pd.DataFrame(rows).set_index("time")
    out["blend_lo80"] = out["blend_temp"] - Z80 * out["blend_sigma"]
    out["blend_hi80"] = out["blend_temp"] + Z80 * out["blend_sigma"]
    out.attrs["last_obs"] = last_obs
    return out


# ---------------------------------------------------------------------------------------------------------------
# Scores


def _crps(preds: pd.DataFrame, src: str) -> pd.Series:
    """Per-day CRPS of a source (its absolute error unless it is the probabilistic blend)."""
    t = preds[[f"{src}_temp", "obs_temp"]].dropna()
    if src == "blend":
        sig = preds.loc[t.index, "blend_sigma"].to_numpy()
        values = crps_gaussian(t["obs_temp"].to_numpy(), t["blend_temp"].to_numpy(), sig)
        return pd.Series(values, index=t.index)
    return (t[f"{src}_temp"] - t["obs_temp"]).abs()


def _brier(preds: pd.DataFrame, src: str) -> pd.Series:
    r = preds[[f"{src}_rain", "obs_rain"]].dropna()
    return (r[f"{src}_rain"] - r["obs_rain"]) ** 2


def score(preds: pd.DataFrame, sources: list[str], reference: str = "nwp_mean") -> pd.DataFrame:
    """Scores of every source on the days where that source has a forecast; `n` is that number of days.

    The headline columns compare each source with `reference` (the raw multi-model mean) **on the same days**:
    `crps_skill` = 1 - CRPS / CRPS_reference for temperature, `bss` = 1 - Brier / Brier_reference for rain.
    `bss_vs_clim` keeps the contract's comparison with Climatology.
    """
    ref_crps, ref_brier = _crps(preds, reference), _brier(preds, reference)
    out = []
    for src in sources:
        rec = {"source": src}
        t = preds[[f"{src}_temp", "obs_temp"]].dropna()
        err = t[f"{src}_temp"] - t["obs_temp"]
        crps, brier = _crps(preds, src), _brier(preds, src)
        rec["n"] = len(t)
        rec["crps_skill"] = 1 - crps.mean() / ref_crps.reindex(crps.index).mean()
        rec["bss"] = 1 - brier.mean() / ref_brier.reindex(brier.index).mean() if len(brier) else np.nan
        rec["mae"] = err.abs().mean()
        rec["rmse"] = float(np.sqrt((err**2).mean()))
        rec["bias"] = err.mean()
        rec["crps"] = crps.mean()
        rec["cover80"] = (
            float((err.abs().to_numpy() <= Z80 * preds.loc[t.index, "blend_sigma"].to_numpy()).mean())
            if src == "blend"
            else np.nan
        )
        rec["brier"] = brier.mean() if len(brier) else np.nan
        out.append(rec)
    df = pd.DataFrame(out).set_index("source")
    clim_brier = df.loc["climatology", "brier"] if "climatology" in df.index else None
    df["bss_vs_clim"] = 1 - df["brier"] / clim_brier if clim_brier else np.nan
    return df


def common_days(preds: pd.DataFrame, sources: list[str]) -> pd.DataFrame:
    """The rows where every listed source has a temperature forecast (a fair head-to-head comparison)."""
    return preds.dropna(subset=[f"{s}_temp" for s in sources])


# ---------------------------------------------------------------------------------------------------------------
# Periods


def blend_design_end(cfg: dict) -> tuple[pd.Timestamp, str]:
    """Last exclusive day of the blend's Design period, and why.

    The blend may select on ERA5 days in `[holdout_start, blend.holdout_start)` only after the one-off ERA5 holdout
    run (`holdout_released: true`), so that run is never influenced by choices made on those days.
    """
    era5_end = pd.Timestamp(cfg["holdout_start"], tz="UTC")
    blend_end = pd.Timestamp(cfg.get("blend", {}).get("holdout_start", cfg["holdout_start"]), tz="UTC")
    if blend_end <= era5_end:
        return blend_end, "blend.holdout_start"
    if cfg.get("holdout_released", False):
        return blend_end, "blend.holdout_start"
    return era5_end, "holdout_start (ERA5 holdout not released yet)"


def blend_settings(cfg: dict, train_min: int | None = None, window: int | None = None) -> tuple[int, int | None]:
    """`train_min` and `window` to use: the given values, or `blend:` in config.yaml when they are None."""
    blend_cfg = cfg.get("blend", {})
    if train_min is None:
        train_min = int(blend_cfg.get("train_min", 365))
    if window is None:
        window = blend_cfg.get("window")
    return train_min, None if window is None else int(window)


# ---------------------------------------------------------------------------------------------------------------
# CLI


def leaderboard(scores: Mapping[tuple[str, int], pd.DataFrame]) -> pd.DataFrame:
    """One row per (city, horizon, source), ranked by `crps_skill` within each city and horizon (1 = best).

    The rank uses the skill against `nwp_mean` on each source's own days, not the raw CRPS: sources cover different
    periods, and a raw score from a short or easy period would rank unfairly high.

    Sources without a single forecast in the period (`n == 0`, e.g. a model whose archive starts later) are left out.
    """
    frames = []
    for (city, horizon), table in scores.items():
        df = table[table["n"] > 0].reset_index()
        df.insert(0, "horizon", horizon)
        df.insert(0, "city", city)
        df["rank"] = df["crps_skill"].rank(method="min", ascending=False).astype(int)
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).sort_values(["city", "horizon", "rank"], ignore_index=True)


def foundation_names(foundation: bool | Sequence[str] = False) -> list[str]:
    """Foundation models to blend: none (`False`/empty), every registered one (`True`) or the ones named."""
    from meteo.foundation import FOUNDATION_MODELS

    if foundation is True:
        return list(FOUNDATION_MODELS)
    if not foundation:
        return []
    names = list(dict.fromkeys(foundation))  # drop repeats, keep the order given
    unknown = [n for n in names if n not in FOUNDATION_MODELS]
    if unknown:
        raise ValueError(f"Unknown foundation model(s) {unknown}. Available: {sorted(FOUNDATION_MODELS)}.")
    return names


def run(
    city: str,
    cfg: dict,
    horizon: int,
    models: list[str] | None = None,
    include_holdout: bool = False,
    foundation: bool | Sequence[str] = False,
    train_min: int | None = None,
    window: int | None = None,
    rain_calibration: str | None = None,
    rain_features: Sequence[str] = (),
) -> tuple[pd.DataFrame, pd.DataFrame]:  # pragma: no cover - needs downloaded data
    from meteo.data import load_weather
    from meteo.nwp_archive import NWP_MODELS, load_nwp_runs

    train_min, window = blend_settings(cfg, train_min, window)
    nwp_models = models or list(NWP_MODELS)
    weather = load_weather(city, cfg, "1d")
    if not include_holdout:
        weather = weather[weather.index < blend_design_end(cfg)[0]]
    sources = {m: load_nwp_runs(city, m, cfg) for m in nwp_models}
    table = source_table(weather, sources, horizon)
    if names := foundation_names(foundation):
        from meteo.foundation import load_zero_shot

        for name in names:  # a foundation model is a blend input, never part of `nwp_mean` (`ensemble=nwp_models`)
            sources[name] = load_zero_shot(city, weather, table.index, name=name)
        table = source_table(weather, sources, horizon)
    preds = walk_forward_blend(
        table,
        weather,
        list(sources),
        horizon,
        rain_threshold_mm=float(cfg["rain_threshold_mm"]),
        train_min=train_min,
        ensemble=nwp_models,
        window=window,
        rain_calibration=rain_calibration,
        rain_features=rain_features,
    )
    return preds, score(preds, ["blend", "nwp_mean", *sources, *BASELINES])


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    from meteo.foundation import FOUNDATION_MODELS

    parser = argparse.ArgumentParser(description="Score NWP / AI models against ERA5 and fit the EMOS blend.")
    parser.add_argument("--city", action="append", help="city key in config.yaml (repeatable); default: hanoi")
    parser.add_argument("--horizon", type=int, action="append", help="lead time in days (repeatable); default: 1")
    parser.add_argument("--all", action="store_true", help="every city and lead 1-5; writes results/blend_*")
    parser.add_argument(
        "--foundation",
        action="store_true",
        help=f"also blend every foundation model ({', '.join(FOUNDATION_MODELS)}; needs [foundation])",
    )
    parser.add_argument(
        "--foundation-model",
        action="append",
        choices=sorted(FOUNDATION_MODELS),
        metavar="NAME",
        help="blend only this foundation model (repeatable); implies --foundation",
    )
    parser.add_argument("--train-min", type=int, help="days before the first blend fit (default: config.yaml)")
    parser.add_argument("--window", type=int, help="rolling training window in days (default: config.yaml)")
    parser.add_argument("--rain-calibration", choices=RAIN_CALIBRATIONS, help="calibrate the rain probability")
    parser.add_argument(
        "--rain-feature", action="append", choices=RAIN_FEATURES, help="extra rain feature (repeatable)"
    )
    parser.add_argument("--include-holdout", action="store_true", help="Phase 4 only: score the holdout too")
    args = parser.parse_args(argv)
    args.foundation_names = foundation_names(args.foundation_model or args.foundation)
    return args


def main() -> None:  # pragma: no cover - thin CLI wrapper
    import json
    import subprocess

    from meteo.pipeline import ROOT, load_config

    args = parse_args()
    cfg = load_config()
    cities = list(cfg["cities"]) if args.all else (args.city or ["hanoi"])
    horizons = [1, 2, 3, 4, 5] if args.all else (args.horizon or [1])
    end, reason = blend_design_end(cfg)
    period = "incl. holdout" if args.include_holdout else f"Design < {end:%Y-%m-%d} ({reason})"
    scores = {}
    for city in cities:
        for h in horizons:
            preds, table = run(
                city,
                cfg,
                h,
                include_holdout=args.include_holdout,
                foundation=args.foundation_names,
                train_min=args.train_min,
                window=args.window,
                rain_calibration=args.rain_calibration,
                rain_features=args.rain_feature or (),
            )
            if preds.empty:
                print(f"\n{city} · +{h} day · not enough data")
                continue
            span = f"{preds.index.min():%Y-%m-%d} -> {preds.index.max():%Y-%m-%d}"
            print(f"\n{city} · +{h} day · {period} · {span}\n")
            print(table.round(3).to_string())
            scores[(city, h)] = table
    if args.all and scores:
        out = ROOT / "results"
        out.mkdir(exist_ok=True)
        tag = "holdout" if args.include_holdout else "design"
        leaderboard(scores).to_csv(out / f"blend_leaderboard_{tag}.csv", index=False)
        train_min, window = blend_settings(cfg, args.train_min, args.window)
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
        meta = {
            "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
            "git_commit": commit,
            "period": period,
            "holdout_start": str(cfg["holdout_start"]),
            "blend_design_end": f"{end:%Y-%m-%d}",
            "train_min": train_min,
            "window": window,
            "foundation": args.foundation_names,
            "rain_calibration": args.rain_calibration,
            "rain_features": args.rain_feature or [],
        }
        (out / f"blend_leaderboard_{tag}.json").write_text(json.dumps(meta, indent=2))
        print(f"\nWrote results/blend_leaderboard_{tag}.csv")


if __name__ == "__main__":  # pragma: no cover
    main()
