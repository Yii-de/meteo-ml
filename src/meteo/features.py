"""Causal weather feature engineering (owned by Member 2).

Every feature at timestamp `t` MUST depend only on observations at `<= t`.
This is enforced by `tests/test_features.py::test_features_do_not_use_future_data`,
which corrupts all observations after `t` and asserts that features up to `t` are unchanged.

Practical rules followed by every helper in this module:

- only `shift(k >= 0)`, `rolling(...)`, `cumsum`-style backward windows -- never `shift(-k)`,
  `rolling(center=True)`, `bfill`, or whole-series statistics such as `mean()` / `std()`;
- neighbour-city observations are aligned with `reindex(..., method="ffill")`, which picks the
  last neighbour bar at or before `t`;
- rolling windows use `min_periods = max(2, window // 2)` so short series (unit tests) never
  produce an all-`NaN` column, while warm-up rows at the start of the series may still be `NaN`
  (allowed by `docs/CONTRACTS.md`).
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

__all__ = [
    "DAILY_WINDOWS",
    "HOURLY_WINDOWS",
    "LAGS",
    "add_cross_city_features",
    "build_features",
    "feature_windows",
    "infer_timeframe",
]

#: Backward-looking rolling windows, in bars, per timeframe.
DAILY_WINDOWS: tuple[int, ...] = (3, 7, 14, 30)
HOURLY_WINDOWS: tuple[int, ...] = (3, 6, 12, 24, 72)

#: Lags (in bars) used for the raw observation columns.
LAGS: tuple[int, ...] = (0, 1, 2, 3)

_EPS = 1e-6


def infer_timeframe(index: pd.DatetimeIndex) -> str:
    """Infer `'1d'` or `'1h'` from the index spacing only (never from observed values)."""
    if len(index) < 2:
        return "1d"
    step = pd.Series(index).diff().dropna().median()
    if pd.isna(step):
        return "1d"
    return "1h" if step <= pd.Timedelta(hours=6) else "1d"


def feature_windows(timeframe: str) -> tuple[int, ...]:
    """Rolling windows (in bars) used for `timeframe`."""
    if timeframe == "1h":
        return HOURLY_WINDOWS
    if timeframe == "1d":
        return DAILY_WINDOWS
    raise ValueError(f"Unsupported timeframe: {timeframe}. Expected '1d' or '1h'.")


def _min_periods(window: int) -> int:
    return max(2, window // 2)


def _roll(s: pd.Series, window: int):
    return s.rolling(window, min_periods=_min_periods(window))


def _safe_ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    """Element-wise ratio that returns 0.0 instead of `inf`/`NaN` when the denominator vanishes."""
    out = pd.Series(0.0, index=num.index, dtype=float)
    ok = den.abs() > _EPS
    out[ok] = (num[ok] / den[ok]).astype(float)
    return out.where(num.notna() & den.notna())


def _wind_components(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Meteorological wind direction (degrees the wind blows *from*) -> (u, v) vector components."""
    wind_rad = np.deg2rad(df["wind_dir"])
    u = -df["wind_speed"] * np.sin(wind_rad)
    v = -df["wind_speed"] * np.cos(wind_rad)
    return u.rename("wind_u"), v.rename("wind_v")


def _consecutive_run(flag: pd.Series) -> pd.Series:
    """Length of the run of consecutive `True` bars ending at `t` (0 when `flag[t]` is False).

    Causal: the cumulative sums only ever aggregate bars at `<= t`.
    """
    flag = flag.fillna(False).astype(bool)
    block = (~flag).cumsum()
    return flag.astype(float).groupby(block).cumsum()


def build_features(
    df: pd.DataFrame,
    *,
    cross_city: Mapping[str, pd.DataFrame] | None = None,
    rain_threshold_mm: float = 1.0,
    timeframe: str | None = None,
    city: str | None = None,
) -> pd.DataFrame:
    """Build causal meteorological and cyclical time features aligned with `df`.

    Parameters
    ----------
    df : pd.DataFrame
        Weather frame following `WEATHER_COLUMNS` (see `docs/CONTRACTS.md`).
    cross_city : Mapping[str, pd.DataFrame], optional
        Neighbour-city weather frames, e.g. `{"hanoi": hanoi_df}`. Only neighbour bars at
        `<= t` are used (`reindex(..., method="ffill")`). Off by default so the single-city
        pipeline keeps its schema.
    rain_threshold_mm : float
        Wet/dry threshold (mm) for the wet-fraction and dry/wet-spell features.
    timeframe : {'1d', '1h'}, optional
        Rolling-window set to use. Inferred from the index spacing when omitted.
    city : str, optional
        Key of the local (target) city, e.g. `"hanoi"`. A `cross_city` entry with the same key is
        skipped, so passing every configured city (including the local one) is safe.

    Returns
    -------
    pd.DataFrame
        Feature matrix on `df.index`. Early warm-up rows may contain `NaN`; no column is
        entirely `NaN` and no column contains `inf`. `temp_lag0` and `precip_lag0` are always
        present because the Persistence baselines read them directly.

    Feature groups
    --------------
    lags
        `temp/humidity/precip/pressure/wind_u/wind_v/radiation_lag{0..3}`.
    temperature
        rolling mean/std/min/max, diurnal-style range, anomaly vs the long window.
    moisture
        humidity rolling mean/std, dew-point depression (`dew_point_spread`) and its change.
    pressure
        multi-window tendencies (`pressure_tendency_{w}`), rolling mean/std, anomaly.
    precipitation
        rolling sums, wet-bar fraction, consecutive dry/wet spell lengths.
    wind
        `(u, v)` lags plus rolling means over lagged windows, rolling max speed.
    radiation
        rolling mean, anomaly, clear-sky index and interaction terms with moisture.
    time
        cyclical day-of-year and hour-of-day encodings.
    """
    tf = infer_timeframe(df.index) if timeframe is None else timeframe
    windows = feature_windows(tf)
    short, mid, long = windows[0], windows[len(windows) // 2], windows[-1]

    f = pd.DataFrame(index=df.index)
    wind_u, wind_v = _wind_components(df)
    dew_spread = (df["temp"] - df["dew_point"]).rename("dew_point_spread")
    base = {
        "temp": df["temp"],
        "humidity": df["humidity"],
        "precip": df["precip"],
        "pressure": df["pressure"],
        "wind_u": wind_u,
        "wind_v": wind_v,
        "radiation": df["radiation"],
    }

    # --- raw lags (temp_lag0 / precip_lag0 are required by the Persistence baselines) ---
    for name, s in base.items():
        for lag in LAGS:
            f[f"{name}_lag{lag}"] = s.shift(lag)

    # --- temperature: level, dispersion and anomaly over several backward windows ---
    for w in windows:
        f[f"temp_roll{w}_mean"] = _roll(df["temp"], w).mean()
        f[f"temp_roll{w}_std"] = _roll(df["temp"], w).std()
    for w in (mid, long):
        roll_min = _roll(df["temp"], w).min()
        roll_max = _roll(df["temp"], w).max()
        f[f"temp_roll{w}_min"] = roll_min
        f[f"temp_roll{w}_max"] = roll_max
        f[f"temp_roll{w}_range"] = roll_max - roll_min
    f[f"temp_anomaly_{long}"] = df["temp"] - f[f"temp_roll{long}_mean"]
    f[f"temp_change_{short}"] = df["temp"] - df["temp"].shift(short)

    # --- moisture: relative humidity and dew-point depression (T - T_dew) ---
    for w in (short, mid, long):
        f[f"humidity_roll{w}_mean"] = _roll(df["humidity"], w).mean()
        f[f"humidity_roll{w}_std"] = _roll(df["humidity"], w).std()
    f["dew_point_spread"] = dew_spread
    f[f"dew_point_spread_roll{mid}_mean"] = _roll(dew_spread, mid).mean()
    f[f"dew_point_spread_change_{short}"] = dew_spread - dew_spread.shift(short)
    f[f"humidity_anomaly_{long}"] = df["humidity"] - f[f"humidity_roll{long}_mean"]

    # --- pressure: multi-window tendency (falling pressure precedes rain) ---
    # Rolling sum of bar-to-bar changes equals `pressure - pressure.shift(w)` once the window is
    # full, but keeps a partial (shorter-window) tendency during warm-up instead of NaN.
    # Caveat: a NaN gap *inside* the series also drops that bar's diff (and the next one) from the
    # sum, so the value is the tendency over the observed part of the window only -- it no longer
    # equals p(t) - p(t - w) there. Still causal (backward window only); it is not turned into NaN
    # on purpose so one missing reading does not blank w consecutive rows.
    d_pressure = df["pressure"].diff()
    f["pressure_tendency_1"] = d_pressure
    for w in windows:
        f[f"pressure_tendency_{w}"] = _roll(d_pressure, w).sum()
    f[f"pressure_roll{mid}_mean"] = _roll(df["pressure"], mid).mean()
    f[f"pressure_roll{mid}_std"] = _roll(df["pressure"], mid).std()
    f[f"pressure_anomaly_{long}"] = df["pressure"] - _roll(df["pressure"], long).mean()

    # --- precipitation: accumulation, wet frequency and dry/wet spells ---
    wet = df["precip"] > rain_threshold_mm
    for w in windows:
        f[f"precip_roll{w}_sum"] = _roll(df["precip"], w).sum()
    for w in (mid, long):
        f[f"wet_frac_roll{w}"] = _roll(wet.astype(float), w).mean()
    f[f"precip_roll{mid}_max"] = _roll(df["precip"], mid).max()
    f["wet_spell_len"] = _consecutive_run(wet)
    f["dry_spell_len"] = _consecutive_run(~wet)

    # --- wind: vector means over lagged windows (advection direction) ---
    for w in (mid, long):
        f[f"wind_u_roll{w}_mean"] = _roll(wind_u, w).mean()
        f[f"wind_v_roll{w}_mean"] = _roll(wind_v, w).mean()
    f[f"wind_speed_roll{short}_mean"] = _roll(df["wind_speed"], short).mean()
    f[f"wind_speed_roll{mid}_mean"] = _roll(df["wind_speed"], mid).mean()
    f[f"wind_speed_roll{mid}_max"] = _roll(df["wind_speed"], mid).max()

    # --- radiation: cloudiness proxy and interactions with moisture ---
    rad_roll_mid = _roll(df["radiation"], mid).mean()
    f[f"radiation_roll{short}_mean"] = _roll(df["radiation"], short).mean()
    f[f"radiation_roll{mid}_mean"] = rad_roll_mid
    f[f"radiation_anomaly_{mid}"] = df["radiation"] - rad_roll_mid
    f[f"clear_sky_index_{long}"] = _safe_ratio(df["radiation"], _roll(df["radiation"], long).max())
    f["radiation_x_humidity"] = df["radiation"] * df["humidity"] / 100.0
    f["radiation_x_dew_spread"] = df["radiation"] * dew_spread

    # --- cyclical calendar encodings (index only: no observed values involved) ---
    doy = df.index.day_of_year.to_numpy()
    f["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    hour = df.index.hour.to_numpy()
    f["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    f["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)

    if cross_city:
        f = add_cross_city_features(f, df, cross_city, timeframe=tf, city=city)

    return f.replace([np.inf, -np.inf], np.nan)


def add_cross_city_features(
    features: pd.DataFrame,
    df: pd.DataFrame,
    cross_city: Mapping[str, pd.DataFrame],
    *,
    timeframe: str | None = None,
    city: str | None = None,
) -> pd.DataFrame:
    """Append neighbour-city ("upstream") features, using neighbour observations at `<= t` only.

    For each neighbour `c` the columns `x_{c}_*` describe the neighbour state and its contrast
    with the local city: temperature/pressure gradients carry the synoptic signal (a cold front
    or a trough usually reaches an upstream city first).

    Parameters
    ----------
    features : pd.DataFrame
        Single-city features from `build_features`, indexed like `df`.
    df : pd.DataFrame
        Local weather frame (the forecast target city).
    cross_city : Mapping[str, pd.DataFrame]
        Neighbour weather frames; the local city itself is skipped if present.
    timeframe : {'1d', '1h'}, optional
        Rolling-window set; inferred from `df.index` when omitted.
    city : str, optional
        Key of the local city. Neighbours are skipped **by name** (`name == city`), so a separately
        loaded frame of the same city never creates constant `x_<city>_*_diff == 0` columns.
        When omitted, only the very same object (`neighbour is df`) is recognised as local.
    """
    tf = infer_timeframe(df.index) if timeframe is None else timeframe
    windows = feature_windows(tf)
    short, mid = windows[0], windows[len(windows) // 2]
    out = features.copy()

    for name, neighbour in cross_city.items():
        if name == city or neighbour is None or neighbour.empty or neighbour is df:
            continue
        nb = neighbour.sort_index()
        nb = nb[~nb.index.duplicated(keep="last")]
        # ffill reindex == "last neighbour bar at or before t" -> strictly causal.
        nb = nb.reindex(df.index, method="ffill")

        p = f"x_{name}"
        out[f"{p}_temp_lag0"] = nb["temp"]
        out[f"{p}_temp_diff"] = nb["temp"] - df["temp"]
        out[f"{p}_humidity_lag0"] = nb["humidity"]
        out[f"{p}_pressure_diff"] = nb["pressure"] - df["pressure"]
        out[f"{p}_pressure_tendency_{short}"] = nb["pressure"] - nb["pressure"].shift(short)
        out[f"{p}_precip_lag0"] = nb["precip"]
        out[f"{p}_precip_roll{mid}_sum"] = _roll(nb["precip"], mid).sum()
        out[f"{p}_dew_point_spread"] = nb["temp"] - nb["dew_point"]

    return out.replace([np.inf, -np.inf], np.nan)
