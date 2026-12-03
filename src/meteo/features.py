"""Causal weather feature engineering (owned by Member 2).

Every feature at timestamp t MUST depend only on observations at <= t.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build causal meteorological and cyclical time features aligned with `df`.

    Phase 1 starter set (Member 2 will expand in Phase 2-3):
    - lagged temperature, humidity, pressure, and precipitation
    - rolling temperature mean and std
    - pressure tendency and dew-point depression (T - T_dew)
    - wind vector components (u, v)
    - cyclical day-of-year and hour-of-day encodings
    """
    f = pd.DataFrame(index=df.index)

    for lag in (0, 1, 2, 3):
        suffix = f"lag{lag}"
        f[f"temp_{suffix}"] = df["temp"].shift(lag)
        f[f"humidity_{suffix}"] = df["humidity"].shift(lag)
        f[f"precip_{suffix}"] = df["precip"].shift(lag)

    f["temp_roll7_mean"] = df["temp"].rolling(7).mean()
    f["temp_roll7_std"] = df["temp"].rolling(7).std()
    f["precip_roll7_sum"] = df["precip"].rolling(7).sum()
    f["pressure_tendency_1"] = df["pressure"] - df["pressure"].shift(1)
    f["dew_point_spread"] = df["temp"] - df["dew_point"]

    wind_rad = np.deg2rad(df["wind_dir"])
    f["wind_u"] = -df["wind_speed"] * np.sin(wind_rad)
    f["wind_v"] = -df["wind_speed"] * np.cos(wind_rad)

    doy = df.index.dayofyear.to_numpy()
    f["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    hour = df.index.hour.to_numpy()
    f["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    f["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    return f
