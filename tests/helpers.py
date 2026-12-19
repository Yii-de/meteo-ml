"""Offline synthetic weather data generator for unit tests (never accesses the network)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from meteo.contracts import WEATHER_COLUMNS


def synthetic_weather(n: int = 450, freq: str = "D", seed: int = 0) -> pd.DataFrame:
    """Create a synthetic weather DataFrame matching `WEATHER_COLUMNS`."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01", periods=n, freq=freq, tz="UTC")
    doy = idx.day_of_year.to_numpy()

    seasonal = 25.0 + 6.0 * np.sin(2 * np.pi * doy / 365.25)
    temp = seasonal + rng.normal(0, 1.5, n)
    humidity = np.clip(75.0 - 0.8 * (temp - 25.0) + rng.normal(0, 6.0, n), 30.0, 100.0)
    dew_point = temp - (100.0 - humidity) / 5.0
    pressure = 1012.0 + rng.normal(0, 4.0, n)
    rain_prob = 1.0 / (1.0 + np.exp(-(humidity - 78.0) / 5.0))
    precip = np.where(rng.random(n) < rain_prob, rng.exponential(5.0, n), 0.0)
    wind_speed = np.clip(10.0 + rng.normal(0, 3.0, n), 0.0, 60.0)
    wind_dir = rng.uniform(0.0, 360.0, n)
    radiation = np.clip(18.0 - 0.5 * precip + rng.normal(0, 2.0, n), 1.0, 35.0)

    df = pd.DataFrame(
        {
            "temp": temp,
            "humidity": humidity,
            "dew_point": dew_point,
            "pressure": pressure,
            "precip": precip,
            "wind_speed": wind_speed,
            "wind_dir": wind_dir,
            "radiation": radiation,
        },
        index=idx,
    )
    return df.loc[:, list(WEATHER_COLUMNS)]
