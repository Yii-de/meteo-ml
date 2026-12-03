"""Download historical weather data from Open-Meteo Archive API and cache as Parquet.

Source: https://archive-api.open-meteo.com/v1/archive (ERA5 reanalysis, no API key required).
For educational use only; raw data is not committed to git.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

from meteo.contracts import WEATHER_COLUMNS

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
DATA_DIR = Path(__file__).resolve().parents[2] / "data"

_DAILY_VARS: dict[str, str] = {
    "temperature_2m_mean": "temp",
    "relative_humidity_2m_mean": "humidity",
    "dew_point_2m_mean": "dew_point",
    "surface_pressure_mean": "pressure",
    "precipitation_sum": "precip",
    "wind_speed_10m_mean": "wind_speed",
    "wind_direction_10m_dominant": "wind_dir",
    "shortwave_radiation_sum": "radiation",
}

_HOURLY_VARS: dict[str, str] = {
    "temperature_2m": "temp",
    "relative_humidity_2m": "humidity",
    "dew_point_2m": "dew_point",
    "surface_pressure": "pressure",
    "precipitation": "precip",
    "wind_speed_10m": "wind_speed",
    "wind_direction_10m": "wind_dir",
    "shortwave_radiation": "radiation",
}


def cache_path(city: str, timeframe: str) -> Path:
    return DATA_DIR / f"openmeteo_{city}_{timeframe}.parquet"


def drop_incomplete_periods(df: pd.DataFrame, timeframe: str, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Drop the trailing bar if its period has not closed yet (prevents partial-bar leakage)."""
    if df.empty:
        return df
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    step = pd.Timedelta(days=1) if timeframe == "1d" else pd.Timedelta(hours=1)
    return df[df.index + step <= now]


def validate_weather_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure the weather DataFrame matches the shared contract (sorted UTC index + WEATHER_COLUMNS)."""
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Weather DataFrame index must be a DatetimeIndex.")
    if df.index.tz is None:
        df = df.copy()
        df.index = df.index.tz_localize("UTC")
    else:
        df = df.copy()
        df.index = df.index.tz_convert("UTC")
    missing = [c for c in WEATHER_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required weather columns: {missing}")
    return df.loc[:, list(WEATHER_COLUMNS)].sort_index().astype(float)


def fetch_weather(
    lat: float,
    lon: float,
    timeframe: str = "1d",
    since: str = "2016-01-01",
    end_date: str | None = None,
    timeout: int = 30,
) -> pd.DataFrame:
    """Fetch historical weather from Open-Meteo Archive API and normalize to WEATHER_COLUMNS."""
    if timeframe not in ("1d", "1h"):
        raise ValueError(f"Unsupported timeframe: {timeframe}. Expected '1d' or '1h'.")

    if end_date is None:
        end_date = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    var_map = _DAILY_VARS if timeframe == "1d" else _HOURLY_VARS
    section = "daily" if timeframe == "1d" else "hourly"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": since,
        "end_date": end_date,
        section: ",".join(var_map.keys()),
        "timezone": "UTC",
    }
    resp = requests.get(ARCHIVE_URL, params=params, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()[section]

    df = pd.DataFrame(payload).rename(columns=var_map)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.set_index("time")
    df = validate_weather_frame(df)
    return drop_incomplete_periods(df, timeframe)


def load_weather(
    city: str,
    cfg: dict,
    timeframe: str = "1d",
    refresh: bool = False,
) -> pd.DataFrame:
    """Read cached Parquet for `city` and `timeframe`, or fetch from Open-Meteo if absent."""
    path = cache_path(city, timeframe)
    if path.exists() and not refresh:
        return validate_weather_frame(pd.read_parquet(path))

    city_cfg = cfg["cities"][city]
    df = fetch_weather(
        lat=city_cfg["lat"],
        lon=city_cfg["lon"],
        timeframe=timeframe,
        since=cfg["since"],
    )
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df
