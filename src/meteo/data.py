"""Download historical weather data from Open-Meteo Archive API and cache as Parquet.

Source: https://archive-api.open-meteo.com/v1/archive (no API key required).
For educational use only; raw data is not committed to git.

The reanalysis model is pinned (`openmeteo_model` in config.yaml, default `era5_seamless`). Open-Meteo's
default "best match" switches from ERA5 to ECMWF IFS from 2017 onwards, which puts a source break inside
the training data (daily precipitation differs by several mm). ERA5 is published with a ~5 day delay, so
the trailing incomplete bars are dropped.

Pre-download every city x timeframe in config.yaml:
    python -m meteo.data --all
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import requests

from meteo.contracts import WEATHER_COLUMNS

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
DATA_DIR = Path(__file__).resolve().parents[2] / "data"

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "era5_seamless"  # ERA5-Land (0.1 deg) where available, ERA5 (0.25 deg) otherwise

RETRY_STATUS: frozenset[int] = frozenset({429, 500, 502, 503, 504})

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


def cache_path(city: str, timeframe: str, model: str = DEFAULT_MODEL) -> Path:
    return DATA_DIR / f"openmeteo_{city}_{timeframe}_{model}.parquet"


def trim_trailing_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Drop bars at the end of the series that still miss any variable (reanalysis publication delay)."""
    complete = df.notna().all(axis=1).to_numpy()
    if complete.all():
        return df
    if not complete.any():
        return df.iloc[:0]
    last = len(complete) - 1 - complete[::-1].argmax()
    return df.iloc[: last + 1]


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


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column NaN count, NaN fraction, and longest run of consecutive NaN bars."""
    rows = {}
    for col in df.columns:
        isna = df[col].isna()
        runs = isna.groupby((~isna).cumsum()).sum()
        rows[col] = {
            "n_missing": int(isna.sum()),
            "pct_missing": float(isna.mean()) if len(df) else 0.0,
            "max_consecutive": int(runs.max()) if len(runs) else 0,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def count_missing_bars(df: pd.DataFrame, timeframe: str) -> int:
    """Number of timestamps absent from the index between its first and last bar."""
    if df.empty:
        return 0
    freq = "D" if timeframe == "1d" else "h"
    expected = pd.date_range(df.index[0], df.index[-1], freq=freq)
    return int(len(expected.difference(df.index)))


def log_missing(df: pd.DataFrame, city: str, timeframe: str) -> pd.DataFrame:
    """Warn about NaN values and absent bars; values are left as NaN (interpolation would look ahead)."""
    report = missing_report(df)
    gaps = count_missing_bars(df, timeframe)
    bad = report[report["n_missing"] > 0]
    if gaps:
        logger.warning("%s/%s: %d bars absent from the time index", city, timeframe, gaps)
    for col, r in bad.iterrows():
        logger.warning(
            "%s/%s: column %r has %d NaN (%.2f%%), longest run %d bars",
            city,
            timeframe,
            col,
            r["n_missing"],
            100 * r["pct_missing"],
            r["max_consecutive"],
        )
    return report


def year_chunks(start_date: str, end_date: str) -> list[tuple[str, str]]:
    """Split the inclusive date range [start_date, end_date] into calendar-year chunks."""
    start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
    if start > end:
        raise ValueError(f"start_date {start_date} is after end_date {end_date}.")
    chunks = []
    cur = start
    while cur <= end:
        chunk_end = min(pd.Timestamp(year=cur.year, month=12, day=31), end)
        chunks.append((cur.strftime("%Y-%m-%d"), chunk_end.strftime("%Y-%m-%d")))
        cur = chunk_end + pd.Timedelta(days=1)
    return chunks


def _get_json_with_retry(
    params: dict,
    timeout: int = 30,
    max_retries: int = 4,
    backoff: float = 2.0,
    sleep: Callable[[float], None] | None = None,
) -> dict:
    """GET the archive endpoint, retrying network errors, 429 and 5xx with exponential backoff."""
    for attempt in range(max_retries + 1):
        try:
            resp = requests.get(ARCHIVE_URL, params=params, timeout=timeout)
        except (requests.ConnectionError, requests.Timeout) as exc:
            if attempt == max_retries:
                raise
            reason, wait = repr(exc), backoff**attempt
        else:
            if resp.status_code not in RETRY_STATUS or attempt == max_retries:
                resp.raise_for_status()
                return resp.json()
            reason, wait = f"HTTP {resp.status_code}", backoff**attempt
            retry_after = resp.headers.get("Retry-After")
            if retry_after is not None and retry_after.isdigit():
                wait = max(wait, float(retry_after))
        logger.warning("Open-Meteo request failed (%s); retry %d/%d in %.1fs", reason, attempt + 1, max_retries, wait)
        (sleep or time.sleep)(wait)
    raise RuntimeError("unreachable")  # pragma: no cover


def fetch_weather(
    lat: float,
    lon: float,
    timeframe: str = "1d",
    since: str = "2016-01-01",
    end_date: str | None = None,
    timeout: int = 30,
    max_retries: int = 4,
    backoff: float = 2.0,
    model: str | None = DEFAULT_MODEL,
) -> pd.DataFrame:
    """Fetch historical weather from Open-Meteo Archive API and normalize to WEATHER_COLUMNS.

    `model` pins the reanalysis dataset (`None` uses Open-Meteo's mixed "best match").

    The range is downloaded one calendar year at a time so long hourly series (~87k bars since 2016)
    do not hit timeouts or rate limits; each request is retried with exponential backoff.
    """
    if timeframe not in ("1d", "1h"):
        raise ValueError(f"Unsupported timeframe: {timeframe}. Expected '1d' or '1h'.")

    if end_date is None:
        end_date = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    var_map = _DAILY_VARS if timeframe == "1d" else _HOURLY_VARS
    section = "daily" if timeframe == "1d" else "hourly"
    frames = []
    for chunk_start, chunk_end in year_chunks(since, end_date):
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": chunk_start,
            "end_date": chunk_end,
            section: ",".join(var_map.keys()),
            "timezone": "UTC",
        }
        if model:
            params["models"] = model
        payload = _get_json_with_retry(params, timeout=timeout, max_retries=max_retries, backoff=backoff)[section]
        frames.append(pd.DataFrame(payload))

    df = pd.concat(frames, ignore_index=True).rename(columns=var_map)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.drop_duplicates(subset="time", keep="last").set_index("time")
    df = trim_trailing_missing(validate_weather_frame(df))
    return drop_incomplete_periods(df, timeframe)


def load_weather(
    city: str,
    cfg: dict,
    timeframe: str = "1d",
    refresh: bool = False,
) -> pd.DataFrame:
    """Read cached Parquet for `city` and `timeframe`, or fetch from Open-Meteo if absent."""
    model = cfg.get("openmeteo_model", DEFAULT_MODEL)
    path = cache_path(city, timeframe, model)
    if path.exists() and not refresh:
        return validate_weather_frame(pd.read_parquet(path))

    city_cfg = cfg["cities"][city]
    df = fetch_weather(
        lat=city_cfg["lat"],
        lon=city_cfg["lon"],
        timeframe=timeframe,
        since=cfg["since"],
        model=model,
    )
    log_missing(df, city, timeframe)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df


def prefetch(
    cfg: dict,
    cities: list[str] | None = None,
    timeframes: list[str] | None = None,
    refresh: bool = False,
) -> dict[tuple[str, str], int]:
    """Fill the Parquet cache for every requested city x timeframe; returns the bar count of each."""
    cities = list(cfg["cities"]) if cities is None else cities
    timeframes = list(cfg["timeframes"]) if timeframes is None else timeframes
    counts = {}
    for city in cities:
        for tf in timeframes:
            df = load_weather(city, cfg, timeframe=tf, refresh=refresh)
            counts[(city, tf)] = len(df)
            logger.info("%s/%s: %d bars (%s -> %s)", city, tf, len(df), df.index.min(), df.index.max())
    return counts


def main() -> None:
    from meteo.pipeline import load_config  # local import: pipeline depends on this module

    cfg = load_config()
    ap = argparse.ArgumentParser(description="Download and cache Open-Meteo history as Parquet.")
    ap.add_argument("--all", action="store_true", help="All cities and timeframes in config.yaml")
    ap.add_argument("--city", nargs="+", choices=list(cfg["cities"]), help="Cities to download")
    ap.add_argument("--tf", nargs="+", choices=list(cfg["timeframes"]), help="Timeframes to download")
    ap.add_argument("--refresh", action="store_true", help="Re-download even if a cache file exists")
    args = ap.parse_args()
    if not args.all and not args.city:
        ap.error("pass --all or at least one --city")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    counts = prefetch(cfg, cities=None if args.all else args.city, timeframes=args.tf, refresh=args.refresh)
    for (city, tf), n in counts.items():
        print(f"{city:>8} {tf:>3}: {n:>7} bars -> {cache_path(city, tf, cfg.get('openmeteo_model', DEFAULT_MODEL))}")


if __name__ == "__main__":
    main()
