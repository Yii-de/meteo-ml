"""Download historical weather data from Open-Meteo Archive API and cache as Parquet.

Source: https://archive-api.open-meteo.com/v1/archive (no API key required).
For educational use only; raw data is not committed to git.

The reanalysis model is pinned (`openmeteo_model` in config.yaml, default `era5_seamless`). Open-Meteo's
default "best match" switches from ERA5 to ECMWF IFS from 2017 onwards, which puts a source break inside
the training data (daily precipitation differs by several mm). ERA5 is published with a ~5 day delay, so
the trailing incomplete bars are dropped.

Pre-download every city x timeframe in config.yaml, then append newly published days later on:
    python -m meteo.data --all
    python -m meteo.data --all --update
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
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"  # recent days ERA5 has not published yet
MAX_PAST_DAYS = 92  # Open-Meteo forecast API limit for `past_days`
DATA_DIR = Path(__file__).resolve().parents[2] / "data"

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "era5_seamless"  # ERA5-Land (0.1 deg) where available, ERA5 (0.25 deg) otherwise

UPDATE_OVERLAP_DAYS = 10  # re-download this many days before the cache end to pick up revised bars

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


def cache_path(city: str, timeframe: str, model: str | None = DEFAULT_MODEL) -> Path:
    """Cache file per city/timeframe/model; `model=None` is Open-Meteo's default "best_match"."""
    return DATA_DIR / f"openmeteo_{city}_{timeframe}_{model or 'best_match'}.parquet"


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


#: Physically plausible range per variable and timeframe; values outside become NaN.
PHYSICAL_BOUNDS: dict[str, dict[str, tuple[float, float]]] = {
    "1d": {
        "temp": (-60.0, 60.0),
        "humidity": (0.0, 100.0),
        "dew_point": (-80.0, 40.0),
        "pressure": (500.0, 1100.0),
        "precip": (0.0, 1000.0),
        "wind_speed": (0.0, 250.0),
        "wind_dir": (0.0, 360.0),
        "radiation": (0.0, 50.0),  # MJ/m^2 per day
    },
    "1h": {
        "temp": (-60.0, 60.0),
        "humidity": (0.0, 100.0),
        "dew_point": (-80.0, 40.0),
        "pressure": (500.0, 1100.0),
        "precip": (0.0, 300.0),
        "wind_speed": (0.0, 400.0),
        "wind_dir": (0.0, 360.0),
        "radiation": (0.0, 1500.0),  # W/m^2
    },
}

#: Slowly varying state variables that may be forward-filled across short gaps.
#: Precipitation and radiation are never filled: a missing rain bar is not "same as before".
FILLABLE_COLUMNS: tuple[str, ...] = ("temp", "humidity", "dew_point", "pressure", "wind_speed", "wind_dir")
DEFAULT_MAX_FFILL: dict[str, int] = {"1d": 1, "1h": 3}


def quality_control(
    df: pd.DataFrame,
    timeframe: str,
    max_ffill: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Causal quality control: regular time grid, physical bounds, short gap fill, dew point <= temperature.

    Every rule is either point-wise or uses only past bars (forward fill), so applying QC to the whole
    history never lets a future observation change a past value. Returns the cleaned frame and a per-column
    report (`out_of_range`, `dew_point_capped`, `filled`, `remaining_nan`); `report.attrs["bars_inserted"]`
    counts timestamps added to make the grid regular.
    """
    if timeframe not in PHYSICAL_BOUNDS:
        raise ValueError(f"Unsupported timeframe: {timeframe}. Expected '1d' or '1h'.")
    limit = DEFAULT_MAX_FFILL[timeframe] if max_ffill is None else max_ffill
    out = df.copy()
    report = pd.DataFrame(0, index=list(out.columns), columns=["out_of_range", "dew_point_capped", "filled"])

    # 1. Regular grid: absent bars become explicit NaN rows so shift/rolling count real time steps.
    bars_inserted = 0
    if len(out) > 1:
        grid = pd.date_range(out.index[0], out.index[-1], freq="D" if timeframe == "1d" else "h")
        bars_inserted = len(grid.difference(out.index))
        out = out.reindex(grid)
        out.index.name = df.index.name

    # 2. Physical bounds first, so impossible values (e.g. wind_dir -50 or 720) become NaN instead of
    #    being wrapped into a valid-looking angle; only then map the valid 360 deg onto 0 deg.
    for col, (lo, hi) in PHYSICAL_BOUNDS[timeframe].items():
        if col not in out:
            continue
        bad = (out[col] < lo) | (out[col] > hi)
        report.loc[col, "out_of_range"] = int(bad.sum())
        out.loc[bad, col] = float("nan")
    if "wind_dir" in out:
        out["wind_dir"] = out["wind_dir"] % 360.0

    # 3. Causal forward fill of short gaps in slowly varying state variables.
    if limit > 0:
        for col in FILLABLE_COLUMNS:
            if col not in out:
                continue
            before = out[col].isna()
            out[col] = out[col].ffill(limit=limit)
            report.loc[col, "filled"] = int((before & out[col].notna()).sum())

    # 4. Dew point cannot exceed air temperature (supersaturation is a rounding artefact). Runs after the
    #    forward fill so a filled dew point can never end up above a lower, freshly observed temperature.
    if {"temp", "dew_point"} <= set(out.columns):
        over = out["dew_point"] > out["temp"]
        report.loc["dew_point", "dew_point_capped"] = int(over.sum())
        out.loc[over, "dew_point"] = out.loc[over, "temp"]

    report["remaining_nan"] = out.isna().sum().reindex(report.index).astype(int)
    report.attrs["bars_inserted"] = bars_inserted
    return out, report


def log_quality(report: pd.DataFrame, city: str, timeframe: str) -> None:
    """Warn about every QC action taken for one city/timeframe."""
    inserted = report.attrs.get("bars_inserted", 0)
    if inserted:
        logger.warning("%s/%s: QC inserted %d absent bars as NaN", city, timeframe, inserted)
    for col, r in report.iterrows():
        if r[["out_of_range", "dew_point_capped", "filled", "remaining_nan"]].any():
            logger.warning(
                "%s/%s: QC %s -> out_of_range=%d dew_point_capped=%d filled=%d remaining_nan=%d",
                city,
                timeframe,
                col,
                r["out_of_range"],
                r["dew_point_capped"],
                r["filled"],
                r["remaining_nan"],
            )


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
    url: str = ARCHIVE_URL,
) -> dict:
    """GET an Open-Meteo endpoint, retrying network errors, 429 and 5xx with exponential backoff."""
    for attempt in range(max_retries + 1):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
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


def fetch_recent_weather(
    lat: float,
    lon: float,
    timeframe: str = "1d",
    past_days: int = 14,
    timeout: int = 30,
    max_retries: int = 4,
    backoff: float = 2.0,
    now: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Last `past_days` closed bars from the Open-Meteo Forecast API, normalized to WEATHER_COLUMNS.

    Used only to fill the days ERA5 has not published yet (~5 days) so a live forecast starts from today.
    This is the forecast model's own analysis, not ERA5, so values can differ slightly from the archive;
    never use it for training or evaluation. Today's open bar and all future bars are dropped.
    """
    if timeframe not in ("1d", "1h"):
        raise ValueError(f"Unsupported timeframe: {timeframe}. Expected '1d' or '1h'.")
    if not 1 <= past_days <= MAX_PAST_DAYS:
        raise ValueError(f"past_days must be in [1, {MAX_PAST_DAYS}], got {past_days}.")
    var_map = _DAILY_VARS if timeframe == "1d" else _HOURLY_VARS
    section = "daily" if timeframe == "1d" else "hourly"
    params = {
        "latitude": lat,
        "longitude": lon,
        "past_days": past_days,
        "forecast_days": 1,
        section: ",".join(var_map.keys()),
        "timezone": "UTC",
    }
    payload = _get_json_with_retry(params, timeout=timeout, max_retries=max_retries, backoff=backoff, url=FORECAST_URL)
    df = pd.DataFrame(payload[section]).rename(columns=var_map)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = validate_weather_frame(df.drop_duplicates(subset="time", keep="last").set_index("time"))
    return trim_trailing_missing(drop_incomplete_periods(df, timeframe, now=now))


def merge_update(cached: pd.DataFrame, fresh: pd.DataFrame) -> pd.DataFrame:
    """Append `fresh` bars to `cached`; where both have a bar, the freshly downloaded value wins."""
    if fresh.empty:
        return cached
    merged = pd.concat([cached[cached.index < fresh.index[0]], fresh])
    return merged[~merged.index.duplicated(keep="last")].sort_index()


def load_weather(
    city: str,
    cfg: dict,
    timeframe: str = "1d",
    refresh: bool = False,
    clean: bool = True,
    update: bool = False,
) -> pd.DataFrame:
    """Read cached Parquet for `city` and `timeframe` (fetching it if absent) and apply quality control.

    The cache keeps the raw download; QC runs on every load so rule changes never need a re-download.
    With `update=True` only the days after the cache end (plus `UPDATE_OVERLAP_DAYS`) are downloaded.
    """
    model = cfg.get("openmeteo_model", DEFAULT_MODEL)
    path = cache_path(city, timeframe, model)
    df = validate_weather_frame(pd.read_parquet(path)) if path.exists() and not refresh else None
    if df is not None and df.empty:
        logger.warning("%s/%s: cache %s is empty; downloading the full history", city, timeframe, path.name)
        df = None
    if df is not None:
        if update:
            city_cfg = cfg["cities"][city]
            start = (df.index[-1] - pd.Timedelta(days=UPDATE_OVERLAP_DAYS)).strftime("%Y-%m-%d")
            fresh = fetch_weather(
                lat=city_cfg["lat"], lon=city_cfg["lon"], timeframe=timeframe, since=start, model=model
            )
            n_before, last_before = len(df), df.index[-1]
            df = merge_update(df, fresh)
            logger.info(
                "%s/%s: +%d bars (cache end %s -> %s)", city, timeframe, len(df) - n_before, last_before, df.index[-1]
            )
            df.to_parquet(path)
    else:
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
    if not clean:
        return df
    max_ffill = cfg.get("qc", {}).get("max_ffill", {}).get(timeframe)
    df, report = quality_control(df, timeframe, max_ffill=max_ffill)
    log_quality(report, city, timeframe)
    return df


def prefetch(
    cfg: dict,
    cities: list[str] | None = None,
    timeframes: list[str] | None = None,
    refresh: bool = False,
    update: bool = False,
) -> pd.DataFrame:
    """Fill the Parquet cache for every requested city x timeframe and return a data quality report.

    One row per city/timeframe: bar count, date range, days behind today, and the QC actions that
    `load_weather` applies (absent bars inserted, out-of-range values, dew point caps, filled values,
    NaN left after QC). The report is also written to `data/quality_report.csv`.
    """
    cities = list(cfg["cities"]) if cities is None else cities
    timeframes = list(cfg["timeframes"]) if timeframes is None else timeframes
    model = cfg.get("openmeteo_model", DEFAULT_MODEL)
    today = pd.Timestamp.now(tz="UTC").normalize()
    rows = []
    for city in cities:
        for tf in timeframes:
            raw = load_weather(city, cfg, timeframe=tf, refresh=refresh, update=update, clean=False)
            max_ffill = cfg.get("qc", {}).get("max_ffill", {}).get(tf)
            clean, qc = quality_control(raw, tf, max_ffill=max_ffill)
            rows.append(
                {
                    "city": city,
                    "timeframe": tf,
                    "model": model,
                    "bars": len(clean),
                    "start": clean.index.min(),
                    "end": clean.index.max(),
                    "days_behind": (today - clean.index.max().normalize()).days,
                    "bars_inserted": qc.attrs["bars_inserted"],
                    "out_of_range": int(qc["out_of_range"].sum()),
                    "dew_point_capped": int(qc["dew_point_capped"].sum()),
                    "filled": int(qc["filled"].sum()),
                    "remaining_nan": int(qc["remaining_nan"].sum()),
                }
            )
            log_quality(qc, city, tf)
    report = pd.DataFrame(rows)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    report.to_csv(DATA_DIR / "quality_report.csv", index=False)
    return report


def main() -> None:
    from meteo.pipeline import load_config  # local import: pipeline depends on this module

    cfg = load_config()
    ap = argparse.ArgumentParser(description="Download and cache Open-Meteo history as Parquet.")
    ap.add_argument("--all", action="store_true", help="All cities and timeframes in config.yaml")
    ap.add_argument("--city", nargs="+", choices=list(cfg["cities"]), help="Cities to download")
    ap.add_argument("--tf", nargs="+", choices=list(cfg["timeframes"]), help="Timeframes to download")
    ap.add_argument("--refresh", action="store_true", help="Re-download even if a cache file exists")
    ap.add_argument("--update", action="store_true", help="Download only days newer than the cache end")
    args = ap.parse_args()
    if not args.all and not args.city:
        ap.error("pass --all or at least one --city")
    if args.refresh and args.update:
        ap.error("--refresh and --update are mutually exclusive")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    report = prefetch(
        cfg, cities=None if args.all else args.city, timeframes=args.tf, refresh=args.refresh, update=args.update
    )
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(report.assign(start=report["start"].dt.date, end=report["end"].dt.date).to_string(index=False))
    print(f"\nCache: {DATA_DIR} · quality report: {DATA_DIR / 'quality_report.csv'}")


if __name__ == "__main__":
    main()
