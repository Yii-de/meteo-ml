"""Archived NWP and AI-model forecasts by lead day, from Open-Meteo's Previous Runs API.

For every target day the API keeps what each model forecast 1, 2, ... days before (`temperature_2m_previous_dayN`).
This module turns those hourly values into daily forecasts on the same UTC days as the ERA5 series of `meteo.data`:

    temp_d{N}    daily mean 2m temperature (deg C) forecast N days ahead
    precip_d{N}  daily precipitation sum (mm) forecast N days ahead

A day is kept only when all 24 hours are present, so a partial run never looks like a full forecast.
Raw downloads are cached in `data/nwp_{city}_{model}.parquet` (not committed).

    python -m meteo.nwp_archive --all
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass

import pandas as pd

from meteo.data import DATA_DIR, FORECAST_URL, _get_json_with_retry

PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
LEAD_DAYS: tuple[int, ...] = (1, 2, 3, 4, 5)
CHUNK_DAYS = 180  # one request per ~half year keeps responses small and below the API timeout

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class NwpModel:
    """One forecast source: its Open-Meteo id, a display name and whether it is physics-based or an AI model."""

    key: str
    openmeteo: str
    name: str
    kind: str  # "physics" | "ai"


NWP_MODELS: dict[str, NwpModel] = {
    m.key: m
    for m in (
        NwpModel("ecmwf_ifs", "ecmwf_ifs025", "ECMWF IFS", "physics"),
        NwpModel("gfs", "gfs_global", "NOAA GFS", "physics"),
        NwpModel("icon", "icon_global", "DWD ICON", "physics"),
        NwpModel("jma", "jma_gsm", "JMA GSM", "physics"),
        NwpModel("ukmo", "ukmo_global_deterministic_10km", "UK Met Office", "physics"),
        NwpModel("gem", "gem_global", "Canada GEM", "physics"),
        NwpModel("ecmwf_aifs", "ecmwf_aifs025_single", "ECMWF AIFS", "ai"),
        NwpModel("graphcast", "gfs_graphcast025", "GraphCast (GFS)", "ai"),
    )
}


def cache_path(city: str, model: str):
    return DATA_DIR / f"nwp_{city}_{model}.parquet"


def _hourly_vars(lead_days: tuple[int, ...]) -> list[str]:
    return [f"{var}_previous_day{n}" for n in lead_days for var in ("temperature_2m", "precipitation")]


def daily_from_hourly(hourly: pd.DataFrame, lead_days: tuple[int, ...] = LEAD_DAYS) -> pd.DataFrame:
    """Aggregate hourly `*_previous_dayN` columns to UTC days; days missing any hour become NaN."""
    out = {}
    for n in lead_days:
        for var, col, how in (("temperature_2m", "temp", "mean"), ("precipitation", "precip", "sum")):
            src = f"{var}_previous_day{n}"
            values = hourly[src] if src in hourly else pd.Series(float("nan"), index=hourly.index)
            grouped = values.resample("D")
            full = grouped.count() == 24
            out[f"{col}_d{n}"] = getattr(grouped, how)().where(full)
    daily = pd.DataFrame(out)
    daily.index.name = "time"
    return daily.astype(float)


def fetch_nwp_runs(
    lat: float,
    lon: float,
    model: str,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    lead_days: tuple[int, ...] = LEAD_DAYS,
    timeout: int = 90,
) -> pd.DataFrame:
    """Daily forecasts of one model for target days `start..end` (inclusive), one column per variable and lead."""
    om = NWP_MODELS[model].openmeteo
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    frames = []
    chunk_start = start
    while chunk_start <= end:
        chunk_end = min(chunk_start + pd.Timedelta(days=CHUNK_DAYS - 1), end)
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": chunk_start.strftime("%Y-%m-%d"),
            "end_date": chunk_end.strftime("%Y-%m-%d"),
            "hourly": ",".join(_hourly_vars(lead_days)),
            "models": om,
            "timezone": "UTC",
        }
        payload = _get_json_with_retry(params, timeout=timeout, url=PREVIOUS_RUNS_URL)["hourly"]
        hourly = pd.DataFrame(payload).set_index("time")
        hourly.index = pd.to_datetime(hourly.index, utc=True)
        frames.append(daily_from_hourly(hourly.apply(pd.to_numeric, errors="coerce"), lead_days))
        chunk_start = chunk_end + pd.Timedelta(days=1)
    daily = pd.concat(frames).sort_index()
    return daily[~daily.index.duplicated(keep="last")]


def load_nwp_runs(
    city: str,
    model: str,
    cfg: dict,
    *,
    start: str = "2021-01-01",
    end: str | pd.Timestamp | None = None,
    refresh: bool = False,
) -> pd.DataFrame:
    """Cached daily forecasts of `model` for a city in config.yaml; leading days without any forecast are dropped."""
    path = cache_path(city, model)
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    c = cfg["cities"][city]
    end = pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=1) if end is None else pd.Timestamp(end)
    daily = fetch_nwp_runs(c["lat"], c["lon"], model, start, end.tz_localize(None) if end.tzinfo else end)
    has_any = daily.notna().any(axis=1)
    daily = daily.loc[has_any.idxmax() :] if has_any.any() else daily.iloc[:0]
    path.parent.mkdir(parents=True, exist_ok=True)
    daily.to_parquet(path)
    return daily


def fetch_live_forecasts(
    lat: float,
    lon: float,
    models: list[str] | None = None,
    lead_days: tuple[int, ...] = LEAD_DAYS,
    today: pd.Timestamp | None = None,
    timeout: int = 60,
) -> dict[str, pd.DataFrame]:
    """The latest run of every model, in the archive layout: row = target day `today + N`, column `*_d{N}`.

    The latest run is treated as issued `today` (UTC), so the target day `today + N` has lead `N`, matching
    `*_previous_dayN` in the archive. Models without data (e.g. a run not published yet) get all-NaN columns.
    """
    models = models or list(NWP_MODELS)
    today = pd.Timestamp.now(tz="UTC") if today is None else pd.Timestamp(today)
    today = (today.tz_localize("UTC") if today.tzinfo is None else today.tz_convert("UTC")).normalize()
    ids = {m: NWP_MODELS[m].openmeteo for m in models}
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": "temperature_2m,precipitation",
        "models": ",".join(ids.values()),
        "forecast_days": max(lead_days) + 1,
        "timezone": "UTC",
    }
    payload = _get_json_with_retry(params, timeout=timeout, url=FORECAST_URL)["hourly"]
    index = pd.to_datetime(pd.Index(payload["time"]), utc=True)
    targets = pd.DatetimeIndex([today + pd.Timedelta(days=n) for n in lead_days], name="time")
    out = {}
    for model, om in ids.items():
        hourly = pd.DataFrame(index=index)
        for var in ("temperature_2m", "precipitation"):
            values = payload.get(f"{var}_{om}", payload.get(var) if len(ids) == 1 else None)
            hourly[f"{var}_previous_day0"] = pd.to_numeric(pd.Series(values, index=index), errors="coerce")
        day = daily_from_hourly(hourly, lead_days=(0,)).reindex(targets)
        frame = pd.DataFrame(index=targets)
        for n in lead_days:
            target = today + pd.Timedelta(days=n)
            frame[f"temp_d{n}"] = day["temp_d0"].where(day.index == target)
            frame[f"precip_d{n}"] = day["precip_d0"].where(day.index == target)
        out[model] = frame.astype(float)
    return out


def main() -> None:  # pragma: no cover - thin CLI wrapper
    from meteo.pipeline import load_config

    parser = argparse.ArgumentParser(description="Download archived NWP / AI-model forecasts by lead day.")
    parser.add_argument("--city", action="append", help="city key in config.yaml (repeatable); default: all")
    parser.add_argument("--model", action="append", choices=list(NWP_MODELS), help="default: all")
    parser.add_argument("--all", action="store_true", help="every city x model")
    parser.add_argument("--refresh", action="store_true", help="re-download even when cached")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = load_config()
    for city in args.city or list(cfg["cities"]):
        for model in args.model or list(NWP_MODELS):
            df = load_nwp_runs(city, model, cfg, refresh=args.refresh)
            span = f"{df.index.min():%Y-%m-%d} -> {df.index.max():%Y-%m-%d}" if len(df) else "no data"
            logger.info(
                "%-7s %-11s %s (%d days, d1 temp coverage %.0f%%)",
                city,
                model,
                span,
                len(df),
                100 * df["temp_d1"].notna().mean() if len(df) else 0,
            )


if __name__ == "__main__":  # pragma: no cover
    main()
