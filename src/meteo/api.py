"""Web API and static site for the Meteo ML web app (owned by Member 5).

Run locally:
    uvicorn meteo.api:app --reload            # http://127.0.0.1:8000

The API reuses the library as-is: `meteo.nwp` (Open-Meteo NWP, air quality), `meteo.forecast` (live ML
forecast and its local skill), `meteo.pipeline.run_all` (walk-forward on the Design period) and
`meteo.locations` (any place, added to a copy of the config). Every evaluation it returns is computed on the
Design period; only the live ML forecast is trained on all published ERA5 bars (see `meteo.forecast`).
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from meteo import forecast as fc
from meteo import nwp
from meteo.dashboard import PRIMARY_ERROR, default_model, fold_metrics
from meteo.locations import Location, config_locations, search_locations, with_location
from meteo.models import MODEL_NAMES
from meteo.pipeline import BASELINES, load_config, run_all

WEB_DIR = Path(__file__).resolve().parents[2] / "web"
HOURLY_HOURS = 48
HISTORY_DAYS = 14

app = FastAPI(title="Meteo ML", docs_url="/api/docs", openapi_url="/api/openapi.json")

# ---------------------------------------------------------------------------------------------------------------
# Small in-process TTL cache, plus one lock per key so two requests never download or train the same thing twice.

_cache: dict[tuple, tuple[float, Any]] = {}
_locks: dict[tuple, threading.Lock] = {}
_locks_guard = threading.Lock()


def cached(key: tuple, ttl: float, compute: Callable[[], Any]) -> Any:
    hit = _cache.get(key)
    if hit is not None and hit[0] > time.monotonic():
        return hit[1]
    with _locks_guard:
        lock = _locks.setdefault(key, threading.Lock())
    with lock:
        hit = _cache.get(key)
        if hit is not None and hit[0] > time.monotonic():
            return hit[1]
        value = compute()
        _cache[key] = (time.monotonic() + ttl, value)
    _evict_expired()
    return value


def _evict_expired() -> None:
    """Drop expired entries and their idle locks, so a long-running server does not keep every key ever asked."""
    now = time.monotonic()
    with _locks_guard:
        for key in [k for k, (expires, _) in list(_cache.items()) if expires <= now]:
            lock = _locks.get(key)
            if lock is None or lock.acquire(blocking=False):
                _cache.pop(key, None)
                _locks.pop(key, None)
                if lock is not None:
                    lock.release()


def clear_cache() -> None:
    _cache.clear()
    _locks.clear()


# ---------------------------------------------------------------------------------------------------------------
# JSON helpers: NaN/NaT/inf become null, timestamps become ISO strings.


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    if value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _missing(value: Any) -> bool:
    return value is None or bool(pd.isna(value))


def _records(df: pd.DataFrame, index_name: str = "time") -> list[dict]:
    out = df.reset_index().rename(columns={df.index.name or "index": index_name})
    return _clean(out.to_dict(orient="records"))


def _place(loc: Location, key: str | None = None) -> dict:
    out = {
        "name": loc.name,
        "detail": loc.detail,
        "label": loc.label,
        "lat": loc.lat,
        "lon": loc.lon,
        "timezone": loc.timezone,
    }
    if key is not None:
        out["key"] = key
    return out


def _resolve(lat: float, lon: float, name: str, detail: str, tz: str) -> tuple[Location, dict, str]:
    loc = Location(name or f"{lat:.3f}, {lon:.3f}", lat, lon, detail, tz)
    cfg, key = with_location(load_config(), loc)
    return loc, cfg, key


def _upstream_error(what: str, exc: Exception) -> HTTPException:
    return HTTPException(status_code=502, detail=f"Không tải được {what} ({type(exc).__name__}).")


# ---------------------------------------------------------------------------------------------------------------
# Places


@app.get("/api/places/presets")
def presets() -> list[dict]:
    """The cities of config.yaml."""
    cfg = load_config()
    return [_place(loc, key) for loc, key in zip(config_locations(cfg), cfg["cities"], strict=True)]


@app.get("/api/places/search")
def search(q: str = Query(..., min_length=1, max_length=100)) -> list[dict]:
    """Places matching `q` (Open-Meteo Geocoding)."""
    try:
        found = cached(("search", q.strip().lower()), 24 * 3600, lambda: search_locations(q))
    except Exception as exc:
        raise _upstream_error("danh sách địa điểm", exc) from exc
    return [_place(loc) for loc in found]


# ---------------------------------------------------------------------------------------------------------------
# Weather-website data (Open-Meteo NWP)


@app.get("/api/weather")
def weather(lat: float = Query(..., ge=-90, le=90), lon: float = Query(..., ge=-180, le=180)) -> dict:
    """Current conditions, the next 48 hours and 7 days (local time), plus air quality when available."""
    key = (round(lat, 3), round(lon, 3))
    try:
        details = cached(("nwp", *key), 15 * 60, lambda: nwp.fetch_nwp_details(lat, lon))
    except Exception as exc:
        raise _upstream_error("dự báo Open-Meteo", exc) from exc
    try:
        air = _clean(cached(("air", *key), 30 * 60, lambda: nwp.fetch_air_quality(lat, lon)).to_dict())
    except Exception:  # air quality is optional
        air = None

    current = details.current.to_dict()
    icon, text = nwp.weather_text(current.get("weather_code"), bool(current.get("is_day", 1)))
    wind_dir, uv = current.get("wind_direction_10m"), current.get("uv_index")
    current.update(
        icon=icon,
        text=text,
        wind_dir_text=None if _missing(wind_dir) else nwp.wind_direction(wind_dir),
        uv_text=None if _missing(uv) else nwp.uv_level(uv),
    )
    if air is not None and air.get("us_aqi") is not None:
        air["level"], air["color"] = nwp.aqi_level(air["us_aqi"])

    now = details.current["time"]
    hourly = details.hourly[details.hourly.index >= now.floor("h")].head(HOURLY_HOURS).copy()
    hourly[["icon", "text"]] = [
        nwp.weather_text(c, bool(d)) for c, d in zip(hourly["weather_code"], hourly["is_day"], strict=True)
    ]
    daily = details.daily.copy()
    daily[["icon", "text"]] = [nwp.weather_text(c) for c in daily["weather_code"]]
    return {
        "timezone": details.timezone,
        "current": _clean(current),
        "hourly": _records(hourly, "time"),
        "daily": _records(daily, "date"),
        "air": air,
    }


# ---------------------------------------------------------------------------------------------------------------
# This project's ML model


@app.get("/api/ml/forecast")
def ml_forecast(
    lat: float = Query(..., ge=-90, le=90),
    lon: float = Query(..., ge=-180, le=180),
    name: str = "",
    detail: str = "",
    tz: str = "UTC",
) -> dict:
    """ML forecast for the next days, the last 14 observed days and the model inputs (bias-corrected)."""
    loc, cfg, key = _resolve(lat, lon, name, detail, tz)
    try:
        weather_df, forecast_df, era5_end = cached(("ml", key), 3 * 3600, lambda: fc.live_forecast(key, cfg))
    except Exception as exc:
        raise _upstream_error("dữ liệu cho mô hình", exc) from exc
    try:
        nwp_daily = cached(("nwp_daily", key), 3600, lambda: fc.fetch_nwp_forecast(loc.lat, loc.lon))
    except Exception:  # the comparison is optional
        nwp_daily = None

    days = forecast_df.copy()
    if nwp_daily is not None:
        days = days.join(nwp_daily.add_prefix("nwp_"), how="left")
    days[["icon", "text"]] = [_sky(p) for p in days["rain_prob"]]
    history = weather_df.iloc[-HISTORY_DAYS:][["temp", "precip"]]
    bias = weather_df.attrs.get("input_bias")
    return {
        "place": _place(loc, key),
        "model": fc.FORECAST_MODEL,
        "rain_threshold_mm": float(cfg.get("rain_threshold_mm", 1.0)),
        "issued_from": _clean(forecast_df.attrs["issued_from"]),
        "era5_end": _clean(era5_end),
        "days": _records(days, "date"),
        "history": _records(history, "date"),
        "latest_obs": _clean({"date": weather_df.index[-1], **weather_df.iloc[-1].to_dict()}),
        "input_bias": None if bias is None else _clean(bias.to_dict()),
    }


def _sky(rain_prob: float) -> tuple[str, str]:
    if rain_prob >= 0.6:
        return "🌧️", "Có mưa"
    if rain_prob >= 0.35:
        return "🌦️", "Có thể có mưa"
    return "⛅", "Ít khả năng mưa"


@app.get("/api/ml/skill")
def ml_skill(
    lat: float = Query(..., ge=-90, le=90),
    lon: float = Query(..., ge=-180, le=180),
    name: str = "",
    detail: str = "",
    tz: str = "UTC",
) -> dict:
    """Walk-forward skill of the ML forecast at this place for every horizon (Design period only)."""
    _, cfg, key = _resolve(lat, lon, name, detail, tz)
    try:
        skill = cached(("skill", key), 7 * 24 * 3600, lambda: fc.local_skill(key, cfg))
    except Exception as exc:
        detail = f"Chưa kiểm chứng được mô hình ở đây ({type(exc).__name__})."
        raise HTTPException(status_code=503, detail=detail) from exc
    level = fc.trust_level(skill)
    rows = []
    for h in sorted(skill.index.get_level_values("horizon").unique()):
        t, r = skill.loc[("temp", h)], skill.loc[("rain", h)]
        rows.append(
            {
                "horizon": int(h),
                "temp_mae": t["error"],
                "temp_vs_clim": t["skill_vs_clim"],
                "temp_vs_pers": t["skill_vs_pers"],
                "rain_brier": r["error"],
                "rain_vs_clim": r["skill_vs_clim"],
                "rain_vs_pers": r["skill_vs_pers"],
                "n": int(t["n"]),
            }
        )
    return {
        "level": level,
        "text": fc.TRUST_TEXT[level],
        "holdout_start": str(cfg["holdout_start"]),
        "by_horizon": _clean(rows),
    }


# ---------------------------------------------------------------------------------------------------------------
# Model verification (walk-forward on the Design period)


@app.get("/api/model-check")
def model_check(
    lat: float = Query(..., ge=-90, le=90),
    lon: float = Query(..., ge=-180, le=180),
    name: str = "",
    detail: str = "",
    tz: str = "UTC",
    tf: str = Query("1d", pattern="^(1d|1h)$"),
    task: str = Query("temp", pattern="^(temp|rain)$"),
    horizon: int | None = Query(None, ge=1, le=168),
    model: str | None = None,
) -> dict:
    """Walk-forward results of every model on the Design period, plus series for one inspected model."""
    loc, cfg, key = _resolve(lat, lon, name, detail, tz)
    if tf == "1h" and key not in load_config()["cities"]:
        raise HTTPException(status_code=400, detail="Dữ liệu theo giờ chỉ có cho các thành phố trong config.yaml.")
    h = int(cfg["horizons"][tf]) if horizon is None else horizon
    models = MODEL_NAMES[task]
    if model is not None and model not in models:
        raise HTTPException(status_code=400, detail=f"Mô hình không hợp lệ: {model}.")
    try:
        summary, exps = cached(
            ("check", key, tf, task, h), 6 * 3600, lambda: run_all(key, tf, task, cfg, horizon=h, models=models)
        )
    except Exception as exc:
        raise _upstream_error("kết quả walk-forward", exc) from exc

    chosen = model or default_model(summary, task)
    wf = exps[chosen].wf
    preds = wf.predictions.drop(columns=["fold"]).round(4)
    folds = fold_metrics(exps, task)
    importance = None if wf.importance is None else wf.importance.head(15)
    return {
        "place": _place(loc, key),
        "tf": tf,
        "task": task,
        "horizon": h,
        "holdout_start": str(cfg["holdout_start"]),
        "models": list(models),
        "baselines": list(BASELINES),
        "primary_error": PRIMARY_ERROR[task],
        "model": chosen,
        "summary": _records(summary, "model"),
        "folds": _records(folds.set_index("model"), "model"),
        "run": _clean(
            {
                "n_folds": len(wf.folds),
                "n_predictions": len(wf.predictions),
                "start": wf.predictions.index.min(),
                "end": wf.predictions.index.max(),
                "thresholds": wf.folds["threshold"].tolist() if "threshold" in wf.folds else None,
            }
        ),
        "predictions": _clean({"time": list(preds.index), **{c: preds[c].tolist() for c in preds.columns}}),
        "importance": None
        if importance is None
        else _clean({"feature": list(importance.index), "value": importance.tolist()}),
    }


# ---------------------------------------------------------------------------------------------------------------
# Pages


@app.get("/", include_in_schema=False)
def index_page() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/model", include_in_schema=False)
def model_page() -> FileResponse:
    return FileResponse(WEB_DIR / "model.html")


app.mount("/static", StaticFiles(directory=WEB_DIR / "static", check_dir=False), name="static")
