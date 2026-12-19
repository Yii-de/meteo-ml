"""Web API and pages of the Meteo ML web app: the one UI for the project's results.

Run locally:
    uvicorn meteo.api:app --reload            # http://127.0.0.1:8000

Three pages, all for the cities of config.yaml:

- **Benchmark** (`/benchmark`): the leaderboard written by `python -m meteo.blend --all` (Design period).
- **Forecast** (`/`): today's runs of every NWP / AI model, the blend with its 80% interval
  (`meteo.blend.live_blend`) and the ERA5 machine-learning forecast (`meteo.forecast`), aligned by target day.
- **Model check** (`/model`): walk-forward results of the ERA5 models on the Design period, with errors by season,
  the reliability of the rain probability and its cost-loss economic value.

Every score shown comes from the Design period. Only the live forecasts are fitted on every published day.
"""

from __future__ import annotations

import json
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
from threadpoolctl import threadpool_limits

from meteo import analysis, foundation
from meteo import blend as bl
from meteo import forecast as fc
from meteo import nwp_archive as na
from meteo.dashboard import PRIMARY_ERROR, default_model, fold_metrics
from meteo.decision import cost_loss_curve
from meteo.models import MODEL_NAMES
from meteo.pipeline import BASELINES, RESULTS_DIR, load_config, run_all

WEB_DIR = Path(__file__).resolve().parents[2] / "web"
HISTORY_DAYS = 14
LEADERBOARD = "blend_leaderboard_design"
FOUNDATION_NAMES = {
    "chronos": "Chronos-Bolt",
    "timesfm": "TimesFM 2.5",
}  # display names; other foundation models show their key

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


def _records(df: pd.DataFrame, index_name: str = "time") -> list[dict]:
    out = df.reset_index().rename(columns={df.index.name or "index": index_name})
    return _clean(out.to_dict(orient="records"))


def _city(key: str) -> tuple[dict, dict]:
    """Config and city entry for a key of config.yaml; 404 for any other place."""
    cfg = load_config()
    if key not in cfg["cities"]:
        raise HTTPException(status_code=404, detail=f"Không có thành phố {key!r} trong config.yaml.")
    return cfg, cfg["cities"][key]


def _upstream_error(what: str, exc: Exception) -> HTTPException:
    return HTTPException(status_code=502, detail=f"Không tải được {what} ({type(exc).__name__}).")


def _sources() -> list[dict]:
    """Display metadata of every forecast source, in a fixed order (it drives colours on every page)."""
    out = [{"key": "blend", "name": "Bộ trộn (EMOS)", "kind": "blend"}]
    out += [{"key": m.key, "name": m.name, "kind": m.kind} for m in na.NWP_MODELS.values()]
    out += [{"key": k, "name": FOUNDATION_NAMES.get(k, k), "kind": "foundation"} for k in foundation.FOUNDATION_MODELS]
    out += [
        {"key": "ml", "name": "LightGBM (ERA5)", "kind": "ml"},
        {"key": "nwp_mean", "name": "Trung bình NWP thô", "kind": "reference"},
        {"key": "persistence", "name": "Persistence", "kind": "baseline"},
        {"key": "climatology", "name": "Climatology", "kind": "baseline"},
    ]
    return out


# ---------------------------------------------------------------------------------------------------------------
# Cities


@app.get("/api/cities")
def cities() -> list[dict]:
    """The cities of config.yaml."""
    cfg = load_config()
    return [{"key": k, "name": c["name"], "lat": c["lat"], "lon": c["lon"]} for k, c in cfg["cities"].items()]


# ---------------------------------------------------------------------------------------------------------------
# Benchmark (Design period)


@app.get("/api/benchmark")
def benchmark() -> dict:
    """Leaderboard of every source for every city and lead, from `python -m meteo.blend --all`."""
    path = RESULTS_DIR / f"{LEADERBOARD}.csv"
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Chưa có bảng xếp hạng: chạy `python -m meteo.blend --all --foundation` để tạo.",
        )
    board = pd.read_csv(path)
    meta_path = path.with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return {"meta": meta, "sources": _sources(), "rows": _clean(board.to_dict(orient="records"))}


# ---------------------------------------------------------------------------------------------------------------
# Live forecast: every model, the blend and the ML model, for the next days


def _live_blend(city: str, cfg: dict, weather: pd.DataFrame, today: pd.Timestamp) -> pd.DataFrame:
    c = cfg["cities"][city]
    archive = {m: na.load_nwp_runs(city, m, cfg) for m in na.NWP_MODELS}
    live = cached(("live", city, today), 3600, lambda: na.fetch_live_forecasts(c["lat"], c["lon"], today=today))
    _, window = bl.blend_settings(cfg)
    with threadpool_limits(1):  # tiny matrices: one thread is several times faster than many
        return bl.live_blend(
            weather,
            archive,
            live,
            today=today,
            rain_threshold_mm=float(cfg.get("rain_threshold_mm", 1.0)),
            window=window or 180,
            ensemble=list(na.NWP_MODELS),
        )


@app.get("/api/forecast")
def forecast(city: str = Query(..., min_length=1, max_length=40)) -> dict:
    """Forecast for the next days: each model, their raw mean, the blend (with 80% interval) and the ML model."""
    cfg, c = _city(city)
    today = pd.Timestamp.now(tz="UTC").normalize()
    try:
        weather, ml, era5_end = cached(("ml", city), 3 * 3600, lambda: fc.live_forecast(city, cfg))
    except Exception as exc:
        raise _upstream_error("dữ liệu quan trắc", exc) from exc
    try:
        blend = cached(("blend", city, today), 3 * 3600, lambda: _live_blend(city, cfg, weather, today))
    except Exception as exc:
        raise _upstream_error("dự báo của các mô hình", exc) from exc

    ml_by_day = ml[["temp", "rain_prob"]].rename(columns={"temp": "ml_temp", "rain_prob": "ml_rain"})
    days = blend.join(ml_by_day, how="outer").sort_index()
    days = days[days.index > weather.index[-1]]
    days["horizon"] = (days.index - today).days
    history = weather.iloc[-HISTORY_DAYS:][["temp", "precip"]]
    return {
        "city": {"key": city, "name": c["name"]},
        "today": _clean(today),
        "last_obs": _clean(weather.index[-1]),
        "era5_end": _clean(era5_end),
        "rain_threshold_mm": float(cfg.get("rain_threshold_mm", 1.0)),
        "sources": _sources(),
        "days": _records(days.drop(columns=["models_used"], errors="ignore"), "date"),
        "history": _records(history, "date"),
    }


# ---------------------------------------------------------------------------------------------------------------
# Model verification of the ERA5 models (walk-forward on the Design period)


def _diagnostics(preds: pd.DataFrame, task: str, city: str, holdout_start: str) -> dict:
    """Errors by season and month, and for rain the reliability table and the cost-loss value curve."""
    by_season = analysis.error_by_season(preds, task, city=city, holdout_start=holdout_start)
    by_month = analysis.error_by_month(preds, task, holdout_start=holdout_start)
    out = {"by_season": _records(by_season, "season"), "by_month": _records(by_month, "month")}
    if task == "rain":
        bins = analysis.reliability_bins(preds, holdout_start=holdout_start)
        out["reliability"] = _records(bins, "bin")
        out["ece"] = _clean(analysis.expected_calibration_error(bins))
        out["cost_loss"] = _records(
            cost_loss_curve(preds["y_true"], preds["proba"]).set_index("cost_loss_ratio"), "ratio"
        )
    return out


@app.get("/api/model-check")
def model_check(
    city: str = Query(..., min_length=1, max_length=40),
    tf: str = Query("1d", pattern="^(1d|1h)$"),
    task: str = Query("temp", pattern="^(temp|rain)$"),
    horizon: int | None = Query(None, ge=1, le=168),
    model: str | None = None,
) -> dict:
    """Walk-forward results of every model on the Design period, plus series and diagnostics for one model."""
    cfg, c = _city(city)
    h = int(cfg["horizons"][tf]) if horizon is None else horizon
    models = MODEL_NAMES[task]
    if model is not None and model not in models:
        raise HTTPException(status_code=400, detail=f"Mô hình không hợp lệ: {model}.")
    try:
        summary, exps = cached(
            ("check", city, tf, task, h), 6 * 3600, lambda: run_all(city, tf, task, cfg, horizon=h, models=models)
        )
    except Exception as exc:
        raise _upstream_error("kết quả walk-forward", exc) from exc

    chosen = model or default_model(summary, task)
    wf = exps[chosen].wf
    preds = wf.predictions.drop(columns=["fold"]).round(4)
    folds = fold_metrics(exps, task)
    importance = None if wf.importance is None else wf.importance.head(15)
    return {
        "city": {"key": city, "name": c["name"]},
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
        "diagnostics": _diagnostics(wf.predictions, task, city, str(cfg["holdout_start"])),
    }


# ---------------------------------------------------------------------------------------------------------------
# Pages


@app.get("/", include_in_schema=False)
def forecast_page() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/benchmark", include_in_schema=False)
def benchmark_page() -> FileResponse:
    return FileResponse(WEB_DIR / "benchmark.html")


@app.get("/model", include_in_schema=False)
def model_page() -> FileResponse:
    return FileResponse(WEB_DIR / "model.html")


app.mount("/static", StaticFiles(directory=WEB_DIR / "static", check_dir=False), name="static")
