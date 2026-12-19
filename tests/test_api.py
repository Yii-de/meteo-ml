"""Offline tests for the web API (FastAPI TestClient; downloads and training are mocked or synthetic)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import meteo.api as api
import meteo.forecast as fc
import meteo.foundation as foundation
import meteo.nwp_archive as na
import meteo.pipeline as pipeline
from meteo.decision import DEFAULT_COST_LOSS_RATIOS
from tests.helpers import synthetic_weather

TODAY = pd.Timestamp.now(tz="UTC").normalize()


def _weather(n: int = 400) -> pd.DataFrame:
    """Synthetic observations ending yesterday."""
    weather = synthetic_weather(n=n)
    weather.index = pd.date_range(end=TODAY - pd.Timedelta(days=1), periods=n, freq="D", tz="UTC", name="time")
    return weather


def _ml_result(weather: pd.DataFrame):
    """What `forecast.live_forecast` returns: weather, the ML forecast from yesterday, the last ERA5 day."""
    days = pd.DatetimeIndex([weather.index[-1] + pd.Timedelta(days=h) for h in (1, 2, 3)], name="time")
    ml = pd.DataFrame({"horizon": [1, 2, 3], "temp": [21.4, 19.6, 18.5], "rain_prob": [0.8, 0.4, 0.1]}, index=days)
    ml.attrs["issued_from"] = weather.index[-1]
    return weather, ml, weather.index[-6]


def _archive(weather: pd.DataFrame, bias: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = {}
    for n in na.LEAD_DAYS:
        out[f"temp_d{n}"] = weather["temp"] + bias + rng.normal(0, 0.5 * n, len(weather))
        out[f"precip_d{n}"] = weather["precip"].clip(lower=0)
    return pd.DataFrame(out, index=weather.index)


def _live(today: pd.Timestamp, temp: float) -> pd.DataFrame:
    targets = pd.DatetimeIndex([today + pd.Timedelta(days=n) for n in na.LEAD_DAYS], name="time")
    frame = pd.DataFrame(index=targets)
    for n in na.LEAD_DAYS:
        frame[f"temp_d{n}"] = np.where(targets == today + pd.Timedelta(days=n), temp + n, np.nan)
        frame[f"precip_d{n}"] = np.where(targets == today + pd.Timedelta(days=n), 2.0, np.nan)
    return frame


@pytest.fixture
def client(monkeypatch):
    api.clear_cache()
    cfg = pipeline.load_config()
    cfg["holdout_start"] = "2022-06-01"
    cfg["walk_forward"]["train_min"]["1d"] = 60
    cfg["walk_forward"]["test_size"]["1d"] = 20
    cfg["blend"]["window"] = 90
    weather = _weather()
    models = ("ecmwf_ifs", "gfs")
    monkeypatch.setattr(api, "load_config", lambda *a, **k: cfg)
    monkeypatch.setattr(pipeline, "load_weather", lambda *a, **k: synthetic_weather(n=200))
    monkeypatch.setattr(fc, "live_forecast", lambda city, cfg: _ml_result(weather))
    monkeypatch.setattr(na, "NWP_MODELS", {m: na.NWP_MODELS[m] for m in models})
    monkeypatch.setattr(na, "load_nwp_runs", lambda city, m, cfg: _archive(weather, 1.5 if m == "gfs" else 0.2, len(m)))
    monkeypatch.setattr(na, "fetch_live_forecasts", lambda lat, lon, today: {m: _live(today, 20.0) for m in models})
    return TestClient(api.app)


def _broken(*args, **kwargs):
    raise ConnectionError("offline")


def test_cities_are_the_config_cities(client):
    cities = client.get("/api/cities").json()
    assert [c["key"] for c in cities] == ["hanoi", "danang", "hcmc", "dalat"]
    assert cities[0]["name"] == "Hanoi" and cities[0]["lat"] == pytest.approx(21.0285)


def test_benchmark_reads_the_leaderboard_or_explains_how_to_make_it(client, monkeypatch, tmp_path):
    monkeypatch.setattr(api, "RESULTS_DIR", tmp_path)
    resp = client.get("/api/benchmark")
    assert resp.status_code == 404 and "meteo.blend --all" in resp.json()["detail"]
    pd.DataFrame(
        {"city": ["hanoi", "hanoi"], "horizon": [1, 1], "source": ["blend", "gfs"], "crps_skill": [0.4, np.nan]}
    ).to_csv(tmp_path / f"{api.LEADERBOARD}.csv", index=False)
    (tmp_path / f"{api.LEADERBOARD}.json").write_text(json.dumps({"period": "Design < 2025-01-01"}))
    data = client.get("/api/benchmark").json()
    assert data["meta"]["period"] == "Design < 2025-01-01"
    assert data["rows"][1] == {"city": "hanoi", "horizon": 1, "source": "gfs", "crps_skill": None}
    assert {"blend", "nwp_mean", "ml", "chronos"} <= {s["key"] for s in data["sources"]}


def test_forecast_shows_each_model_the_blend_and_the_ml_model_by_day(client):
    data = client.get("/api/forecast", params={"city": "hanoi"}).json()
    assert data["city"] == {"key": "hanoi", "name": "Hanoi"}
    assert data["last_obs"] == (TODAY - pd.Timedelta(days=1)).isoformat()
    days = {d["date"][:10]: d for d in data["days"]}
    tomorrow = days[(TODAY + pd.Timedelta(days=1)).strftime("%Y-%m-%d")]
    assert tomorrow["horizon"] == 1 and tomorrow["ecmwf_ifs_temp"] == pytest.approx(21.0)
    assert tomorrow["nwp_mean_temp"] == pytest.approx(21.0)
    assert tomorrow["blend_lo80"] < tomorrow["blend_temp"] < tomorrow["blend_hi80"]
    assert 0 <= tomorrow["blend_rain"] <= 1 and tomorrow["ml_temp"] == pytest.approx(19.6)
    today = days[TODAY.strftime("%Y-%m-%d")]
    assert today["horizon"] == 0 and today["ml_temp"] == pytest.approx(21.4) and today["blend_temp"] is None
    assert len(data["history"]) == api.HISTORY_DAYS


def test_forecast_errors(client, monkeypatch):
    assert client.get("/api/forecast", params={"city": "paris"}).status_code == 404
    monkeypatch.setattr(na, "fetch_live_forecasts", _broken)
    resp = client.get("/api/forecast", params={"city": "danang"})
    assert resp.status_code == 502 and "mô hình" in resp.json()["detail"]
    monkeypatch.setattr(fc, "live_forecast", _broken)
    assert client.get("/api/forecast", params={"city": "dalat"}).status_code == 502


@pytest.mark.parametrize("task", ["temp", "rain"])
def test_model_check_returns_every_model_and_its_diagnostics(client, task):
    data = client.get("/api/model-check", params={"city": "hanoi", "task": task}).json()
    assert data["city"]["key"] == "hanoi" and data["task"] == task and data["horizon"] == 1
    assert {r["model"] for r in data["summary"]} == {"persistence", "climatology", "linear", "lightgbm"}
    assert data["run"]["end"] < data["holdout_start"]
    diag = data["diagnostics"]
    assert {s["season"] for s in diag["by_season"]} <= {"rainy", "dry"} and diag["by_month"]
    if task == "rain":
        assert len(diag["reliability"]) == 10 and 0 <= diag["ece"] <= 1
        assert [r["ratio"] for r in diag["cost_loss"]] == pytest.approx(list(DEFAULT_COST_LOSS_RATIOS))
    else:
        assert "reliability" not in diag


def test_model_check_for_a_baseline_and_invalid_requests(client):
    data = client.get("/api/model-check", params={"city": "hanoi", "model": "persistence"}).json()
    assert data["model"] == "persistence" and data["importance"] is None
    assert client.get("/api/model-check", params={"city": "hanoi", "model": "xgboost"}).status_code == 400
    assert client.get("/api/model-check", params={"city": "paris"}).status_code == 404
    assert client.get("/api/model-check", params={"city": "hanoi", "task": "wind"}).status_code == 422


def test_model_check_reports_walk_forward_failures(client, monkeypatch):
    monkeypatch.setattr(api, "run_all", _broken)
    assert client.get("/api/model-check", params={"city": "hanoi"}).status_code == 502


def test_clean_turns_missing_values_into_null():
    assert api._clean({"a": pd.NaT, "b": float("nan"), "c": [pd.Timestamp("2026-01-02")], "d": "x"}) == {
        "a": None,
        "b": None,
        "c": ["2026-01-02T00:00:00"],
        "d": "x",
    }


def test_cache_reuses_results_until_they_expire(monkeypatch):
    api.clear_cache()
    calls = []
    clock = [100.0]
    monkeypatch.setattr(api.time, "monotonic", lambda: clock[0])

    def compute(value):
        calls.append(value)
        return value

    first = api.cached(("k",), 10, lambda: compute("a"))
    again = api.cached(("k",), 10, lambda: compute("b"))
    clock[0] += 11
    expired = api.cached(("k",), 10, lambda: compute("c"))
    assert (first, again, expired) == ("a", "a", "c")
    assert calls == ["a", "c"]


def test_cache_drops_expired_entries_and_their_locks(monkeypatch):
    api.clear_cache()
    clock = [100.0]
    monkeypatch.setattr(api.time, "monotonic", lambda: clock[0])
    for q in ("hue", "hanoi", "tokyo"):
        api.cached(("search", q), 10, lambda q=q: q)
    clock[0] += 11
    api.cached(("search", "paris"), 10, lambda: "paris")
    assert list(api._cache) == [("search", "paris")] and list(api._locks) == [("search", "paris")]


def test_cache_keeps_an_expired_entry_while_it_is_being_recomputed(monkeypatch):
    api.clear_cache()
    clock = [100.0]
    monkeypatch.setattr(api.time, "monotonic", lambda: clock[0])
    api.cached(("busy",), 10, lambda: "old")
    clock[0] += 11
    with api._locks[("busy",)]:
        api._evict_expired()
    assert ("busy",) in api._cache and ("busy",) in api._locks


@pytest.mark.parametrize(
    ("path", "script"),
    [("/", "/static/js/forecast.js"), ("/benchmark", "/static/js/benchmark.js"), ("/model", "/static/js/model.js")],
)
def test_pages_and_their_assets_are_served(client, path, script):
    page = client.get(path)
    assert page.status_code == 200 and "text/html" in page.headers["content-type"]
    assert script in page.text and "/static/css/app.css" in page.text
    assert client.get(script).status_code == 200
    assert client.get("/static/js/common.js").status_code == 200


def test_sources_list_every_registered_foundation_model(client, monkeypatch):
    monkeypatch.setattr(foundation, "FOUNDATION_MODELS", {"chronos": "a", "timesfm": "b", "moirai": "c"})
    sources = {s["key"]: s for s in api._sources()}
    assert sources["chronos"]["name"] == "Chronos-Bolt" and sources["chronos"]["kind"] == "foundation"
    assert sources["timesfm"]["name"] == "TimesFM 2.5"
    assert sources["moirai"] == {"key": "moirai", "name": "moirai", "kind": "foundation"}  # no display name yet
