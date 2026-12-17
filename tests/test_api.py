"""Offline tests for the web API (FastAPI TestClient; Open-Meteo and training are mocked or synthetic)."""

from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import meteo.api as api
import meteo.forecast as fc
import meteo.nwp as nwp_mod
import meteo.pipeline as pipeline
from meteo.locations import Location
from tests.helpers import synthetic_weather
from tests.test_forecast_page import SKILL, _fake_details, _fake_nwp, _fake_result

HUE = {"lat": 16.4619, "lon": 107.59546, "name": "Huế", "detail": "Việt Nam", "tz": "Asia/Bangkok"}


@pytest.fixture
def client(monkeypatch):
    api.clear_cache()
    cfg = pipeline.load_config()
    cfg["holdout_start"] = "2022-06-01"
    cfg["walk_forward"]["train_min"]["1d"] = 60
    cfg["walk_forward"]["test_size"]["1d"] = 20
    monkeypatch.setattr(api, "load_config", lambda *a, **k: cfg)
    monkeypatch.setattr(pipeline, "load_weather", lambda *a, **k: synthetic_weather(n=200))
    monkeypatch.setattr(nwp_mod, "fetch_nwp_details", lambda lat, lon: _fake_details())
    monkeypatch.setattr(nwp_mod, "fetch_air_quality", lambda lat, lon: pd.Series({"us_aqi": 56, "pm2_5": 6.1}))
    monkeypatch.setattr(fc, "live_forecast", lambda city, cfg: _fake_result())
    monkeypatch.setattr(fc, "local_skill", lambda city, cfg: SKILL)
    monkeypatch.setattr(fc, "fetch_nwp_forecast", lambda lat, lon: _fake_nwp())
    return TestClient(api.app)


def _broken(*args, **kwargs):
    raise ConnectionError("offline")


def test_presets_are_the_config_cities_with_their_keys(client):
    places = client.get("/api/places/presets").json()
    assert [p["key"] for p in places] == ["hanoi", "danang", "hcmc", "dalat"]
    assert places[0]["name"] == "Hanoi" and places[0]["lat"] == pytest.approx(21.0285)


def test_search_returns_places_and_reports_upstream_errors(client, monkeypatch):
    monkeypatch.setattr(api, "search_locations", lambda q: [Location("Huế", 16.46, 107.6, "Việt Nam", "Asia/Bangkok")])
    found = client.get("/api/places/search", params={"q": "Huế"}).json()
    assert found == [
        {
            "name": "Huế",
            "detail": "Việt Nam",
            "label": "Huế, Việt Nam",
            "lat": 16.46,
            "lon": 107.6,
            "timezone": "Asia/Bangkok",
        }
    ]
    monkeypatch.setattr(api, "search_locations", _broken)
    resp = client.get("/api/places/search", params={"q": "Tokyo"})
    assert resp.status_code == 502 and "địa điểm" in resp.json()["detail"]
    assert client.get("/api/places/search", params={"q": ""}).status_code == 422


def test_weather_returns_now_48_hours_and_7_days_with_labels(client):
    data = client.get("/api/weather", params={"lat": 16.46, "lon": 107.6}).json()
    now = data["current"]
    assert now["time"] == "2026-12-14T15:45:00" and now["text"] == "Mưa phùn" and now["wind_dir_text"] == "Đông"
    assert now["uv_text"] == "Thấp"
    assert len(data["hourly"]) == 48 and data["hourly"][0]["time"] == "2026-12-14T15:00:00"
    assert {"icon", "text", "precipitation_probability"} <= set(data["hourly"][0])
    assert len(data["daily"]) == 7 and data["daily"][4]["text"] == "Dông"
    assert data["daily"][0]["sunrise"] == "2026-12-14T06:09:00"
    assert data["air"] == {"us_aqi": 56, "pm2_5": 6.1, "level": "Trung bình", "color": "#ffff00"}
    assert data["timezone"] == "Asia/Ho_Chi_Minh"


def test_weather_in_polar_night_returns_null_sunrise_and_sunset(client, monkeypatch):
    def polar():
        details = _fake_details()
        details.daily["sunrise"] = pd.NaT
        details.daily["sunset"] = pd.NaT
        return details

    monkeypatch.setattr(nwp_mod, "fetch_nwp_details", lambda lat, lon: polar())
    resp = client.get("/api/weather", params={"lat": 78.2, "lon": 15.6})
    assert resp.status_code == 200
    assert resp.json()["daily"][0]["sunrise"] is None and resp.json()["daily"][0]["sunset"] is None


def test_clean_turns_missing_values_into_null():
    assert api._clean({"a": pd.NaT, "b": float("nan"), "c": [pd.Timestamp("2026-01-02")], "d": "x"}) == {
        "a": None,
        "b": None,
        "c": ["2026-01-02T00:00:00"],
        "d": "x",
    }


@pytest.mark.parametrize("missing", [None, float("nan")])
def test_weather_without_wind_direction_or_uv_index(client, monkeypatch, missing):
    def gaps():
        details = _fake_details()
        details.current["wind_direction_10m"] = missing
        details.current["uv_index"] = missing
        return details

    monkeypatch.setattr(nwp_mod, "fetch_nwp_details", lambda lat, lon: gaps())
    resp = client.get("/api/weather", params={"lat": 10, "lon": 20})
    assert resp.status_code == 200
    now = resp.json()["current"]
    assert now["wind_dir_text"] is None and now["uv_text"] is None
    assert now["wind_direction_10m"] is None and now["uv_index"] is None


def test_weather_without_air_quality_and_when_nwp_fails(client, monkeypatch):
    monkeypatch.setattr(nwp_mod, "fetch_air_quality", _broken)
    assert client.get("/api/weather", params={"lat": 1, "lon": 2}).json()["air"] is None
    monkeypatch.setattr(nwp_mod, "fetch_nwp_details", _broken)
    resp = client.get("/api/weather", params={"lat": 3, "lon": 4})
    assert resp.status_code == 502
    assert client.get("/api/weather", params={"lat": 91, "lon": 0}).status_code == 422


def test_ml_forecast_returns_days_history_and_inputs(client):
    data = client.get("/api/ml/forecast", params=HUE).json()
    assert data["place"]["key"] == Location("Huế", 16.4619, 107.59546).key
    assert data["model"] == "lightgbm" and data["rain_threshold_mm"] == 1.0
    assert [d["horizon"] for d in data["days"]] == [1, 2, 3]
    first = data["days"][0]
    assert first["temp"] == 21.4 and first["rain_prob"] == 0.8 and first["text"] == "Có mưa"
    assert first["nwp_temp"] == 20.1 and first["nwp_precip"] == 1.0
    assert len(data["history"]) == 14 and {"date", "temp", "precip"} == set(data["history"][0])
    assert data["latest_obs"]["date"] == data["history"][-1]["date"]
    assert data["input_bias"] is None


def test_ml_forecast_without_the_nwp_comparison_and_on_failure(client, monkeypatch):
    monkeypatch.setattr(fc, "fetch_nwp_forecast", _broken)
    data = client.get("/api/ml/forecast", params=HUE).json()
    assert "nwp_temp" not in data["days"][0]
    api.clear_cache()
    monkeypatch.setattr(fc, "live_forecast", _broken)
    assert client.get("/api/ml/forecast", params=HUE).status_code == 502


def test_ml_skill_gives_a_verdict_and_every_horizon(client, monkeypatch):
    data = client.get("/api/ml/skill", params=HUE).json()
    assert data["level"] == "good" and data["text"] == fc.TRUST_TEXT["good"]
    assert [r["horizon"] for r in data["by_horizon"]] == [1, 2, 3]
    assert data["by_horizon"][2]["temp_mae"] == 2.0 and data["by_horizon"][0]["rain_vs_clim"] == 0.3
    api.clear_cache()
    monkeypatch.setattr(fc, "local_skill", _broken)
    assert client.get("/api/ml/skill", params=HUE).status_code == 503


@pytest.mark.parametrize("task", ["temp", "rain"])
def test_model_check_returns_every_model_on_the_design_period(client, task):
    params = {**HUE, "lat": 21.0285, "lon": 105.8542, "name": "Hanoi", "task": task}
    data = client.get("/api/model-check", params=params).json()
    assert [r["model"] for r in data["summary"]] == ["persistence", "climatology", "linear", "lightgbm"]
    assert data["model"] not in ("persistence", "climatology")
    assert data["primary_error"] == ("mae" if task == "temp" else "brier")
    assert max(data["predictions"]["time"]) < "2022-06-01", "only the Design period"
    assert len(data["predictions"]["time"]) == data["run"]["n_predictions"] == len(data["predictions"]["y_true"])
    assert ("proba" in data["predictions"]) == (task == "rain")
    assert {"model", "fold", "test_start", "error", "skill_vs_clim"} == set(data["folds"][0])
    assert 0 < len(data["importance"]["feature"]) <= 15


def test_model_check_for_a_baseline_and_invalid_requests(client):
    hanoi = {"lat": 21.0285, "lon": 105.8542, "name": "Hanoi"}
    data = client.get("/api/model-check", params={**hanoi, "model": "persistence"}).json()
    assert data["model"] == "persistence" and data["importance"] is None
    assert client.get("/api/model-check", params={**hanoi, "model": "xgboost"}).status_code == 400
    assert client.get("/api/model-check", params={**HUE, "tf": "1h"}).status_code == 400
    assert client.get("/api/model-check", params={**hanoi, "tf": "1w"}).status_code == 422


def test_model_check_reports_walk_forward_failures(client, monkeypatch):
    monkeypatch.setattr(api, "run_all", _broken)
    assert client.get("/api/model-check", params=HUE).status_code == 502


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


@pytest.mark.parametrize(("path", "script"), [("/", "/static/js/forecast.js"), ("/model", "/static/js/model.js")])
def test_pages_and_their_assets_are_served(client, path, script):
    page = client.get(path)
    assert page.status_code == 200 and "text/html" in page.headers["content-type"]
    assert script in page.text and "/static/css/app.css" in page.text
    assert client.get(script).status_code == 200
    assert client.get("/static/js/common.js").status_code == 200
    assert client.get("/static/css/app.css").status_code == 200
