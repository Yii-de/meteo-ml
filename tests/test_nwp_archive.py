"""Offline tests for meteo.nwp_archive (the Previous Runs API is mocked)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import meteo.nwp_archive as na


def _hourly(start: str, days: int, lead_days=(1, 2)) -> pd.DataFrame:
    idx = pd.date_range(start, periods=24 * days, freq="h", tz="UTC", name="time")
    data = {}
    for n in lead_days:
        data[f"temperature_2m_previous_day{n}"] = 20.0 + n + np.arange(len(idx)) % 24 / 23
        data[f"precipitation_previous_day{n}"] = 0.5 * n
    return pd.DataFrame(data, index=idx)


def test_daily_from_hourly_means_temperature_and_sums_precipitation():
    daily = na.daily_from_hourly(_hourly("2024-01-01", 2), lead_days=(1, 2))
    assert list(daily.columns) == ["temp_d1", "precip_d1", "temp_d2", "precip_d2"]
    assert daily.index.tz is not None and daily.index.name == "time"
    assert daily.loc["2024-01-01", "temp_d1"] == pytest.approx(21.5)
    assert daily.loc["2024-01-02", "precip_d2"] == pytest.approx(24.0)


def test_daily_from_hourly_drops_days_with_missing_hours_and_absent_leads():
    hourly = _hourly("2024-01-01", 2, lead_days=(1,))
    hourly.iloc[30, 0] = np.nan  # one missing hour on Jan 2
    daily = na.daily_from_hourly(hourly, lead_days=(1, 3))
    assert daily["temp_d1"].notna().tolist() == [True, False]
    assert daily["precip_d1"].notna().all()
    assert daily["temp_d3"].isna().all() and daily["precip_d3"].isna().all()


def _fake_api(calls):
    def get(params, timeout, url):
        calls.append(params)
        assert url == na.PREVIOUS_RUNS_URL and params["timezone"] == "UTC"
        assert params["models"] == "ecmwf_ifs025"
        start, end = pd.Timestamp(params["start_date"]), pd.Timestamp(params["end_date"])
        frame = _hourly(str(start.date()), (end - start).days + 1, lead_days=(1, 2))
        frame.index = frame.index.strftime("%Y-%m-%dT%H:%M")
        if str(start.date()) == "2024-01-01":
            frame.iloc[:24] = None  # the archive starts on the second day
        return {"hourly": {"time": list(frame.index), **{c: frame[c].tolist() for c in frame}}}

    return get


def test_fetch_splits_long_ranges_into_chunks(monkeypatch):
    calls = []
    monkeypatch.setattr(na, "_get_json_with_retry", _fake_api(calls))
    monkeypatch.setattr(na, "CHUNK_DAYS", 3)
    daily = na.fetch_nwp_runs(21.0, 105.8, "ecmwf_ifs", "2024-01-01", "2024-01-07", lead_days=(1, 2))
    assert [(c["start_date"], c["end_date"]) for c in calls] == [
        ("2024-01-01", "2024-01-03"),
        ("2024-01-04", "2024-01-06"),
        ("2024-01-07", "2024-01-07"),
    ]
    assert calls[0]["hourly"] == (
        "temperature_2m_previous_day1,precipitation_previous_day1,"
        "temperature_2m_previous_day2,precipitation_previous_day2"
    )
    assert len(daily) == 7 and daily.index.is_monotonic_increasing


def test_load_caches_and_drops_days_before_the_archive_starts(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(na, "_get_json_with_retry", _fake_api(calls))
    monkeypatch.setattr(na, "DATA_DIR", tmp_path)
    cfg = {"cities": {"hanoi": {"lat": 21.0, "lon": 105.8}}}
    first = na.load_nwp_runs("hanoi", "ecmwf_ifs", cfg, start="2024-01-01", end="2024-01-05")
    assert first.index[0] == pd.Timestamp("2024-01-02", tz="UTC") and len(first) == 4
    assert (tmp_path / "nwp_hanoi_ecmwf_ifs.parquet").exists()
    n = len(calls)
    again = na.load_nwp_runs("hanoi", "ecmwf_ifs", cfg, start="2024-01-01", end="2024-01-05")
    assert len(calls) == n
    pd.testing.assert_frame_equal(again, first, check_freq=False)


def test_load_with_no_forecast_at_all(monkeypatch, tmp_path):
    def empty(params, timeout, url):
        idx = pd.date_range(params["start_date"], periods=24, freq="h").strftime("%Y-%m-%dT%H:%M")
        return {"hourly": {"time": list(idx)}}

    monkeypatch.setattr(na, "_get_json_with_retry", empty)
    monkeypatch.setattr(na, "DATA_DIR", tmp_path)
    cfg = {"cities": {"hanoi": {"lat": 21.0, "lon": 105.8}}}
    assert na.load_nwp_runs("hanoi", "gfs", cfg, start="2024-01-01", end="2024-01-01").empty


def test_model_registry_names_physics_and_ai_models():
    kinds = {m.kind for m in na.NWP_MODELS.values()}
    assert kinds == {"physics", "ai"}
    assert na.NWP_MODELS["ecmwf_aifs"].openmeteo == "ecmwf_aifs025_single"


def test_live_forecasts_put_the_latest_run_on_target_days_by_lead(monkeypatch):
    seen = {}

    def fake(params, timeout, url):
        seen.update(params, url=url)
        idx = pd.date_range("2026-12-17", periods=24 * 4, freq="h")
        temps = [20.0 + i // 24 for i in range(len(idx))]  # 20 on day 0, 21 on day 1, ...
        return {
            "hourly": {
                "time": list(idx.strftime("%Y-%m-%dT%H:%M")),
                "temperature_2m_ecmwf_ifs025": temps,
                "precipitation_ecmwf_ifs025": [0.5] * len(idx),
                "temperature_2m_gfs_graphcast025": [None] * len(idx),
                "precipitation_gfs_graphcast025": [None] * len(idx),
            }
        }

    monkeypatch.setattr(na, "_get_json_with_retry", fake)
    out = na.fetch_live_forecasts(21.0, 105.8, ["ecmwf_ifs", "graphcast"], lead_days=(1, 2), today="2026-12-17")
    assert seen["url"] == na.FORECAST_URL and seen["models"] == "ecmwf_ifs025,gfs_graphcast025"
    ifs = out["ecmwf_ifs"]
    day1, day2 = pd.Timestamp("2026-12-18", tz="UTC"), pd.Timestamp("2026-12-19", tz="UTC")
    assert ifs.loc[day1, "temp_d1"] == 21.0 and ifs.loc[day2, "temp_d2"] == 22.0
    assert ifs.loc[day1, "precip_d1"] == pytest.approx(12.0)
    assert np.isnan(ifs.loc[day1, "temp_d2"]) and np.isnan(ifs.loc[day2, "temp_d1"])  # one lead per target day
    assert out["graphcast"].isna().all().all()


def test_live_forecast_of_a_single_model_uses_unsuffixed_keys(monkeypatch):
    def fake(params, timeout, url):
        idx = pd.date_range("2026-12-17", periods=48, freq="h")
        return {
            "hourly": {
                "time": list(idx.strftime("%Y-%m-%dT%H:%M")),
                "temperature_2m": [25.0] * 48,
                "precipitation": [0.0] * 48,
            }
        }

    monkeypatch.setattr(na, "_get_json_with_retry", fake)
    out = na.fetch_live_forecasts(21.0, 105.8, ["gfs"], lead_days=(1,), today="2026-12-17")
    assert out["gfs"].iloc[0]["temp_d1"] == 25.0
