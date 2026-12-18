"""Offline tests for GHCN-Daily station loader and ERA5 verification (`meteo.stations`)."""

from __future__ import annotations

import gzip

import numpy as np
import pandas as pd
import pytest
import requests

import meteo.stations as st
from tests.helpers import synthetic_weather


class _FakeResponse:
    def __init__(self, content: bytes = b"", status_code: int = 200) -> None:
        self.content = content
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}", response=self)


def _ghcn_csv_bytes(*rows: str, gzipped: bool = True) -> bytes:
    raw = "\n".join(rows).encode("utf-8")
    return gzip.compress(raw) if gzipped else raw


def test_parse_ghcn_csv_converts_tenths_and_drops_qflagged():
    raw = _ghcn_csv_bytes(
        "VMM00048820,20240101,TAVG,215,H,,S,",
        "VMM00048820,20240101,PRCP,125,,,S,",
        "VMM00048820,20240102,TAVG,230,,G,S,",  # flagged -> must be dropped
        "VMM00048820,20240102,TMAX,280,,,S,",  # unused element -> ignored
        "VMM00048820,20240103,TAVG,190,,,S,",
    )
    df = st.parse_ghcn_csv(raw)
    assert list(df.columns) == ["temp", "precip"]
    assert df.index.tz is not None and str(df.index.tz) == "UTC"
    assert df.index.name == "time"
    assert len(df) == 2
    assert df.loc[pd.Timestamp("2024-01-01", tz="UTC"), "temp"] == pytest.approx(21.5)
    assert df.loc[pd.Timestamp("2024-01-01", tz="UTC"), "precip"] == pytest.approx(12.5)
    assert pd.isna(df.loc[pd.Timestamp("2024-01-03", tz="UTC"), "precip"])


def test_parse_ghcn_csv_handles_plain_empty_and_missing_elements():
    empty = st.parse_ghcn_csv(b"")
    assert empty.empty and list(empty.columns) == ["temp", "precip"]

    only_tmax = st.parse_ghcn_csv(_ghcn_csv_bytes("VMM00048820,20240101,TMAX,250,,,S,", gzipped=False))
    assert only_tmax.empty

    plain = st.parse_ghcn_csv(_ghcn_csv_bytes("VMM00048820,20240101,PRCP,0,,,S,", gzipped=False))
    assert plain.loc[pd.Timestamp("2024-01-01", tz="UTC"), "precip"] == pytest.approx(0.0)
    assert pd.isna(plain.loc[pd.Timestamp("2024-01-01", tz="UTC"), "temp"])

    bad_rows = st.parse_ghcn_csv(_ghcn_csv_bytes("VMM00048820,bad_date,TAVG,200,,,S,", gzipped=False))
    assert bad_rows.empty


def test_fetch_station_retries_and_raises(monkeypatch):
    payload = _ghcn_csv_bytes("VMM00048820,20240101,TAVG,200,,,S,")
    calls = []
    sleeps = []

    def fake_get(url, timeout):
        calls.append(url)
        if len(calls) == 1:
            raise requests.ConnectionError("transient")
        if len(calls) == 2:
            return _FakeResponse(status_code=503)
        return _FakeResponse(content=payload, status_code=200)

    monkeypatch.setattr(st.requests, "get", fake_get)
    df = st.fetch_station("VMM00048820", max_retries=3, backoff=1.0, sleep=sleeps.append)
    assert len(calls) == 3
    assert calls[0] == f"{st.GHCN_BASE_URL}/VMM00048820.csv.gz"
    assert sleeps == [1.0, 2.0]
    assert df.iloc[0]["temp"] == pytest.approx(20.0)


def test_fetch_station_raises_on_404_and_exhausted_retries(monkeypatch):
    monkeypatch.setattr(st.requests, "get", lambda url, timeout: _FakeResponse(status_code=404))
    with pytest.raises(requests.HTTPError):
        st.fetch_station("MISSING")

    monkeypatch.setattr(st.requests, "get", lambda url, timeout: (_ for _ in ()).throw(requests.Timeout("slow")))
    with pytest.raises(requests.Timeout):
        st.fetch_station("SLOW", max_retries=1, sleep=lambda _: None)

    monkeypatch.setattr(st.requests, "get", lambda url, timeout: _FakeResponse(status_code=500))
    with pytest.raises(requests.HTTPError):
        st.fetch_station("ERR500", max_retries=1, sleep=lambda _: None)


def test_load_station_caches_parquet_and_refreshes(monkeypatch, tmp_path):
    monkeypatch.setattr(st, "DATA_DIR", tmp_path)
    fetches = []

    def fake_fetch(station_id):
        fetches.append(station_id)
        idx = pd.DatetimeIndex(["2024-01-01"], tz="UTC", name="time")
        return pd.DataFrame({"temp": [20.0 + len(fetches)], "precip": [0.0]}, index=idx)

    monkeypatch.setattr(st, "fetch_station", fake_fetch)
    first = st.load_station("VMM00048820")
    second = st.load_station("VMM00048820")
    assert len(fetches) == 1
    pd.testing.assert_frame_equal(first, second)

    refreshed = st.load_station("VMM00048820", force_refresh=True)
    assert len(fetches) == 2
    assert refreshed.iloc[0]["temp"] == pytest.approx(22.0)


def test_compare_era5_station_computes_overall_and_seasonal():
    era5 = synthetic_weather(n=400, freq="D")
    era5.index = pd.date_range("2024-01-01", periods=400, freq="D", tz="UTC", name="time")
    station = pd.DataFrame({"temp": era5["temp"] - 1.5, "precip": era5["precip"]}, index=era5.index)

    overall, seasonal = st.compare_era5_station(era5, station, city="hanoi", holdout_start="2025-01-01")
    assert overall["end"] == "2024-12-31"
    assert overall["n"] == 366
    assert overall["bias"] == pytest.approx(1.5)
    assert overall["mae"] == pytest.approx(1.5)
    assert overall["rmse"] == pytest.approx(1.5)
    assert overall["corr"] == pytest.approx(1.0)
    assert set(seasonal.index) == {"dry", "rainy"}
    assert seasonal["n"].sum() == 366

    overall_no_city, empty_season = st.compare_era5_station(era5, station)
    assert empty_season.empty
    assert overall_no_city["n"] == 400


def test_compare_era5_station_raises_on_empty_overlap():
    era5 = synthetic_weather(n=10, freq="D")
    station = pd.DataFrame(
        {"temp": [20.0], "precip": [0.0]},
        index=pd.DatetimeIndex(["2030-01-01"], tz="UTC", name="time"),
    )
    with pytest.raises(ValueError, match="No overlapping"):
        st.compare_era5_station(era5, station)


def test_rescore_blend_against_station_and_compare_rankings():
    idx = pd.date_range("2024-01-01", periods=20, freq="D", tz="UTC", name="time")
    obs_era5 = np.linspace(20.0, 25.0, len(idx))
    obs_station = obs_era5 - 1.2
    preds = pd.DataFrame(
        {
            "obs_temp": obs_era5,
            "obs_rain": [0] * len(idx),
            "nwp_mean_temp": obs_era5 + 0.5,
            "nwp_mean_sigma": [1.0] * len(idx),
            "nwp_mean_rain": [0.2] * len(idx),
            "blend_temp": obs_era5 + 0.1,
            "blend_sigma": [0.8] * len(idx),
            "blend_rain": [0.1] * len(idx),
            "climatology_temp": [22.0] * len(idx),
            "climatology_sigma": [2.0] * len(idx),
            "climatology_rain": [0.2] * len(idx),
        },
        index=idx,
    )
    station = pd.DataFrame({"temp": obs_station, "precip": [0.0] * len(idx)}, index=idx)

    era5_scores = st.rank_temperature_scores(preds, ["nwp_mean", "blend"])

    preds_copy = preds.copy()
    st_scores = st.rescore_blend_against_station(preds, station, ["nwp_mean", "blend"])
    pd.testing.assert_frame_equal(preds, preds_copy)
    assert list(st_scores["rank"]) == [1, 2]

    cmp = st.compare_rankings(era5_scores, st_scores)
    assert set(cmp.columns) >= {
        "mae_era5",
        "mae_station",
        "crps_skill_era5",
        "crps_skill_station",
        "rank_era5",
        "rank_station",
        "rank_diff",
    }
    assert cmp.loc["blend", "mae_station"] > cmp.loc["blend", "mae_era5"]

    no_overlap = pd.DataFrame(
        {"temp": [20.0], "precip": [0.0]},
        index=pd.DatetimeIndex(["2030-01-01"], tz="UTC", name="time"),
    )
    with pytest.raises(ValueError, match="No overlapping"):
        st.rescore_blend_against_station(preds, no_overlap, ["nwp_mean", "blend"])


def test_rescore_ranks_by_crps_skill_across_different_periods():
    idx = pd.date_range("2024-01-01", periods=20, freq="D", tz="UTC", name="time")
    obs = np.full(len(idx), 20.0)
    # First 10 days are "hard" (nwp_mean off by 2.0, blend off by 1.0 -> positive skill);
    # last 10 days are "easy" (nwp_mean off by 0.6, short_model off by 0.7 -> lower raw CRPS
    # than blend's 20-day average, but negative skill vs nwp_mean on its own 10 days).
    nwp_err = np.array([2.0] * 10 + [0.6] * 10)
    blend_err = np.array([1.0] * 10 + [0.5] * 10)
    short_temp = np.array([np.nan] * 10 + list(obs[10:] + 0.7))
    short_sigma = np.array([np.nan] * 10 + [0.01] * 10)
    preds = pd.DataFrame(
        {
            "obs_temp": obs,
            "obs_rain": [0] * len(idx),
            "nwp_mean_temp": obs + nwp_err,
            "nwp_mean_sigma": [0.01] * len(idx),
            "nwp_mean_rain": [0.2] * len(idx),
            "blend_temp": obs + blend_err,
            "blend_sigma": [0.01] * len(idx),
            "blend_rain": [0.2] * len(idx),
            "short_model_temp": short_temp,
            "short_model_sigma": short_sigma,
            "short_model_rain": [np.nan] * 10 + [0.2] * 10,
            "climatology_temp": obs + 3.0,
            "climatology_sigma": [0.01] * len(idx),
            "climatology_rain": [0.2] * len(idx),
        },
        index=idx,
    )
    station = pd.DataFrame({"temp": obs, "precip": [0.0] * len(idx)}, index=idx)

    ranked = st.rescore_blend_against_station(preds, station, ["nwp_mean", "blend", "short_model"])
    assert ranked.loc["short_model", "crps"] < ranked.loc["blend", "crps"]
    assert ranked.loc["blend", "crps_skill"] > 0
    assert ranked.loc["short_model", "crps_skill"] < 0
    assert ranked.loc["blend", "rank"] == 1
    assert ranked.loc["nwp_mean", "rank"] == 2
    assert ranked.loc["short_model", "rank"] == 3
