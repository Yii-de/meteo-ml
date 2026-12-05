import pandas as pd
import pytest
import requests

import meteo.data as data_mod
from meteo.contracts import WEATHER_COLUMNS
from meteo.data import (
    _DAILY_VARS,
    count_missing_bars,
    drop_incomplete_periods,
    fetch_weather,
    log_missing,
    missing_report,
    prefetch,
    trim_trailing_missing,
    validate_weather_frame,
    year_chunks,
)
from tests.helpers import synthetic_weather


def test_validate_weather_frame_normalizes_columns_and_utc():
    df = synthetic_weather(n=20)
    shuffled = df[list(reversed(WEATHER_COLUMNS))].copy()
    shuffled.index = shuffled.index.tz_localize(None)
    validated = validate_weather_frame(shuffled)
    assert list(validated.columns) == list(WEATHER_COLUMNS)
    assert str(validated.index.tz) == "UTC"


def test_drop_incomplete_periods_removes_open_trailing_bar():
    df = synthetic_weather(n=5, freq="D")
    # Last bar starts at 2022-01-05 00:00 UTC and closes at 2022-01-06 00:00 UTC.
    now = pd.Timestamp("2022-01-05T12:00:00Z")
    trimmed = drop_incomplete_periods(df, timeframe="1d", now=now)
    assert len(trimmed) == 4
    assert trimmed.index[-1] == pd.Timestamp("2022-01-04T00:00:00Z")


class _FakeResponse:
    def __init__(self, status_code: int = 200, payload: dict | None = None, headers: dict | None = None):
        self.status_code = status_code
        self._payload = payload or {}
        self.headers = headers or {}

    def json(self) -> dict:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


def _daily_payload(start: str, end: str) -> dict:
    days = pd.date_range(start, end, freq="D")
    cols = {api: [float(i) for i in range(len(days))] for api in _DAILY_VARS}
    return {"daily": {"time": [d.strftime("%Y-%m-%d") for d in days], **cols}}


def test_year_chunks_split_on_calendar_years():
    assert year_chunks("2016-06-15", "2018-02-01") == [
        ("2016-06-15", "2016-12-31"),
        ("2017-01-01", "2017-12-31"),
        ("2018-01-01", "2018-02-01"),
    ]
    assert year_chunks("2020-03-01", "2020-03-01") == [("2020-03-01", "2020-03-01")]
    with pytest.raises(ValueError):
        year_chunks("2021-01-02", "2021-01-01")


def test_fetch_weather_downloads_one_request_per_year(monkeypatch):
    calls = []

    def fake_get(url, params, timeout):
        calls.append((params["start_date"], params["end_date"]))
        return _FakeResponse(payload=_daily_payload(params["start_date"], params["end_date"]))

    monkeypatch.setattr(data_mod.requests, "get", fake_get)
    df = fetch_weather(0.0, 0.0, timeframe="1d", since="2019-12-30", end_date="2021-01-02")

    assert calls == [("2019-12-30", "2019-12-31"), ("2020-01-01", "2020-12-31"), ("2021-01-01", "2021-01-02")]
    assert list(df.columns) == list(WEATHER_COLUMNS)
    assert df.index.is_monotonic_increasing and df.index.is_unique
    assert len(df) == 2 + 366 + 2
    assert df.index[0] == pd.Timestamp("2019-12-30T00:00:00Z")


def test_fetch_weather_retries_rate_limit_and_network_errors(monkeypatch):
    responses = [
        _FakeResponse(429, headers={"Retry-After": "5"}),
        requests.ConnectionError("boom"),
        _FakeResponse(payload=_daily_payload("2020-01-01", "2020-01-10")),
    ]
    waits = []

    def fake_get(url, params, timeout):
        r = responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(data_mod.requests, "get", fake_get)
    monkeypatch.setattr(data_mod.time, "sleep", waits.append)
    df = fetch_weather(0.0, 0.0, timeframe="1d", since="2020-01-01", end_date="2020-01-10", backoff=2.0)

    assert len(df) == 10
    assert waits == [5.0, 2.0]  # Retry-After honoured, then exponential backoff (2**1)


def test_fetch_weather_gives_up_after_max_retries(monkeypatch):
    monkeypatch.setattr(data_mod.requests, "get", lambda url, params, timeout: _FakeResponse(503))
    monkeypatch.setattr(data_mod.time, "sleep", lambda s: None)
    with pytest.raises(requests.HTTPError):
        fetch_weather(0.0, 0.0, timeframe="1d", since="2020-01-01", end_date="2020-01-10", max_retries=2)


def test_fetch_weather_does_not_retry_client_errors(monkeypatch):
    calls = []

    def fake_get(url, params, timeout):
        calls.append(1)
        return _FakeResponse(400)

    monkeypatch.setattr(data_mod.requests, "get", fake_get)
    with pytest.raises(requests.HTTPError):
        fetch_weather(0.0, 0.0, timeframe="1d", since="2020-01-01", end_date="2020-01-10")
    assert len(calls) == 1


def test_missing_report_counts_nan_and_longest_run():
    df = synthetic_weather(n=10)
    df.iloc[[2, 3, 4, 7], df.columns.get_loc("pressure")] = float("nan")
    df.iloc[0, df.columns.get_loc("precip")] = float("nan")
    report = missing_report(df)

    assert report.loc["pressure", "n_missing"] == 4
    assert report.loc["pressure", "max_consecutive"] == 3
    assert report.loc["pressure", "pct_missing"] == pytest.approx(0.4)
    assert report.loc["precip", "max_consecutive"] == 1
    assert report.loc["temp", "n_missing"] == 0


def test_count_missing_bars_detects_index_gaps():
    df = synthetic_weather(n=48, freq="h")
    assert count_missing_bars(df, "1h") == 0
    assert count_missing_bars(df.drop(df.index[[5, 6, 20]]), "1h") == 3


def test_log_missing_warns_per_city_without_filling(caplog):
    df = synthetic_weather(n=10)
    df.iloc[1, df.columns.get_loc("humidity")] = float("nan")
    with caplog.at_level("WARNING", logger="meteo.data"):
        log_missing(df.drop(df.index[5]), "hanoi", "1d")

    assert "hanoi/1d: 1 bars absent" in caplog.text
    assert "'humidity' has 1 NaN" in caplog.text
    assert df["humidity"].isna().sum() == 1


def test_prefetch_caches_every_city_and_timeframe(monkeypatch, tmp_path):
    calls = []

    def fake_fetch(lat, lon, timeframe, since, model):
        calls.append((lat, timeframe))
        return synthetic_weather(n=5, freq="D" if timeframe == "1d" else "h")

    monkeypatch.setattr(data_mod, "DATA_DIR", tmp_path)
    monkeypatch.setattr(data_mod, "fetch_weather", fake_fetch)
    cfg = {
        "since": "2020-01-01",
        "timeframes": ["1d", "1h"],
        "cities": {"a": {"lat": 1, "lon": 1}, "b": {"lat": 2, "lon": 2}},
    }

    counts = prefetch(cfg)
    assert counts == {("a", "1d"): 5, ("a", "1h"): 5, ("b", "1d"): 5, ("b", "1h"): 5}
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "openmeteo_a_1d_era5_seamless.parquet",
        "openmeteo_a_1h_era5_seamless.parquet",
        "openmeteo_b_1d_era5_seamless.parquet",
        "openmeteo_b_1h_era5_seamless.parquet",
    ]

    prefetch(cfg, cities=["a"], timeframes=["1d"])  # cached: no new download
    assert len(calls) == 4


def test_fetch_weather_pins_reanalysis_model(monkeypatch):
    seen = []

    def fake_get(url, params, timeout):
        seen.append(params.get("models"))
        return _FakeResponse(payload=_daily_payload(params["start_date"], params["end_date"]))

    monkeypatch.setattr(data_mod.requests, "get", fake_get)
    fetch_weather(0.0, 0.0, timeframe="1d", since="2020-01-01", end_date="2020-01-05")
    fetch_weather(0.0, 0.0, timeframe="1d", since="2020-01-01", end_date="2020-01-05", model=None)
    assert seen == ["era5_seamless", None]


def test_fetch_weather_drops_trailing_bars_not_yet_published(monkeypatch):
    def fake_get(url, params, timeout):
        payload = _daily_payload(params["start_date"], params["end_date"])
        for col in _DAILY_VARS:
            payload["daily"][col][-3:] = [None] * 3  # ERA5 publication delay
        return _FakeResponse(payload=payload)

    monkeypatch.setattr(data_mod.requests, "get", fake_get)
    df = fetch_weather(0.0, 0.0, timeframe="1d", since="2020-01-01", end_date="2020-01-10")
    assert df.index[-1] == pd.Timestamp("2020-01-07T00:00:00Z")
    assert not df.isna().any().any()


def test_trim_trailing_missing_keeps_interior_gaps():
    df = synthetic_weather(n=6)
    df.iloc[2, 0] = float("nan")  # interior gap: kept for QC to handle
    df.iloc[5, 3] = float("nan")  # partially published last bar: dropped
    out = trim_trailing_missing(df)
    assert len(out) == 5
    assert out.iloc[2].isna().any()
    assert trim_trailing_missing(df.iloc[:0]).empty
