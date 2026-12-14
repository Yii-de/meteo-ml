import pandas as pd
import pytest
import requests

import meteo.data as data_mod
from meteo.contracts import WEATHER_COLUMNS
from meteo.data import (
    _DAILY_VARS,
    FORECAST_URL,
    MAX_PAST_DAYS,
    count_missing_bars,
    drop_incomplete_periods,
    fetch_recent_weather,
    fetch_weather,
    load_weather,
    log_missing,
    merge_update,
    missing_report,
    prefetch,
    quality_control,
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


def test_prefetch_caches_every_city_and_timeframe_and_reports_quality(monkeypatch, tmp_path):
    calls = []

    def fake_fetch(lat, lon, timeframe, since, model):
        calls.append((lat, timeframe))
        df = synthetic_weather(n=6, freq="D" if timeframe == "1d" else "h")
        if lat == 2:
            df = df.drop(df.index[2])  # one absent bar for city b
            df.iloc[0, df.columns.get_loc("humidity")] = 140.0
        return df

    monkeypatch.setattr(data_mod, "DATA_DIR", tmp_path)
    monkeypatch.setattr(data_mod, "fetch_weather", fake_fetch)
    cfg = {
        "since": "2020-01-01",
        "timeframes": ["1d", "1h"],
        "cities": {"a": {"lat": 1, "lon": 1}, "b": {"lat": 2, "lon": 2}},
    }

    report = prefetch(cfg).set_index(["city", "timeframe"])
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "openmeteo_a_1d_era5_seamless.parquet",
        "openmeteo_a_1h_era5_seamless.parquet",
        "openmeteo_b_1d_era5_seamless.parquet",
        "openmeteo_b_1h_era5_seamless.parquet",
        "quality_report.csv",
    ]
    assert report.loc[("a", "1d"), "bars"] == 6
    assert report.loc[("a", "1d"), ["bars_inserted", "out_of_range", "remaining_nan"]].sum() == 0
    assert report.loc[("b", "1d"), "bars"] == 6
    assert report.loc[("b", "1d"), "bars_inserted"] == 1
    assert report.loc[("b", "1d"), "out_of_range"] == 1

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


def test_quality_control_is_a_no_op_on_clean_data():
    df = synthetic_weather(n=50)
    clean, report = quality_control(df, "1d")
    pd.testing.assert_frame_equal(clean, df, check_freq=False)
    assert report.to_numpy().sum() == 0
    assert report.attrs["bars_inserted"] == 0


def test_quality_control_regularises_grid_and_removes_impossible_values():
    df = synthetic_weather(n=10)
    df = df.drop(df.index[4])  # absent bar
    df.loc[df.index[1], "humidity"] = 130.0
    df.loc[df.index[2], "precip"] = -2.0
    df.loc[df.index[3], "dew_point"] = df.loc[df.index[3], "temp"] + 0.3
    north = df.index[5]
    df.loc[north, "wind_dir"] = 360.0

    clean, report = quality_control(df, "1d", max_ffill=0)

    assert len(clean) == 10 and report.attrs["bars_inserted"] == 1
    assert clean.iloc[4].isna().all()
    assert pd.isna(clean["humidity"].iloc[1]) and report.loc["humidity", "out_of_range"] == 1
    assert pd.isna(clean["precip"].iloc[2]) and report.loc["precip", "out_of_range"] == 1
    assert clean["dew_point"].iloc[3] == clean["temp"].iloc[3]
    assert report.loc["dew_point", "dew_point_capped"] == 1
    assert clean.loc[north, "wind_dir"] == 0.0


def test_quality_control_fills_only_short_gaps_of_state_variables():
    df = synthetic_weather(n=12, freq="h")
    df.iloc[2:4, df.columns.get_loc("temp")] = float("nan")  # 2-bar gap: filled
    df.iloc[6:11, df.columns.get_loc("pressure")] = float("nan")  # 5-bar gap: only 3 filled
    df.iloc[2, df.columns.get_loc("precip")] = float("nan")  # rain is never filled

    clean, report = quality_control(df, "1h", max_ffill=3)

    assert clean["temp"].iloc[2] == clean["temp"].iloc[3] == df["temp"].iloc[1]
    assert clean["pressure"].iloc[6:9].eq(df["pressure"].iloc[5]).all()
    assert clean["pressure"].iloc[9:11].isna().all()
    assert pd.isna(clean["precip"].iloc[2])
    assert report.loc["temp", "filled"] == 2
    assert report.loc["pressure", "filled"] == 3
    assert report.loc["pressure", "remaining_nan"] == 2


def test_quality_control_is_causal():
    """Corrupting observations after t must not change any cleaned value at <= t."""
    df = synthetic_weather(n=60, freq="h")
    df.iloc[20:22, df.columns.get_loc("temp")] = float("nan")
    t = 30
    tampered = df.copy()
    tampered.iloc[t + 1 :] = float("nan")
    tampered.iloc[t + 5 :, df.columns.get_loc("humidity")] = 500.0

    base, _ = quality_control(df, "1h")
    after, _ = quality_control(tampered, "1h")
    pd.testing.assert_frame_equal(base.iloc[: t + 1], after.iloc[: t + 1], check_freq=False)


def test_merge_update_appends_and_overwrites_overlap():
    cached = synthetic_weather(n=10)
    fresh = synthetic_weather(n=6, seed=1)
    fresh.index = cached.index[7:].append(pd.date_range(cached.index[-1] + pd.Timedelta(days=1), periods=3, tz="UTC"))

    merged = merge_update(cached, fresh)
    assert len(merged) == 13
    pd.testing.assert_frame_equal(merged.iloc[:7], cached.iloc[:7])
    pd.testing.assert_frame_equal(merged.iloc[7:], fresh, check_freq=False)
    assert merge_update(cached, fresh.iloc[:0]) is cached


def test_load_weather_update_downloads_only_recent_days(monkeypatch, tmp_path):
    monkeypatch.setattr(data_mod, "DATA_DIR", tmp_path)
    cfg = {"since": "2022-01-01", "cities": {"a": {"lat": 1, "lon": 1}}}
    cached = synthetic_weather(n=30)  # 2022-01-01 .. 2022-01-30
    cached.to_parquet(data_mod.cache_path("a", "1d"))
    calls = []

    def fake_fetch(lat, lon, timeframe, since, model):
        calls.append(since)
        fresh = synthetic_weather(n=15, seed=3)
        fresh.index = pd.date_range(since, periods=15, freq="D", tz="UTC")
        return fresh

    monkeypatch.setattr(data_mod, "fetch_weather", fake_fetch)
    df = load_weather("a", cfg, timeframe="1d", update=True)

    assert calls == ["2022-01-20"]  # cache end minus UPDATE_OVERLAP_DAYS
    assert df.index[-1] == pd.Timestamp("2022-02-03T00:00:00Z")
    assert len(pd.read_parquet(data_mod.cache_path("a", "1d"))) == 34


def test_quality_control_rejects_out_of_range_wind_direction_instead_of_wrapping():
    df = synthetic_weather(n=4)
    df["wind_dir"] = [-50.0, 720.0, 360.0, 90.0]
    clean, report = quality_control(df, "1d", max_ffill=0)

    assert clean["wind_dir"].iloc[:2].isna().all()
    assert report.loc["wind_dir", "out_of_range"] == 2
    assert clean["wind_dir"].iloc[2:].to_list() == [0.0, 90.0]


def test_quality_control_caps_dew_point_after_forward_fill():
    """A forward-filled dew point must not exceed a lower temperature observed at the same bar."""
    df = synthetic_weather(n=3, freq="h")
    df["temp"] = [25.0, 20.0, 20.0]
    df["dew_point"] = [22.0, float("nan"), 18.0]
    clean, report = quality_control(df, "1h", max_ffill=3)

    assert (clean["dew_point"] <= clean["temp"]).all()
    assert clean["dew_point"].iloc[1] == 20.0
    assert report.loc["dew_point", "filled"] == 1
    assert report.loc["dew_point", "dew_point_capped"] == 1


def test_load_weather_update_with_empty_cache_downloads_full_history(monkeypatch, tmp_path):
    monkeypatch.setattr(data_mod, "DATA_DIR", tmp_path)
    cfg = {"since": "2022-01-01", "cities": {"a": {"lat": 1, "lon": 1}}}
    synthetic_weather(n=5).iloc[:0].to_parquet(data_mod.cache_path("a", "1d"))
    calls = []

    def fake_fetch(lat, lon, timeframe, since, model):
        calls.append(since)
        return synthetic_weather(n=8)

    monkeypatch.setattr(data_mod, "fetch_weather", fake_fetch)
    df = load_weather("a", cfg, timeframe="1d", update=True)

    assert calls == ["2022-01-01"]
    assert len(df) == 8


def test_cache_path_names_unpinned_model_best_match():
    assert data_mod.cache_path("a", "1d", None).name == "openmeteo_a_1d_best_match.parquet"
    assert data_mod.cache_path("a", "1h").name == "openmeteo_a_1h_era5_seamless.parquet"


def test_trim_trailing_missing_returns_empty_when_nothing_is_published():
    df = synthetic_weather(n=3)
    df.iloc[:, 0] = float("nan")
    assert trim_trailing_missing(df).empty


def test_count_missing_bars_on_empty_frame_is_zero():
    assert count_missing_bars(synthetic_weather(n=3).iloc[:0], "1d") == 0


def test_quality_control_rejects_unknown_timeframe_and_tolerates_missing_columns():
    df = synthetic_weather(n=5)
    with pytest.raises(ValueError):
        quality_control(df, "1w")

    partial = df.drop(columns=["radiation", "humidity"])  # QC must not require every column
    clean, report = quality_control(partial, "1d")
    assert list(clean.columns) == list(partial.columns)
    assert report["out_of_range"].sum() == 0


def test_fetch_weather_reraises_network_error_after_last_retry(monkeypatch):
    def always_down(url, params, timeout):
        raise requests.ConnectionError("down")

    monkeypatch.setattr(data_mod.requests, "get", always_down)
    monkeypatch.setattr(data_mod.time, "sleep", lambda s: None)
    with pytest.raises(requests.ConnectionError):
        fetch_weather(0.0, 0.0, timeframe="1d", since="2020-01-01", end_date="2020-01-05", max_retries=1)


def _run_data_cli(monkeypatch, argv: list[str]) -> dict:
    seen = {}

    def fake_prefetch(cfg, cities=None, timeframes=None, refresh=False, update=False):
        seen.update(cities=cities, timeframes=timeframes, refresh=refresh, update=update)
        return pd.DataFrame(
            [
                {
                    "city": "hanoi",
                    "timeframe": "1d",
                    "start": pd.Timestamp("2020-01-01"),
                    "end": pd.Timestamp("2020-01-02"),
                }
            ]
        )

    monkeypatch.setattr(data_mod, "prefetch", fake_prefetch)
    monkeypatch.setattr("sys.argv", ["meteo.data", *argv])
    data_mod.main()
    return seen


def test_data_cli_all_and_city_selection(monkeypatch, capsys):
    assert _run_data_cli(monkeypatch, ["--all", "--update"]) == {
        "cities": None,
        "timeframes": None,
        "refresh": False,
        "update": True,
    }
    seen = _run_data_cli(monkeypatch, ["--city", "hanoi", "dalat", "--tf", "1h", "--refresh"])
    assert seen == {"cities": ["hanoi", "dalat"], "timeframes": ["1h"], "refresh": True, "update": False}
    assert "quality report" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [[], ["--all", "--refresh", "--update"]])
def test_data_cli_rejects_invalid_arguments(monkeypatch, argv):
    with pytest.raises(SystemExit):
        _run_data_cli(monkeypatch, argv)


def test_fetch_recent_weather_uses_forecast_api_and_keeps_only_closed_bars(monkeypatch):
    seen = {}

    def fake_get(url, params, timeout):
        seen.update(url=url, **params)
        return _FakeResponse(payload=_daily_payload("2026-12-07", "2026-12-15"))

    monkeypatch.setattr(data_mod.requests, "get", fake_get)
    now = pd.Timestamp("2026-12-14T08:00:00Z")
    df = fetch_recent_weather(21.0, 105.8, timeframe="1d", past_days=7, now=now)

    assert seen["url"] == FORECAST_URL
    assert seen["past_days"] == 7 and "models" not in seen
    assert list(df.columns) == list(WEATHER_COLUMNS)
    assert df.index[0] == pd.Timestamp("2026-12-07T00:00:00Z")
    assert df.index[-1] == pd.Timestamp("2026-12-13T00:00:00Z"), "today's open bar and the forecast must be dropped"


@pytest.mark.parametrize("past_days", [0, MAX_PAST_DAYS + 1])
def test_fetch_recent_weather_rejects_out_of_range_past_days(past_days):
    with pytest.raises(ValueError, match="past_days"):
        fetch_recent_weather(0.0, 0.0, past_days=past_days)


def test_fetch_recent_weather_rejects_unknown_timeframe():
    with pytest.raises(ValueError, match="timeframe"):
        fetch_recent_weather(0.0, 0.0, timeframe="1w")
