import numpy as np
import pandas as pd
import pytest

import meteo.forecast as fc
from meteo.forecast import append_recent, forecast, live_forecast, live_weather
from meteo.pipeline import load_config
from tests.helpers import synthetic_weather


def test_append_recent_keeps_history_where_both_have_a_bar():
    history = synthetic_weather(n=10)
    recent = synthetic_weather(n=14, seed=1)  # same start, 4 more days
    merged = append_recent(history, recent)
    assert len(merged) == 14 and merged.index.is_monotonic_increasing
    pd.testing.assert_frame_equal(merged.iloc[:10], history)
    pd.testing.assert_frame_equal(merged.iloc[10:], recent.iloc[10:])
    assert append_recent(history.iloc[:0], recent) is recent


def test_forecast_returns_one_row_per_horizon_after_the_last_bar():
    weather = synthetic_weather(n=300)
    out = forecast(weather, load_config(), horizons=(1, 2, 3))

    issued = out.attrs["issued_from"]
    assert issued == weather.index[-1]
    assert list(out.index) == [issued + pd.Timedelta(days=h) for h in (1, 2, 3)]
    assert list(out["horizon"]) == [1, 2, 3]
    assert out["rain_prob"].between(0, 1).all()
    assert out["temp"].between(10, 40).all()


def test_forecast_starts_from_the_last_bar_with_complete_features():
    weather = synthetic_weather(n=300)
    weather.iloc[-1] = float("nan")  # e.g. a bar the forecast API has not filled yet
    out = forecast(weather, load_config(), horizons=(1,))
    assert out.attrs["issued_from"] == weather.index[-2]


def test_forecast_never_trains_on_labels_after_train_end(monkeypatch):
    weather = synthetic_weather(n=300)
    train_end = weather.index[-20]
    fitted_until = []
    real_make_model = fc.make_model

    def spy_make_model(*args, **kwargs):
        model = real_make_model(*args, **kwargs)
        real_fit = model.fit

        def fit(X, y):
            fitted_until.append(X.index.max())
            return real_fit(X, y)

        model.fit = fit
        return model

    monkeypatch.setattr(fc, "make_model", spy_make_model)
    out = forecast(weather, load_config(), horizons=(1, 3), train_end=train_end)

    assert out.attrs["issued_from"] == weather.index[-1], "inputs may still use bars after train_end"
    assert len(fitted_until) == 4
    # a label at t covers t+h, so the last training row is train_end - h
    assert max(fitted_until) <= train_end - pd.Timedelta(days=1)


def test_forecast_needs_enough_history():
    with pytest.raises(ValueError, match="too short"):
        forecast(synthetic_weather(n=10), load_config())


def test_live_weather_fills_the_era5_gap_from_the_forecast_api(monkeypatch):
    cfg = load_config()
    today = pd.Timestamp.now(tz="UTC").normalize()
    full = synthetic_weather(n=400)
    full.index = pd.date_range(end=today - pd.Timedelta(days=1), periods=400, freq="D", tz="UTC", name="time")
    history, recent = full.iloc[:-6], full.iloc[-8:]  # ERA5 ends 7 days ago; the API overlaps 2 days
    seen = {}

    def fake_load(city, cfg, timeframe="1d", clean=True, update=False):
        seen.update(city=city, clean=clean, update=update)
        return history

    def fake_recent(lat, lon, timeframe="1d", past_days=14):
        seen["past_days"] = past_days
        return recent

    monkeypatch.setattr(fc, "load_weather", fake_load)
    monkeypatch.setattr(fc, "fetch_recent_weather", fake_recent)
    weather, era5_end = live_weather("hanoi", cfg)

    # the gap (7 days) plus one, plus BIAS_WINDOW days of overlap with ERA5 to measure the API offset
    assert seen == {"city": "hanoi", "clean": False, "update": True, "past_days": 8 + fc.BIAS_WINDOW}
    assert era5_end == history.index[-1]
    assert weather.index[-1] == today - pd.Timedelta(days=1)
    assert len(weather) == 400


def test_live_forecast_trains_only_up_to_the_last_era5_bar(monkeypatch):
    weather = synthetic_weather(n=300)
    era5_end = weather.index[-6]
    seen = {}

    def fake_forecast(w, cfg, timeframe="1d", train_end=None):
        seen["train_end"] = train_end
        return pd.DataFrame()

    monkeypatch.setattr(fc, "live_weather", lambda city, cfg, timeframe="1d", update=True: (weather, era5_end))
    monkeypatch.setattr(fc, "forecast", fake_forecast)
    w, _, end = live_forecast("hanoi", load_config())
    assert w is weather and end == era5_end and seen["train_end"] == era5_end


def test_local_skill_scores_both_tasks_on_the_design_period_only(monkeypatch):
    import meteo.pipeline as pipeline

    cfg = load_config()
    cfg["holdout_start"] = "2022-09-01"
    cfg["walk_forward"]["train_min"]["1d"] = 120
    cfg["walk_forward"]["test_size"]["1d"] = 30
    weather = synthetic_weather(n=400)  # 2022-01-01 .. 2023-02-04
    monkeypatch.setattr(pipeline, "load_weather", lambda *a, **k: weather)

    skill = fc.local_skill("hanoi", cfg, horizons=(1, 3))
    assert list(skill.index) == [("temp", 1), ("temp", 3), ("rain", 1), ("rain", 3)]
    assert {"error", "skill_vs_clim", "skill_vs_pers", "n"} <= set(skill.columns)
    assert skill["n"].max() <= (pd.Timestamp("2022-09-01", tz="UTC") - weather.index[0]).days
    assert skill.notna().all().all()


def test_fetch_nwp_forecast_parses_open_meteo_daily_forecast(monkeypatch):
    import meteo.data as data_mod
    from meteo.data import FORECAST_URL
    from tests.test_data import _FakeResponse

    seen = {}
    payload = {
        "daily": {
            "time": ["2026-12-14", "2026-12-15"],
            "temperature_2m_mean": [20.1, 18.4],
            "precipitation_sum": [1.0, 2.6],
            "precipitation_probability_max": [72, None],
        }
    }

    def fake_get(url, params, timeout):
        seen.update(url=url, **params)
        return _FakeResponse(payload=payload)

    monkeypatch.setattr(data_mod.requests, "get", fake_get)
    nwp = fc.fetch_nwp_forecast(21.0, 105.8, days=2)

    assert seen["url"] == FORECAST_URL and seen["forecast_days"] == 2
    assert nwp.index[0] == pd.Timestamp("2026-12-14", tz="UTC")
    assert nwp["precip"].iloc[1] == 2.6
    assert nwp["precip_prob"].iloc[0] == pytest.approx(0.72) and pd.isna(nwp["precip_prob"].iloc[1])


def test_a_fitted_forecaster_can_forecast_from_several_issue_dates():
    weather = synthetic_weather(n=300)
    cfg = load_config()
    model = fc.fit_forecaster(weather, cfg, horizons=(1, 2), train_end=weather.index[200])
    early = fc.predict(model, weather.iloc[:250])
    late = fc.predict(model, weather)
    assert early.attrs["issued_from"] == weather.index[249]
    assert late.attrs["issued_from"] == weather.index[-1]
    pd.testing.assert_frame_equal(
        fc.forecast(weather, cfg, horizons=(1, 2), train_end=weather.index[200]), late, check_exact=False
    )


def test_input_bias_is_the_mean_offset_over_the_last_shared_bars():
    era5 = synthetic_weather(n=60)
    api = era5.copy()
    api["temp"] += 3.0
    api["humidity"] -= 6.0
    api.iloc[:20, api.columns.get_loc("pressure")] += 100.0  # outside the 30-bar window: ignored
    bias = fc.input_bias(era5, api.iloc[10:])
    assert bias["temp"] == pytest.approx(3.0) and bias["humidity"] == pytest.approx(-6.0)
    assert bias["pressure"] == pytest.approx(0.0)
    assert "precip" not in bias and "wind_dir" not in bias


def test_input_bias_is_zero_with_too_little_overlap():
    era5 = synthetic_weather(n=30)
    api = era5.iloc[-fc.BIAS_MIN_OVERLAP + 1 :] + 5.0
    assert (fc.input_bias(era5, api) == 0).all()


def test_correct_bias_keeps_variables_in_their_physical_range():
    df = synthetic_weather(n=5)
    df["humidity"] = 99.0
    bias = pd.Series(
        {"temp": 2.0, "dew_point": -5.0, "humidity": -6.0, "pressure": 0.0, "wind_speed": 50.0, "radiation": 0.0}
    )
    out = fc.correct_bias(df, bias)
    assert (out["temp"] == df["temp"] - 2.0).all()
    assert (out["humidity"] == 100.0).all()
    assert (out["wind_speed"] == 0.0).all()
    assert (out["dew_point"] <= out["temp"]).all()
    assert (out["precip"] == df["precip"]).all()


def test_live_weather_corrects_the_forecast_api_offset(monkeypatch):
    today = pd.Timestamp.now(tz="UTC").normalize()
    full = synthetic_weather(n=400)
    full.index = pd.date_range(end=today - pd.Timedelta(days=1), periods=400, freq="D", tz="UTC", name="time")
    history = full.iloc[:-6]
    api = full.iloc[-40:].copy()
    api["temp"] += 3.0  # the API runs 3 °C warm everywhere, as at Lhasa

    monkeypatch.setattr(fc, "load_weather", lambda *a, **k: history)
    monkeypatch.setattr(fc, "fetch_recent_weather", lambda *a, **k: api)
    weather, _ = live_weather("hanoi", load_config())

    assert weather.attrs["input_bias"]["temp"] == pytest.approx(3.0)
    pd.testing.assert_series_equal(weather["temp"].iloc[-6:], full["temp"].iloc[-6:], check_freq=False)


@pytest.mark.parametrize(
    ("worst", "level"), [(0.3, "good"), (0.05, "fair"), (0.01, "fair"), (0.0, "poor"), (-0.2, "poor")]
)
def test_trust_level_uses_the_worst_skill_one_day_ahead(worst, level):
    index = pd.MultiIndex.from_product([["temp", "rain"], [1, 2]], names=["task", "horizon"])
    skill = pd.DataFrame({"skill_vs_clim": 0.5, "skill_vs_pers": 0.4}, index=index)
    skill.loc[("rain", 1), "skill_vs_pers"] = worst
    skill.loc[("temp", 2), "skill_vs_clim"] = -1.0  # day 2 does not change tomorrow's verdict
    assert fc.trust_level(skill) == level
    assert fc.TRUST_TEXT[level]


def test_correct_bias_keeps_a_missing_dew_point_missing():
    idx = pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
    df = pd.DataFrame(
        {
            "temp": [20.0, 21.0, 22.0],
            "humidity": 80.0,
            "dew_point": [np.nan, 25.0, 18.0],
            "pressure": 1010.0,
            "wind_speed": 5.0,
            "radiation": 10.0,
        },
        index=idx,
    )
    out = fc.correct_bias(df, pd.Series(0.0, index=list(fc.BIAS_VARS)))
    assert np.isnan(out["dew_point"].iloc[0])  # left for quality_control, not invented as 100% humidity
    assert out["dew_point"].iloc[1] == 21.0  # still capped at the temperature
    assert out["dew_point"].iloc[2] == 18.0


def test_input_bias_needs_enough_shared_values_in_each_column():
    idx = pd.date_range("2024-01-01", periods=10, freq="D", tz="UTC")
    ref = pd.DataFrame(0.0, index=idx, columns=list(fc.BIAS_VARS))
    other = ref + 2.0
    other.loc[idx[:8], "pressure"] = np.nan  # only 2 shared pressure values
    bias = fc.input_bias(ref, other, window=30, min_overlap=7)
    assert bias["temp"] == pytest.approx(2.0)
    assert bias["pressure"] == 0.0
