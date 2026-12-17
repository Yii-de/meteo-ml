"""Offline tests for meteo.foundation (the foundation model is replaced by a tiny deterministic predictor)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import meteo.foundation as fd
from tests.helpers import synthetic_weather


def _last_plus_step(contexts, length):
    """Predict the last context value plus 0.1 per step ahead."""
    return np.array([[c[-1] + 0.1 * (k + 1) for k in range(length)] for c in contexts])


@pytest.fixture
def weather():
    return synthetic_weather(n=200)


def test_each_lead_is_issued_that_many_days_before_the_target(weather):
    targets = weather.index[100:110]
    out = fd.zero_shot_forecasts(weather, targets, _last_plus_step, lead_days=(1, 3))
    assert list(out.columns) == ["temp_d1", "precip_d1", "temp_d3", "precip_d3"]
    day = targets[4]
    assert out.loc[day, "temp_d1"] == pytest.approx(weather.loc[day - pd.Timedelta(days=1), "temp"] + 0.1)
    assert out.loc[day, "temp_d3"] == pytest.approx(weather.loc[day - pd.Timedelta(days=3), "temp"] + 0.3)


def test_forecasts_do_not_use_data_after_the_issue_day(weather):
    targets = weather.index[100:130]
    base = fd.zero_shot_forecasts(weather, targets, _last_plus_step, lead_days=(1, 2))
    cut = weather.index[115]
    tampered = weather.copy()
    tampered.loc[tampered.index >= cut, ["temp", "precip"]] = 999.0
    again = fd.zero_shot_forecasts(tampered, targets, _last_plus_step, lead_days=(1, 2))
    # A target day D with lead n was issued on D - n; everything issued before `cut` must be unchanged.
    for n in (1, 2):
        issued_before = targets[targets - pd.Timedelta(days=n) < cut]
        pd.testing.assert_series_equal(base.loc[issued_before, f"temp_d{n}"], again.loc[issued_before, f"temp_d{n}"])
    assert (again.loc[targets[-1], "temp_d1"]) > 900


def test_context_length_and_negative_rain(weather):
    seen = []

    def spy(contexts, length):
        seen.extend(len(c) for c in contexts)
        return np.full((len(contexts), length), -3.0)

    out = fd.zero_shot_forecasts(weather, weather.index[150:152], spy, lead_days=(1,), context=30)
    assert set(seen) == {30}
    assert (out["precip_d1"] == 0.0).all() and (out["temp_d1"] == -3.0).all()


def test_too_short_history_gives_no_forecast(weather):
    out = fd.zero_shot_forecasts(weather, weather.index[3:5], _last_plus_step, lead_days=(1, 5))
    assert out.isna().all().all()


def test_cache_is_reused_only_when_it_covers_the_targets(weather, monkeypatch, tmp_path):
    monkeypatch.setattr(fd, "DATA_DIR", tmp_path)
    calls = []

    def counting(contexts, length):
        calls.append(len(contexts))
        return _last_plus_step(contexts, length)

    first = fd.load_zero_shot("hanoi", weather, weather.index[100:110], predict=counting)
    n = len(calls)
    again = fd.load_zero_shot("hanoi", weather, weather.index[102:108], predict=counting)
    assert len(calls) == n and len(again) == 6
    pd.testing.assert_frame_equal(again, first.loc[weather.index[102:108]], check_freq=False)
    fd.load_zero_shot("hanoi", weather, weather.index[100:120], predict=counting)
    assert len(calls) > n
