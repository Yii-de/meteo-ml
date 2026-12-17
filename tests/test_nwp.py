import pandas as pd
import pytest

import meteo.data as data_mod
from meteo.data import FORECAST_URL
from meteo.nwp import (
    AIR_QUALITY_URL,
    aqi_level,
    fetch_air_quality,
    fetch_nwp_details,
    uv_level,
    weather_text,
    wind_direction,
)
from tests.test_data import _FakeResponse

PAYLOAD = {
    "timezone": "Asia/Ho_Chi_Minh",
    "current": {"time": "2026-12-14T15:45", "temperature_2m": 26.7, "apparent_temperature": 30.4, "weather_code": 53},
    "hourly": {"time": ["2026-12-14T00:00", "2026-12-14T01:00"], "temperature_2m": [24.8, 25.0], "is_day": [0, 0]},
    "daily": {
        "time": ["2026-12-14", "2026-12-15"],
        "temperature_2m_max": [29.2, 29.4],
        "sunrise": ["2026-12-14T06:09", "2026-12-15T06:09"],
        "sunset": ["2026-12-14T17:18", "2026-12-15T17:19"],
    },
}


def test_fetch_nwp_details_parses_current_hourly_and_daily_in_local_time(monkeypatch):
    seen = {}

    def fake_get(url, params, timeout):
        seen.update(url=url, **params)
        return _FakeResponse(payload=PAYLOAD)

    monkeypatch.setattr(data_mod.requests, "get", fake_get)
    nwp = fetch_nwp_details(16.46, 107.6)

    assert seen["url"] == FORECAST_URL and seen["timezone"] == "auto" and seen["forecast_days"] == 7
    assert nwp.timezone == "Asia/Ho_Chi_Minh"
    assert nwp.current["time"] == pd.Timestamp("2026-12-14 15:45") and nwp.current["temperature_2m"] == 26.7
    assert nwp.hourly.index[1] == pd.Timestamp("2026-12-14 01:00") and list(nwp.hourly["temperature_2m"]) == [
        24.8,
        25.0,
    ]
    assert nwp.daily.loc["2026-12-15", "sunset"] == pd.Timestamp("2026-12-15 17:19")


def test_fetch_air_quality(monkeypatch):
    seen = {}

    def fake_get(url, params, timeout):
        seen["url"] = url
        return _FakeResponse(payload={"current": {"us_aqi": 56, "pm2_5": 6.1, "pm10": 7.0}})

    monkeypatch.setattr(data_mod.requests, "get", fake_get)
    aq = fetch_air_quality(16.46, 107.6)
    assert seen["url"] == AIR_QUALITY_URL and aq["us_aqi"] == 56 and aq["pm2_5"] == 6.1


@pytest.mark.parametrize(
    ("code", "is_day", "expected"),
    [
        (0, True, ("☀️", "Trời quang")),
        (0, False, ("🌙", "Trời quang")),
        (95, True, ("⛈️", "Dông")),
        (12, True, ("❔", "Không rõ")),
        (None, True, ("❔", "Không rõ")),
    ],
)
def test_weather_text(code, is_day, expected):
    assert weather_text(code, is_day) == expected


@pytest.mark.parametrize(
    ("deg", "text"),
    [(0, "Bắc"), (350, "Bắc"), (45, "Đông Bắc"), (94, "Đông"), (200, "Nam"), (300, "Tây Bắc"), (360, "Bắc")],
)
def test_wind_direction(deg, text):
    assert wind_direction(deg) == text


@pytest.mark.parametrize(
    ("uv", "text"), [(0, "Thấp"), (2.9, "Thấp"), (5.3, "Trung bình"), (7, "Cao"), (10, "Rất cao"), (11, "Cực cao")]
)
def test_uv_level(uv, text):
    assert uv_level(uv) == text


@pytest.mark.parametrize(
    ("aqi", "text"),
    [
        (10, "Tốt"),
        (56, "Trung bình"),
        (120, "Kém cho nhóm nhạy cảm"),
        (180, "Kém"),
        (250, "Rất kém"),
        (400, "Nguy hại"),
    ],
)
def test_aqi_level(aqi, text):
    assert aqi_level(aqi)[0] == text


@pytest.mark.parametrize("missing", [None, float("nan")])
def test_labels_are_none_when_the_value_is_missing(missing):
    assert wind_direction(missing) is None
    assert uv_level(missing) is None
    assert aqi_level(missing) is None
