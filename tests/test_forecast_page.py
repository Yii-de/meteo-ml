"""Offline tests for the user-facing forecast page (pages/forecast.py)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import meteo.forecast as fc
from tests.helpers import synthetic_weather

PAGE = str(Path(__file__).resolve().parents[1] / "pages" / "forecast.py")


def _fake_result(rain_probs=(0.8, 0.4, 0.1)):
    today = pd.Timestamp.now(tz="UTC").normalize()
    weather = synthetic_weather(n=60)
    weather.index = pd.date_range(end=today - pd.Timedelta(days=1), periods=60, freq="D", tz="UTC", name="time")
    days = pd.DatetimeIndex([today + pd.Timedelta(days=h) for h in range(len(rain_probs))], name="time")
    forecast = pd.DataFrame(
        {
            "horizon": range(1, len(rain_probs) + 1),
            "temp": [21.4, 19.6, 33.5][: len(rain_probs)],
            "rain_prob": rain_probs,
        },
        index=days,
    )
    return weather, forecast, weather.index[-6]


@pytest.fixture
def page(monkeypatch):
    calls = []

    def fake_live_forecast(city, cfg, update=True):
        calls.append(city)
        return _fake_result()

    monkeypatch.setattr(fc, "live_forecast", fake_live_forecast)
    st.cache_data.clear()
    at = AppTest.from_file(PAGE, default_timeout=30)
    at.calls = calls
    return at


def _html(at: AppTest) -> str:
    return "\n".join(m.value for m in at.markdown)


def test_forecast_page_shows_today_and_the_next_days(page):
    at = page.run()
    assert not at.exception
    assert page.calls == ["hanoi"]
    text = _html(at)
    assert "Hôm nay" in text and "Ngày mai" in text
    assert "21°C" in text and "Có mưa" in text and "80%" in text
    assert text.count('class="wx-day"') == 3
    assert "🌧️" in text and "🌦️" in text and "⛅" in text
    assert len(at.get("plotly_chart")) == 1
    assert [m.label for m in at.metric] == ["Nhiệt độ TB", "Độ ẩm", "Lượng mưa", "Gió", "Áp suất"]
    assert any("Không dùng cho mục đích an toàn" in c.value for c in at.caption)


def test_forecast_page_switches_city(page):
    at = page.run()
    at.get("button_group")[0].set_value("dalat").run()
    assert not at.exception
    assert page.calls == ["hanoi", "dalat"]
    assert "Da Lat" in _html(at)


def test_forecast_page_explains_network_errors(monkeypatch):
    def broken(city, cfg, update=True):
        raise ConnectionError("offline")

    monkeypatch.setattr(fc, "live_forecast", broken)
    st.cache_data.clear()
    at = AppTest.from_file(PAGE, default_timeout=30).run()
    assert not at.exception
    assert "Không tải được dữ liệu" in at.error[0].value


def test_app_opens_on_the_forecast_page_with_model_check_in_the_menu(page):
    at = AppTest.from_file(str(Path(PAGE).parents[1] / "app.py"), default_timeout=30).run()
    assert not at.exception
    assert at.title[0].value == "Dự báo thời tiết"
    at.switch_page("pages/model_check.py").run()
    assert not at.exception
    assert "Load & Run Walk-Forward" in at.info[0].value
