"""Offline tests for the user-facing forecast page (pages/forecast.py)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import meteo.forecast as fc
import meteo.ui as ui
from meteo.locations import Location
from tests.helpers import synthetic_weather

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app.py")  # the forecast page is the default page; run it through the router for st.page_link


SKILL = pd.DataFrame(
    {
        "error": [1.1, 1.6, 2.0, 0.16, 0.18, 0.19],
        "skill_vs_clim": [0.8, 0.45, 0.24, 0.3, 0.15, 0.08],
        "skill_vs_pers": [0.4, 0.33, 0.33, 0.25, 0.3, 0.3],
        "n": 3000,
    },
    index=pd.MultiIndex.from_product([["temp", "rain"], [1, 2, 3]], names=["task", "horizon"]),
)


def _fake_nwp():
    today = pd.Timestamp.now(tz="UTC").normalize()
    days = pd.DatetimeIndex([today + pd.Timedelta(days=d) for d in range(4)], name="time")
    return pd.DataFrame(
        {"temp": [20.1, 18.4, 17.9, 17.0], "precip": [1.0, 2.6, 0.6, 1.5], "precip_prob": 0.5}, index=days
    )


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
    monkeypatch.setattr(fc, "local_skill", lambda city, cfg: SKILL)
    monkeypatch.setattr(fc, "fetch_nwp_forecast", lambda lat, lon: _fake_nwp())
    st.cache_data.clear()
    at = AppTest.from_file(APP, default_timeout=30)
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
    assert [m.label for m in at.metric][-5:] == ["Nhiệt độ TB", "Độ ẩm", "Lượng mưa", "Gió", "Áp suất"]
    assert any("Không dùng cho mục đích an toàn" in c.value for c in at.caption)


def test_forecast_page_switches_city(page):
    at = page.run()
    places = at.sidebar.selectbox[0]
    places.select_index(places.options.index("Da Lat")).run()
    assert not at.exception
    assert page.calls == ["hanoi", "dalat"]
    assert "Da Lat" in _html(at)


def test_forecast_page_explains_network_errors(monkeypatch):
    def broken(city, cfg, update=True):
        raise ConnectionError("offline")

    monkeypatch.setattr(fc, "live_forecast", broken)
    st.cache_data.clear()
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert "Không tải được dữ liệu" in at.error[0].value


def test_app_opens_on_the_forecast_page_with_model_check_in_the_menu(page):
    at = page.run()
    assert not at.exception
    assert at.title[0].value == "Dự báo thời tiết"
    at.switch_page("pages/model_check.py").run()
    assert not at.exception
    assert "Load & Run Walk-Forward" in at.info[0].value


HUE = Location("Huế", 16.4619, 107.59546, "Thừa Thiên Huế, Việt Nam", "Asia/Bangkok")


def test_search_any_place_and_keep_it_across_pages(page, monkeypatch):
    monkeypatch.setattr(ui, "search_locations", lambda query: [HUE] if "hu" in query.lower() else [])
    at = page.run()
    at.sidebar.text_input[0].input("Huế").run()
    assert at.sidebar.selectbox[1].options == [HUE.label]
    at.sidebar.button[0].click().run()

    assert not at.exception
    assert page.calls[-1] == HUE.key
    assert HUE.label in _html(at)
    assert at.sidebar.selectbox[0].value == HUE
    assert HUE.label in at.sidebar.selectbox[0].options


def test_search_without_results_or_with_network_error(page, monkeypatch):
    monkeypatch.setattr(ui, "search_locations", lambda query: [])
    at = page.run()
    at.sidebar.text_input[0].input("zzzxqq").run()
    assert any("Không tìm thấy" in c.value for c in at.sidebar.caption)

    def broken(query):
        raise ConnectionError("offline")

    monkeypatch.setattr(ui, "search_locations", broken)
    st.cache_data.clear()
    at.sidebar.text_input[0].input("Huế").run()
    assert not at.exception
    assert "Không tìm được địa điểm" in at.sidebar.error[0].value
    assert page.calls[-1] == "hanoi", "the forecast keeps showing the current place"


@pytest.mark.parametrize(
    ("worst_skill", "level"),
    [(0.3, "success"), (0.02, "info"), (-0.1, "warning")],
)
def test_reliability_panel_tells_users_whether_to_trust_the_model(page, monkeypatch, worst_skill, level):
    skill = SKILL.copy()
    skill.loc[("rain", 1), "skill_vs_pers"] = worst_skill
    monkeypatch.setattr(fc, "local_skill", lambda city, cfg: skill)
    at = page.run()
    assert not at.exception
    assert len(getattr(at, level)) == 1
    assert {"Sai số nhiệt độ", "Mưa: tốt hơn trung bình nhiều năm"} <= {m.label for m in at.metric}
    assert at.metric[0].value == "±1.1°C"


def test_forecast_is_still_shown_when_the_reliability_check_fails(page, monkeypatch):
    def broken(city, cfg):
        raise ValueError("Not enough rows for walk-forward")

    monkeypatch.setattr(fc, "local_skill", broken)
    at = page.run()
    assert not at.exception
    assert any("Chưa kiểm chứng được" in i.value for i in at.info)
    assert "Hôm nay" in _html(at)


def test_day_cards_and_chart_compare_with_open_meteo_nwp(page):
    at = page.run()
    text = _html(at)
    assert text.count('class="nwp"') == 3
    assert "Open-Meteo: 20°C · 1.0 mm" in text
    traces = json.loads(at.get("plotly_chart")[0].proto.spec)["data"]
    assert "Nhiệt độ Open-Meteo (NWP)" in [t["name"] for t in traces]


def test_forecast_page_works_without_the_nwp_comparison(page, monkeypatch):
    def broken(lat, lon):
        raise ConnectionError("offline")

    monkeypatch.setattr(fc, "fetch_nwp_forecast", broken)
    at = page.run()
    assert not at.exception
    assert 'class="nwp"' not in _html(at) and "Hôm nay" in _html(at)


def test_each_day_shows_its_own_accuracy_and_the_table_by_horizon(page):
    at = page.run()
    text = _html(at)
    assert [f"±{e}°C" in text for e in ("1.1", "1.6", "2.0")] == [True, True, True]
    table = at.table[0].value
    assert list(table.index) == ["Dự báo trước 1 ngày", "Dự báo trước 2 ngày", "Dự báo trước 3 ngày"]
    assert list(table["Nhiệt độ: tốt hơn TB nhiều năm"]) == ["+80%", "+45%", "+24%"]
