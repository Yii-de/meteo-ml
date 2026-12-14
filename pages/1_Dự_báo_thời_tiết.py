"""User-facing weather forecast page (owned by Member 5): today and the next days, like a weather website."""

from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from meteo.forecast import FORECAST_MODEL, live_forecast
from meteo.pipeline import load_config

WEEKDAYS = ["Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật"]
TEMP_COLOR, RAIN_COLOR = "#e8710a", "#1a73e8"

CSS = """
<style>
.wx-hero {display:flex; align-items:center; gap:2rem; padding:1.5rem 2rem; border-radius:16px;
  background:linear-gradient(135deg, rgba(26,115,232,.16), rgba(232,113,10,.10)); margin-bottom:1rem;}
.wx-hero .icon {font-size:5rem; line-height:1;}
.wx-hero .temp {font-size:4rem; font-weight:700; line-height:1;}
.wx-hero .desc {font-size:1.25rem; margin-top:.4rem;}
.wx-hero .sub {opacity:.7; margin-top:.2rem;}
.wx-day {text-align:center; padding:1rem; border-radius:14px; background:rgba(128,128,128,.10);}
.wx-day .name {font-weight:600;} .wx-day .date {opacity:.65; font-size:.85rem;}
.wx-day .icon {font-size:2.6rem; margin:.4rem 0;}
.wx-day .temp {font-size:1.6rem; font-weight:700;}
.wx-day .rain {color:#1a73e8; font-weight:600;}
.wx-bar {height:6px; border-radius:3px; background:rgba(128,128,128,.2); margin-top:.4rem;}
.wx-bar > div {height:100%; border-radius:3px; background:#1a73e8;}
</style>
"""


def sky(rain_prob: float) -> tuple[str, str]:
    """Icon and short Vietnamese description from the rain probability."""
    if rain_prob >= 0.6:
        return "🌧️", "Có mưa"
    if rain_prob >= 0.35:
        return "🌦️", "Có thể có mưa"
    return "⛅", "Ít khả năng mưa"


def feels(temp: float) -> str:
    if temp < 15:
        return "Lạnh"
    if temp < 20:
        return "Se lạnh"
    if temp < 28:
        return "Dễ chịu"
    if temp < 33:
        return "Nóng"
    return "Rất nóng"


def day_name(day: pd.Timestamp, today: pd.Timestamp) -> str:
    offset = (day.normalize() - today.normalize()).days
    return {-1: "Hôm qua", 0: "Hôm nay", 1: "Ngày mai"}.get(offset, WEEKDAYS[day.day_of_week])


def day_card(day: pd.Timestamp, today: pd.Timestamp, temp: float, rain_prob: float) -> str:
    icon, desc = sky(rain_prob)
    return (
        f'<div class="wx-day"><div class="name">{day_name(day, today)}</div>'
        f'<div class="date">{day:%d/%m}</div><div class="icon" title="{html.escape(desc)}">{icon}</div>'
        f'<div class="temp">{temp:.0f}°C</div><div class="rain">💧 {rain_prob:.0%}</div>'
        f'<div class="wx-bar"><div style="width:{rain_prob:.0%}"></div></div></div>'
    )


def history_chart(weather: pd.DataFrame, fc: pd.DataFrame, days: int = 14) -> go.Figure:
    """Observed temperature and rain for the last `days`, then the forecast (dashed, with rain chance)."""
    past = weather.iloc[-days:]
    last = past.iloc[[-1]]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(x=past.index, y=past["precip"], name="Lượng mưa đã đo (mm)", marker_color=RAIN_COLOR, opacity=0.45)
    )
    fig.add_trace(
        go.Bar(
            x=fc.index,
            y=fc["rain_prob"] * 100,
            name="Khả năng mưa dự báo (%)",
            marker_color=RAIN_COLOR,
            marker_pattern_shape="/",
            opacity=0.45,
            yaxis="y2",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=past.index, y=past["temp"], name="Nhiệt độ đã đo", mode="lines+markers", line={"color": TEMP_COLOR}
        )
    )
    fig.add_trace(
        go.Scatter(
            x=list(last.index) + list(fc.index),
            y=list(last["temp"]) + list(fc["temp"]),
            name="Nhiệt độ dự báo",
            mode="lines+markers",
            line={"color": TEMP_COLOR, "dash": "dash"},
        )
    )
    fig.update_layout(
        height=380,
        margin={"t": 20, "b": 10},
        legend={"orientation": "h", "y": -0.15},
        yaxis={"title": "Nhiệt độ (°C) · Mưa (mm)"},
        yaxis2={"title": "Khả năng mưa (%)", "overlaying": "y", "side": "right", "range": [0, 100], "showgrid": False},
        bargap=0.3,
    )
    return fig


@st.cache_data(ttl=3 * 3600, show_spinner=False)
def cached_live_forecast(city: str, cfg: dict):
    return live_forecast(city, cfg)


cfg = load_config()
st.markdown(CSS, unsafe_allow_html=True)
st.title("Dự báo thời tiết")

city = st.pills(
    "Thành phố",
    list(cfg["cities"]),
    format_func=lambda k: cfg["cities"][k]["name"],
    default=next(iter(cfg["cities"])),
    label_visibility="collapsed",
)
city = city or next(iter(cfg["cities"]))

try:
    with st.spinner("Đang tải dữ liệu mới nhất và huấn luyện mô hình..."):
        weather, fc, era5_end = cached_live_forecast(city, cfg)
except Exception as exc:  # network or API errors: explain instead of a stack trace
    st.error(f"Không tải được dữ liệu dự báo lúc này ({type(exc).__name__}). Vui lòng thử lại sau.")
    st.stop()

today = pd.Timestamp.now(tz="UTC").normalize()
upcoming = fc[fc.index >= today]
first = upcoming.iloc[0] if not upcoming.empty else fc.iloc[-1]
first_day = upcoming.index[0] if not upcoming.empty else fc.index[-1]
icon, desc = sky(first["rain_prob"])
name = cfg["cities"][city]["name"]

st.markdown(
    f'<div class="wx-hero"><div class="icon">{icon}</div><div>'
    f'<div class="sub">{html.escape(name)} · {day_name(first_day, today)}, {first_day:%d/%m/%Y}</div>'
    f'<div class="temp">{first["temp"]:.0f}°C</div>'
    f'<div class="desc">{desc} · {feels(first["temp"])} · 💧 Khả năng mưa {first["rain_prob"]:.0%}</div>'
    f"</div></div>",
    unsafe_allow_html=True,
)

st.subheader("Các ngày tới")
for col, (day, row) in zip(st.columns(len(fc)), fc.iterrows(), strict=True):
    col.markdown(day_card(day, today, row["temp"], row["rain_prob"]), unsafe_allow_html=True)

st.subheader("14 ngày qua và dự báo")
st.plotly_chart(history_chart(weather, fc), width="stretch")

last_day = weather.index[-1]
obs = weather.iloc[-1]
st.subheader(f"Quan trắc gần nhất ({day_name(last_day, today).lower()}, {last_day:%d/%m})")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Nhiệt độ TB", f"{obs['temp']:.1f}°C")
c2.metric("Độ ẩm", f"{obs['humidity']:.0f}%")
c3.metric("Lượng mưa", f"{obs['precip']:.1f} mm")
c4.metric("Gió", f"{obs['wind_speed']:.0f} km/h")
c5.metric("Áp suất", f"{obs['pressure']:.0f} hPa")

st.caption(
    f"Dự báo thử nghiệm của mô hình {FORECAST_MODEL} (nhiệt độ trung bình ngày; mưa = lượng mưa > "
    f"{cfg.get('rain_threshold_mm', 1.0):g} mm/ngày), ngày tính theo giờ UTC. Dữ liệu ERA5 (Open-Meteo) đến "
    f"{era5_end:%d/%m/%Y}; các ngày sau đó lấy từ Open-Meteo Forecast API. Không dùng cho mục đích an toàn."
)
