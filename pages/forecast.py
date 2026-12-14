"""User-facing weather forecast page (owned by Member 5): today and the next days, like a weather website."""

from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from meteo.forecast import FORECAST_MODEL, fetch_nwp_forecast, live_forecast, local_skill
from meteo.pipeline import load_config
from meteo.ui import location_picker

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
.wx-day .acc {opacity:.6; font-size:.75rem; margin-bottom:.3rem;}
.wx-day .nwp {opacity:.65; font-size:.8rem; margin-top:.5rem; border-top:1px solid rgba(128,128,128,.25);
  padding-top:.4rem;}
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


def day_card(
    day: pd.Timestamp,
    today: pd.Timestamp,
    temp: float,
    rain_prob: float,
    nwp: pd.Series | None = None,
    mae: float | None = None,
) -> str:
    icon, desc = sky(rain_prob)
    accuracy = f'<div class="acc">sai số thường gặp ±{mae:.1f}°C</div>' if mae is not None else ""
    nwp_line = ""
    if nwp is not None and pd.notna(nwp["temp"]):
        nwp_line = f'<div class="nwp">Open-Meteo: {nwp["temp"]:.0f}°C · {nwp["precip"]:.1f} mm</div>'
    return (
        f'<div class="wx-day"><div class="name">{day_name(day, today)}</div>'
        f'<div class="date">{day:%d/%m}</div><div class="icon" title="{html.escape(desc)}">{icon}</div>'
        f'<div class="temp">{temp:.0f}°C</div>{accuracy}<div class="rain">💧 {rain_prob:.0%}</div>'
        f'<div class="wx-bar"><div style="width:{rain_prob:.0%}"></div></div>{nwp_line}</div>'
    )


def history_chart(weather: pd.DataFrame, fc: pd.DataFrame, nwp: pd.DataFrame | None = None, days: int = 14):
    """Observed temperature and rain for the last `days`, then our forecast (dashed) and Open-Meteo's (dotted)."""
    past = weather.iloc[-days:]
    last = past.iloc[[-1]]
    fig = go.Figure()
    if nwp is not None and not nwp.empty:
        fig.add_trace(
            go.Scatter(
                x=nwp.index,
                y=nwp["temp"],
                name="Nhiệt độ Open-Meteo (NWP)",
                mode="lines+markers",
                line={"color": "#80868b", "dash": "dot"},
            )
        )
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


def trust_verdict(skill: pd.DataFrame) -> tuple[str, str]:
    """Plain-language verdict for tomorrow's forecast: is the model better than both simple forecasts here?"""
    worst = float(skill.xs(1, level="horizon")[["skill_vs_clim", "skill_vs_pers"]].min().min())
    if worst > 0.05:
        return "success", "Mô hình dự báo tốt hơn cả hai cách đơn giản (trung bình nhiều năm và “mai giống hôm nay”)."
    if worst > 0:
        return "info", "Mô hình chỉ tốt hơn một chút so với cách dự báo đơn giản: dùng để tham khảo."
    return "warning", "Ở địa điểm này mô hình **không** tốt hơn cách dự báo đơn giản: đừng dựa vào nó."


@st.cache_data(ttl=7 * 24 * 3600, show_spinner=False)
def cached_local_skill(city: str, cfg: dict):
    return local_skill(city, cfg)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_nwp(lat: float, lon: float) -> pd.DataFrame | None:
    """Open-Meteo NWP forecast, or None if it cannot be fetched (the comparison is optional)."""
    try:
        return fetch_nwp_forecast(lat, lon)
    except Exception:
        return None


@st.cache_data(ttl=3 * 3600, show_spinner=False)
def cached_live_forecast(city: str, cfg: dict):
    return live_forecast(city, cfg)


cfg = load_config()
st.markdown(CSS, unsafe_allow_html=True)
st.title("Dự báo thời tiết")

location, cfg, city = location_picker(cfg)

try:
    with st.spinner("Đang tải dữ liệu mới nhất và huấn luyện mô hình..."):
        weather, fc, era5_end = cached_live_forecast(city, cfg)
except Exception as exc:  # network or API errors: explain instead of a stack trace
    st.error(f"Không tải được dữ liệu dự báo lúc này ({type(exc).__name__}). Vui lòng thử lại sau.")
    st.stop()

today = pd.Timestamp.now(tz="UTC").normalize()
nwp = cached_nwp(location.lat, location.lon)
upcoming = fc[fc.index >= today]
first = upcoming.iloc[0] if not upcoming.empty else fc.iloc[-1]
first_day = upcoming.index[0] if not upcoming.empty else fc.index[-1]
icon, desc = sky(first["rain_prob"])
name = location.label

st.markdown(
    f'<div class="wx-hero"><div class="icon">{icon}</div><div>'
    f'<div class="sub">{html.escape(name)} · {day_name(first_day, today)}, {first_day:%d/%m/%Y}</div>'
    f'<div class="temp">{first["temp"]:.0f}°C</div>'
    f'<div class="desc">{desc} · {feels(first["temp"])} · 💧 Khả năng mưa {first["rain_prob"]:.0%}</div>'
    f"</div></div>",
    unsafe_allow_html=True,
)

skill, skill_error = None, None
try:
    with st.spinner("Đang kiểm chứng mô hình trên dữ liệu quá khứ của địa điểm này..."):
        skill = cached_local_skill(city, cfg)
except Exception as exc:  # too little history or a network error: the forecast itself is still shown
    skill_error = type(exc).__name__

st.subheader("Các ngày tới")
for col, (day, row) in zip(st.columns(len(fc)), fc.iterrows(), strict=True):
    nwp_row = nwp.loc[day] if nwp is not None and day in nwp.index else None
    key = ("temp", int(row["horizon"]))
    mae = float(skill.loc[key, "error"]) if skill is not None and key in skill.index else None
    col.markdown(day_card(day, today, row["temp"], row["rain_prob"], nwp_row, mae), unsafe_allow_html=True)

st.subheader("14 ngày qua và dự báo")
st.plotly_chart(history_chart(weather, fc, nwp), width="stretch")

st.subheader("Độ tin cậy ở địa điểm này")
if skill is None:
    st.info(f"Chưa kiểm chứng được mô hình ở đây ({skill_error}).")
else:
    level, verdict = trust_verdict(skill)
    getattr(st, level)(verdict)
    t, r = skill.loc[("temp", 1)], skill.loc[("rain", 1)]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Sai số nhiệt độ", f"±{t['error']:.1f}°C", help="Trung bình mỗi ngày dự báo lệch bao nhiêu (MAE).")
    k2.metric(
        "Nhiệt độ: tốt hơn “mai giống hôm nay”",
        f"{t['skill_vs_pers']:+.0%}",
        help="Skill score so với Persistence: > 0 là tốt hơn.",
    )
    k3.metric(
        "Mưa: tốt hơn trung bình nhiều năm",
        f"{r['skill_vs_clim']:+.0%}",
        help="Brier Skill Score so với Climatology: > 0 là tốt hơn.",
    )
    k4.metric(
        "Mưa: tốt hơn “mai giống hôm nay”",
        f"{r['skill_vs_pers']:+.0%}",
        help="Brier Skill Score so với Persistence: > 0 là tốt hơn.",
    )
    st.caption(
        f"Kiểm chứng walk-forward cho dự báo ngày mai trên {int(t['n']):,} ngày trước {cfg['holdout_start']} "
        "(mô hình luôn chỉ học từ quá khứ của ngày được dự báo)."
    )
    by_day = pd.DataFrame(
        {
            "Sai số nhiệt độ (°C)": skill.loc["temp", "error"].map("±{:.1f}".format),
            "Nhiệt độ: tốt hơn TB nhiều năm": skill.loc["temp", "skill_vs_clim"].map("{:+.0%}".format),
            "Mưa: tốt hơn TB nhiều năm": skill.loc["rain", "skill_vs_clim"].map("{:+.0%}".format),
        }
    )
    by_day.index = [f"Dự báo trước {h} ngày" for h in by_day.index]
    st.markdown("**Càng xa càng kém chính xác:**")
    st.table(by_day)
    st.page_link("pages/model_check.py", label="Xem chi tiết ở trang Kiểm chứng mô hình", icon="📊")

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
    f"{era5_end:%d/%m/%Y}; các ngày sau đó lấy từ Open-Meteo Forecast API. "
    "Dòng “Open-Meteo” là dự báo số (NWP) chính thức của Open-Meteo, chỉ để so sánh. Không dùng cho mục đích an toàn."
)
