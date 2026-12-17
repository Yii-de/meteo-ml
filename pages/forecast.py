"""User-facing weather forecast page (owned by Member 5), laid out like a weather website.

Current conditions, the hour-by-hour forecast and the 7-day outlook come from Open-Meteo's NWP (`meteo.nwp`).
The section "Dự báo của mô hình ML" shows this project's own model (`meteo.forecast`) with its local skill.
"""

from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from meteo.forecast import FORECAST_MODEL, fetch_nwp_forecast, live_forecast, local_skill
from meteo.nwp import aqi_level, fetch_air_quality, fetch_nwp_details, uv_level, weather_text, wind_direction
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
.wx-hero .feels {opacity:.8; margin-top:.3rem;}
.wx-hours {display:flex; gap:.5rem; overflow-x:auto; padding:.2rem 0 .8rem;}
.wx-hour {flex:0 0 4.6rem; text-align:center; padding:.6rem .2rem; border-radius:12px;
  background:rgba(128,128,128,.10);}
.wx-hour.now {outline:2px solid #1a73e8;}
.wx-hour .t {opacity:.7; font-size:.8rem;} .wx-hour .icon {font-size:1.6rem; margin:.2rem 0;}
.wx-hour .temp {font-weight:700;} .wx-hour .rain {color:#1a73e8; font-size:.75rem; min-height:1em;}
.wx-week {display:grid; grid-template-columns:6.5rem 2.2rem 1fr 3.2rem 2.6rem 9rem 2.6rem; align-items:center;
  gap:.6rem; padding:.45rem .2rem; border-bottom:1px solid rgba(128,128,128,.18);}
.wx-week .icon {font-size:1.5rem;} .wx-week .desc {opacity:.75; font-size:.9rem;}
.wx-week .rain {color:#1a73e8; font-size:.85rem;} .wx-week .lo {opacity:.7; text-align:right;}
.wx-range {position:relative; height:6px; border-radius:3px; background:rgba(128,128,128,.2);}
.wx-range > div {position:absolute; height:100%; border-radius:3px;
  background:linear-gradient(90deg, #1a73e8, #e8710a);}
.wx-badge {display:inline-block; padding:.05rem .5rem; border-radius:8px; color:#111; font-size:.8rem;}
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


def _num(value, unit: str = "", prefix: str = "") -> str:
    """A rounded number with its unit, or a dash when the value is missing."""
    return "–" if value is None or pd.isna(value) else f"{prefix}{value:.0f}{unit}"


def _clock(ts) -> str:
    """HH:MM, or a dash when there is no time (e.g. no sunrise in polar night)."""
    return "–" if ts is None or pd.isna(ts) else f"{ts:%H:%M}"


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
        rain = f" · {nwp['precip']:.1f} mm" if pd.notna(nwp["precip"]) else ""
        nwp_line = f'<div class="nwp">Open-Meteo: {nwp["temp"]:.0f}°C{rain}</div>'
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


def current_hero(place: str, now: pd.Series, today: pd.Series) -> str:
    """Big 'now' card: icon, temperature, description, feels-like and today's high/low."""
    icon, text = weather_text(now["weather_code"], bool(now.get("is_day", 1)))
    return (
        f'<div class="wx-hero"><div class="icon">{icon}</div><div>'
        f'<div class="sub">{html.escape(place)} · Bây giờ, {now["time"]:%H:%M} (giờ địa phương)</div>'
        f'<div class="temp">{now["temperature_2m"]:.0f}°C</div>'
        f'<div class="desc">{text} · Cao {today["temperature_2m_max"]:.0f}° / '
        f"Thấp {today['temperature_2m_min']:.0f}°</div>"
        f'<div class="feels">Cảm giác như {now["apparent_temperature"]:.0f}°C</div></div></div>'
    )


def hour_strip(hourly: pd.DataFrame, now: pd.Timestamp, hours: int = 24) -> str:
    """Scrollable row of the next `hours` hours: time, icon, temperature and chance of rain."""
    start = now.floor("h")
    cells = []
    for t, row in hourly[hourly.index >= start].head(hours).iterrows():
        icon, text = weather_text(row["weather_code"], bool(row.get("is_day", 1)))
        rain = f"💧 {row['precipitation_probability']:.0f}%" if row["precipitation_probability"] >= 10 else ""
        label, now_class = ("Bây giờ", " now") if t == start else (f"{t:%H:%M}", "")
        cells.append(
            f'<div class="wx-hour{now_class}" title="{html.escape(text)}"><div class="t">{label}</div>'
            f'<div class="icon">{icon}</div><div class="temp">{row["temperature_2m"]:.0f}°</div>'
            f'<div class="rain">{rain}</div></div>'
        )
    return f'<div class="wx-hours">{"".join(cells)}</div>'


def hourly_chart(hourly: pd.DataFrame, now: pd.Timestamp, hours: int = 48) -> go.Figure:
    """Temperature, feels-like and chance of rain for the next `hours` hours."""
    h = hourly[hourly.index >= now.floor("h")].head(hours)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=h.index,
            y=h["precipitation_probability"],
            name="Khả năng mưa (%)",
            marker_color=RAIN_COLOR,
            opacity=0.35,
            yaxis="y2",
        )
    )
    fig.add_trace(go.Scatter(x=h.index, y=h["temperature_2m"], name="Nhiệt độ (°C)", line={"color": TEMP_COLOR}))
    fig.add_trace(
        go.Scatter(
            x=h.index, y=h["apparent_temperature"], name="Cảm giác như (°C)", line={"color": TEMP_COLOR, "dash": "dot"}
        )
    )
    fig.update_layout(
        height=300,
        margin={"t": 10, "b": 10},
        legend={"orientation": "h", "y": -0.2},
        yaxis={"title": "°C"},
        yaxis2={"title": "%", "overlaying": "y", "side": "right", "range": [0, 100], "showgrid": False},
        hovermode="x unified",
    )
    return fig


def week_rows(daily: pd.DataFrame, today: pd.Timestamp) -> str:
    """7-day list: day, icon, description, chance of rain, low-high range bar on a shared scale."""
    lo, hi = daily["temperature_2m_min"].min(), daily["temperature_2m_max"].max()
    span = max(hi - lo, 1e-6)
    rows = []
    for day, row in daily.iterrows():
        icon, text = weather_text(row["weather_code"])
        left = (row["temperature_2m_min"] - lo) / span * 100
        width = (row["temperature_2m_max"] - row["temperature_2m_min"]) / span * 100
        rain = row["precipitation_probability_max"]
        rows.append(
            f'<div class="wx-week"><div><b>{day_name(day, today)}</b><br><span class="desc">{day:%d/%m}</span></div>'
            f'<div class="icon">{icon}</div><div class="desc">{html.escape(text)}</div>'
            f'<div class="rain">{"💧 " + format(rain, ".0f") + "%" if pd.notna(rain) and rain >= 10 else ""}</div>'
            f'<div class="lo">{row["temperature_2m_min"]:.0f}°</div>'
            f'<div class="wx-range"><div style="left:{left:.0f}%; width:{max(width, 3):.0f}%"></div></div>'
            f"<div><b>{row['temperature_2m_max']:.0f}°</b></div></div>"
        )
    return "".join(rows)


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


@st.cache_data(ttl=15 * 60, show_spinner=False)
def cached_nwp_details(lat: float, lon: float):
    return fetch_nwp_details(lat, lon)


@st.cache_data(ttl=30 * 60, show_spinner=False)
def cached_air_quality(lat: float, lon: float):
    return fetch_air_quality(lat, lon)


@st.cache_data(ttl=3 * 3600, show_spinner=False)
def cached_live_forecast(city: str, cfg: dict):
    return live_forecast(city, cfg)


cfg = load_config()
st.markdown(CSS, unsafe_allow_html=True)
st.title("Dự báo thời tiết")
location, cfg, city = location_picker(cfg)
place = location.label

# ---- Now, hour by hour and the week: Open-Meteo NWP ------------------------------------------------------------
try:
    details = cached_nwp_details(location.lat, location.lon)
except Exception as exc:  # the ML section below still works without it
    details = None
    st.warning(f"Không tải được dự báo chi tiết của Open-Meteo ({type(exc).__name__}).")

if details is not None:
    now = details.current
    local_today = now["time"].normalize()
    today_row = details.daily.iloc[0]
    st.markdown(current_hero(place, now, today_row), unsafe_allow_html=True)

    c = st.columns(6)
    c[0].metric("Độ ẩm", _num(now["relative_humidity_2m"], "%"))
    wind_dir, uv = wind_direction(now["wind_direction_10m"]), uv_level(now["uv_index"])
    c[1].metric(
        "Gió",
        _num(now["wind_speed_10m"], " km/h"),
        help=" · ".join(
            part
            for part in (wind_dir and f"Hướng {wind_dir}", _num(now["wind_gusts_10m"], " km/h", "giật tới "))
            if part and part != "–"
        )
        or None,
    )
    c[2].metric("Chỉ số UV", _num(now["uv_index"]) + (f" · {uv}" if uv else ""))
    c[3].metric("Áp suất", _num(now["surface_pressure"], " hPa"))
    c[4].metric("Mặt trời mọc", _clock(today_row["sunrise"]))
    c[5].metric("Mặt trời lặn", _clock(today_row["sunset"]))
    try:
        air = cached_air_quality(location.lat, location.lon)
    except Exception:  # air quality is optional
        air = None
    aqi = None if air is None else aqi_level(air.get("us_aqi"))
    if aqi is not None:  # without an AQI value, show nothing rather than a wrong category
        level, color = aqi
        st.markdown(
            f'Chất lượng không khí: <span class="wx-badge" style="background:{color}">AQI {air["us_aqi"]:.0f} · '
            f"{level}</span> &nbsp; PM2.5 {_num(air.get('pm2_5'), ' µg/m³')} · PM10 {_num(air.get('pm10'), ' µg/m³')}",
            unsafe_allow_html=True,
        )

    st.subheader("Theo giờ")
    st.markdown(hour_strip(details.hourly, now["time"]), unsafe_allow_html=True)
    st.plotly_chart(hourly_chart(details.hourly, now["time"]), width="stretch")

    st.subheader("7 ngày tới")
    st.markdown(week_rows(details.daily, local_today), unsafe_allow_html=True)
    st.caption(f"Hiện tại, theo giờ và 7 ngày: dự báo số (NWP) của Open-Meteo, giờ địa phương ({details.timezone}).")

# ---- This project's ML model ------------------------------------------------------------------------------------
st.header("Dự báo của mô hình ML (thử nghiệm)")
st.caption(
    f"Mô hình {FORECAST_MODEL} của dự án, chỉ học từ lịch sử thời tiết của chính địa điểm này: nhiệt độ trung bình "
    f"ngày và khả năng mưa > {cfg.get('rain_threshold_mm', 1.0):g} mm/ngày, theo ngày UTC."
)
try:
    with st.spinner("Đang tải dữ liệu mới nhất và huấn luyện mô hình..."):
        weather, fc, era5_end = cached_live_forecast(city, cfg)
except Exception as exc:  # network or API errors: explain instead of a stack trace
    st.error(f"Không tải được dữ liệu cho mô hình lúc này ({type(exc).__name__}). Vui lòng thử lại sau.")
    st.stop()

today = pd.Timestamp.now(tz="UTC").normalize()
nwp = cached_nwp(location.lat, location.lon)
if details is None:  # no NWP: the ML forecast for today becomes the headline
    upcoming = fc[fc.index >= today]
    first = upcoming.iloc[0] if not upcoming.empty else fc.iloc[-1]
    first_day = upcoming.index[0] if not upcoming.empty else fc.index[-1]
    icon, desc = sky(first["rain_prob"])
    st.markdown(
        f'<div class="wx-hero"><div class="icon">{icon}</div><div>'
        f'<div class="sub">{html.escape(place)} · {day_name(first_day, today)}, {first_day:%d/%m/%Y}</div>'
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

for col, (day, row) in zip(st.columns(len(fc)), fc.iterrows(), strict=True):
    nwp_row = nwp.loc[day] if nwp is not None and day in nwp.index else None
    key = ("temp", int(row["horizon"]))
    mae = float(skill.loc[key, "error"]) if skill is not None and key in skill.index else None
    col.markdown(day_card(day, today, row["temp"], row["rain_prob"], nwp_row, mae), unsafe_allow_html=True)

st.subheader("14 ngày qua và dự báo của mô hình")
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
with st.expander(f"Dữ liệu đầu vào của mô hình (ngày gần nhất: {last_day:%d/%m})"):
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Nhiệt độ TB", f"{obs['temp']:.1f}°C")
    c2.metric("Độ ẩm", f"{obs['humidity']:.0f}%")
    c3.metric("Lượng mưa", f"{obs['precip']:.1f} mm")
    c4.metric("Gió", f"{obs['wind_speed']:.0f} km/h")
    c5.metric("Áp suất", f"{obs['pressure']:.0f} hPa")
    bias = weather.attrs.get("input_bias")
    if bias is not None and bias.abs().max() > 0:
        st.markdown(
            "Các ngày sau ERA5 lấy từ Forecast API và đã được **hiệu chỉnh độ lệch** so với ERA5 "
            f"(đo trên 30 ngày chung): nhiệt độ {-bias['temp']:+.1f}°C, độ ẩm {-bias['humidity']:+.0f}%, "
            f"gió {-bias['wind_speed']:+.1f} km/h."
        )

st.caption(
    f"Dự báo thử nghiệm của mô hình {FORECAST_MODEL} (nhiệt độ trung bình ngày; mưa = lượng mưa > "
    f"{cfg.get('rain_threshold_mm', 1.0):g} mm/ngày), ngày tính theo giờ UTC. Dữ liệu ERA5 (Open-Meteo) đến "
    f"{era5_end:%d/%m/%Y}; các ngày sau đó lấy từ Open-Meteo Forecast API. "
    "Dòng “Open-Meteo” là dự báo số (NWP) chính thức của Open-Meteo, chỉ để so sánh. Không dùng cho mục đích an toàn."
)
