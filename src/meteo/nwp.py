"""Open-Meteo numerical weather prediction (NWP) for the weather-website parts of the app (owned by Member 5).

The ML model in `meteo.forecast` only forecasts daily mean temperature and rain for the next days. Current
conditions, the hour-by-hour forecast, the 7-day outlook, sunrise/sunset, UV and air quality shown on the
forecast page come from Open-Meteo's NWP and air-quality APIs, and the page labels them as such.
All times here are local to the place (`timezone=auto`).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from meteo.data import FORECAST_URL, _get_json_with_retry

AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

CURRENT_VARS = (
    "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m,wind_direction_10m,"
    "wind_gusts_10m,surface_pressure,cloud_cover,uv_index,is_day,precipitation"
)
HOURLY_VARS = (
    "temperature_2m,apparent_temperature,precipitation_probability,precipitation,weather_code,wind_speed_10m,is_day"
)
DAILY_VARS = (
    "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,precipitation_sum,"
    "sunrise,sunset,uv_index_max,wind_speed_10m_max"
)

# WMO weather interpretation codes -> (day icon, night icon, Vietnamese description)
WEATHER_CODES: dict[int, tuple[str, str, str]] = {
    0: ("☀️", "🌙", "Trời quang"),
    1: ("🌤️", "🌙", "Ít mây"),
    2: ("⛅", "☁️", "Có mây"),
    3: ("☁️", "☁️", "Nhiều mây"),
    45: ("🌫️", "🌫️", "Sương mù"),
    48: ("🌫️", "🌫️", "Sương mù đóng băng"),
    51: ("🌦️", "🌧️", "Mưa phùn nhẹ"),
    53: ("🌦️", "🌧️", "Mưa phùn"),
    55: ("🌧️", "🌧️", "Mưa phùn dày"),
    56: ("🌧️", "🌧️", "Mưa phùn băng"),
    57: ("🌧️", "🌧️", "Mưa phùn băng dày"),
    61: ("🌦️", "🌧️", "Mưa nhỏ"),
    63: ("🌧️", "🌧️", "Mưa vừa"),
    65: ("🌧️", "🌧️", "Mưa to"),
    66: ("🌧️", "🌧️", "Mưa băng nhẹ"),
    67: ("🌧️", "🌧️", "Mưa băng"),
    71: ("🌨️", "🌨️", "Tuyết nhẹ"),
    73: ("🌨️", "🌨️", "Tuyết"),
    75: ("❄️", "❄️", "Tuyết dày"),
    77: ("🌨️", "🌨️", "Hạt tuyết"),
    80: ("🌦️", "🌧️", "Mưa rào nhẹ"),
    81: ("🌧️", "🌧️", "Mưa rào"),
    82: ("⛈️", "⛈️", "Mưa rào rất to"),
    85: ("🌨️", "🌨️", "Mưa tuyết"),
    86: ("❄️", "❄️", "Mưa tuyết dày"),
    95: ("⛈️", "⛈️", "Dông"),
    96: ("⛈️", "⛈️", "Dông kèm mưa đá"),
    99: ("⛈️", "⛈️", "Dông kèm mưa đá lớn"),
}

COMPASS = ("Bắc", "Đông Bắc", "Đông", "Đông Nam", "Nam", "Tây Nam", "Tây", "Tây Bắc")


def weather_text(code: float | int | None, is_day: bool = True) -> tuple[str, str]:
    """Icon and Vietnamese description for a WMO weather code."""
    if code is None or pd.isna(code):
        return "❔", "Không rõ"
    day, night, text = WEATHER_CODES.get(int(code), ("❔", "❔", "Không rõ"))
    return (day if is_day else night), text


def _missing(value) -> bool:
    return value is None or bool(pd.isna(value))


def wind_direction(degrees: float | None) -> str | None:
    """Where the wind comes from, as one of 8 compass points (None when the value is missing)."""
    if _missing(degrees):
        return None
    return COMPASS[int(((degrees % 360) + 22.5) // 45) % 8]


def uv_level(uv: float | None) -> str | None:
    """WHO UV index categories (None when the value is missing)."""
    if _missing(uv):
        return None
    for limit, text in ((3, "Thấp"), (6, "Trung bình"), (8, "Cao"), (11, "Rất cao")):
        if uv < limit:
            return text
    return "Cực cao"


def aqi_level(aqi: float | None) -> tuple[str, str] | None:
    """US AQI category and its standard color (None when the value is missing)."""
    if _missing(aqi):
        return None
    for limit, text, color in (
        (51, "Tốt", "#00e400"),
        (101, "Trung bình", "#ffff00"),
        (151, "Kém cho nhóm nhạy cảm", "#ff7e00"),
        (201, "Kém", "#ff0000"),
        (301, "Rất kém", "#8f3f97"),
    ):
        if aqi < limit:
            return text, color
    return "Nguy hại", "#7e0023"


@dataclass
class NwpDetails:
    current: pd.Series  # values at `current["time"]` (local)
    hourly: pd.DataFrame  # local time index
    daily: pd.DataFrame  # local date index
    timezone: str


def fetch_nwp_details(lat: float, lon: float, days: int = 7) -> NwpDetails:
    """Current conditions, hourly and daily NWP forecast for the next `days` days, in local time."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "timezone": "auto",
        "forecast_days": days,
        "current": CURRENT_VARS,
        "hourly": HOURLY_VARS,
        "daily": DAILY_VARS,
    }
    payload = _get_json_with_retry(params, max_retries=2, url=FORECAST_URL)
    current = pd.Series(payload["current"])
    current["time"] = pd.Timestamp(current["time"])
    hourly = pd.DataFrame(payload["hourly"])
    hourly.index = pd.DatetimeIndex(pd.to_datetime(hourly.pop("time")), name="time")
    daily = pd.DataFrame(payload["daily"])
    daily.index = pd.DatetimeIndex(pd.to_datetime(daily.pop("time")), name="date")
    for col in ("sunrise", "sunset"):
        daily[col] = pd.to_datetime(daily[col])
    return NwpDetails(current, hourly, daily, payload.get("timezone", "UTC"))


def fetch_air_quality(lat: float, lon: float) -> pd.Series:
    """Current US AQI, PM2.5 and PM10 (µg/m³) from the Open-Meteo air-quality API."""
    params = {"latitude": lat, "longitude": lon, "timezone": "auto", "current": "us_aqi,pm2_5,pm10"}
    return pd.Series(_get_json_with_retry(params, max_retries=2, url=AIR_QUALITY_URL)["current"])
