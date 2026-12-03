"""Shared data contracts, column schemas, and task constants for all 5 team modules."""

from __future__ import annotations

WEATHER_COLUMNS: tuple[str, ...] = (
    "temp",        # 2m air temperature (deg C)
    "humidity",    # 2m relative humidity (%)
    "dew_point",   # 2m dew point temperature (deg C)
    "pressure",    # surface pressure (hPa)
    "precip",      # precipitation sum over the bar (mm)
    "wind_speed",  # 10m wind speed (km/h)
    "wind_dir",    # 10m wind direction (degrees, 0-360)
    "radiation",   # shortwave solar radiation (MJ/m^2 for 1d, W/m^2 for 1h)
)

TASKS: tuple[str, ...] = ("temp", "rain")
TIMEFRAMES: tuple[str, ...] = ("1d", "1h")
PERIODS_PER_YEAR: dict[str, int] = {"1d": 365, "1h": 365 * 24}
