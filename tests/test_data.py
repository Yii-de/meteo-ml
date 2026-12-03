import pandas as pd

from meteo.contracts import WEATHER_COLUMNS
from meteo.data import drop_incomplete_periods, validate_weather_frame
from tests.helpers import synthetic_weather


def test_validate_weather_frame_normalizes_columns_and_utc():
    df = synthetic_weather(n=20)
    shuffled = df[list(reversed(WEATHER_COLUMNS))].copy()
    shuffled.index = shuffled.index.tz_localize(None)
    validated = validate_weather_frame(shuffled)
    assert list(validated.columns) == list(WEATHER_COLUMNS)
    assert str(validated.index.tz) == "UTC"


def test_drop_incomplete_periods_removes_open_trailing_bar():
    df = synthetic_weather(n=5, freq="D")
    # Last bar starts at 2022-01-05 00:00 UTC and closes at 2022-01-06 00:00 UTC.
    now = pd.Timestamp("2022-01-05T12:00:00Z")
    trimmed = drop_incomplete_periods(df, timeframe="1d", now=now)
    assert len(trimmed) == 4
    assert trimmed.index[-1] == pd.Timestamp("2022-01-04T00:00:00Z")
