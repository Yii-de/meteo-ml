"""Multi-horizon weather labels and dataset alignment (owned by Member 2)."""

from __future__ import annotations

import pandas as pd


def _check_horizon(horizon: int) -> int:
    """Reject non-positive horizons: `h <= 0` would leak the current (or a past) bar into `y`."""
    horizon = int(horizon)
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1 (got {horizon}); h <= 0 leaks the observed bar into the label.")
    return horizon


def forward_temp(temp: pd.Series, horizon: int = 1) -> pd.Series:
    """Temperature `horizon` bars ahead (T_{t+horizon}). NaN for the last `horizon` rows."""
    return temp.shift(-_check_horizon(horizon))


def rain_label(precip: pd.Series, threshold_mm: float = 1.0, horizon: int = 1) -> pd.Series:
    """1 if precipitation at t+horizon > threshold_mm, else 0; NaN when future bar is unknown."""
    future_precip = precip.shift(-_check_horizon(horizon))
    return (future_precip > threshold_mm).astype(float).where(future_precip.notna())


def forward_precip_sum(precip: pd.Series, horizon: int = 1) -> pd.Series:
    """Total precipitation accumulated over the next `horizon` bars (t+1 ... t+horizon).

    Used by EDA / error analysis (rain intensity), not by the pipeline labels.
    """
    horizon = _check_horizon(horizon)
    # rolling(h).sum() at j is sum(t in [j-h+1, j]); shifting by -h moves it to sum(t in [j+1, j+h]).
    return precip.rolling(horizon, min_periods=horizon).sum().shift(-horizon)


def make_dataset(
    features: pd.DataFrame,
    weather: pd.DataFrame,
    task: str = "rain",
    horizon: int = 1,
    rain_threshold_mm: float = 1.0,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Align causal features X, target y, and baseline reference series (`current_obs`).

    Returns
    -------
    X : pd.DataFrame
        Feature matrix with no NaNs.
    y : pd.Series
        Target at t + horizon (float for 'temp', int {0, 1} for 'rain').
    current_obs : pd.Series
        Current observation at time t (`temp` for 'temp' task, binary rain indicator at t for 'rain'),
        used by the Persistence baseline.
    """
    horizon = _check_horizon(horizon)
    if task == "temp":
        y = forward_temp(weather["temp"], horizon=horizon).rename("y")
        current = weather["temp"].rename("current_obs")
    elif task == "rain":
        y = rain_label(weather["precip"], threshold_mm=rain_threshold_mm, horizon=horizon).rename("y")
        current = (weather["precip"] > rain_threshold_mm).astype(float).rename("current_obs")
    else:
        raise ValueError(f"Unknown task: {task}. Expected 'temp' or 'rain'.")

    data = pd.concat([features, y, current], axis=1).dropna()
    target = data["y"].astype(int) if task == "rain" else data["y"].astype(float)
    return data[features.columns], target, data["current_obs"]
