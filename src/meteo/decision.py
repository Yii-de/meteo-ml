"""Cost-Loss decision evaluation for rain probability forecasts (owned by Member 4).

In meteorology, a decision-maker pays preventive cost C whenever an action is taken
(e.g., covering crops, carrying gear) and suffers loss L if rain occurs without action.
The optimal Bayes action triggers when forecast probability p >= C / L.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

DEFAULT_COST_LOSS_RATIOS: tuple[float, ...] = tuple(round(0.05 * i, 2) for i in range(1, 20))


def expected_expense(y_true: pd.Series | np.ndarray, proba: pd.Series | np.ndarray, cost_loss_ratio: float) -> float:
    """Normalized expected expense per period (L = 1, C = cost_loss_ratio)."""
    if not 0.0 < cost_loss_ratio < 1.0:
        raise ValueError("cost_loss_ratio must lie strictly in (0, 1).")
    yt = np.asarray(y_true, dtype=int)
    p = np.asarray(proba, dtype=float)
    action = p >= cost_loss_ratio
    cost = np.where(action, cost_loss_ratio, np.where(yt == 1, 1.0, 0.0))
    return float(np.mean(cost))


def economic_value(
    y_true: pd.Series | np.ndarray,
    proba: pd.Series | np.ndarray,
    climatology_rate: float,
    cost_loss_ratio: float,
) -> float:
    """Richardson Economic Value: 1 is a perfect forecast, <= 0 means no better than climatology."""
    yt = np.asarray(y_true, dtype=int)
    e_clim = min(cost_loss_ratio, climatology_rate)
    e_perf = float(np.mean(yt) * cost_loss_ratio)
    denom = e_clim - e_perf
    if denom <= 0:
        return float("nan")
    e_model = expected_expense(yt, proba, cost_loss_ratio)
    return float((e_clim - e_model) / denom)


def cost_loss_curve(
    y_true: pd.Series | np.ndarray,
    proba: pd.Series | np.ndarray,
    climatology_rate: float | None = None,
    ratios: Iterable[float] = DEFAULT_COST_LOSS_RATIOS,
) -> pd.DataFrame:
    """Evaluate expected expense and Richardson Economic Value across `cost_loss_ratio` values."""
    ratio_list = [float(r) for r in ratios]
    if not ratio_list:
        raise ValueError("ratios must not be empty.")
    yt = np.asarray(y_true, dtype=int)
    p = np.asarray(proba, dtype=float)
    clim = float(np.mean(yt)) if climatology_rate is None else float(climatology_rate)
    rows = [
        {
            "cost_loss_ratio": r,
            "expected_expense": expected_expense(yt, p, r),
            "economic_value": economic_value(yt, p, clim, r),
        }
        for r in ratio_list
    ]
    return pd.DataFrame(rows)
