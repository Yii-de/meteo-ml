"""Error analysis of walk-forward predictions: by month, by season and reliability bins (owned by Member 2).

All helpers take `WalkForwardResult.predictions` (time index; columns `y_true`, `y_pred`, `fold`, plus
`proba` for `task="rain"`) and return small tidy DataFrames that the dashboard and the calibration work
can consume directly.

Rules followed here:

- **Design period only.** Pass `holdout_start` (`config.yaml`) and any prediction at or after it raises
  `ValueError`, so an analysis can never silently touch the holdout.
- **Metrics are reused, not re-implemented.** `meteo.metrics` stays the single source of truth; this module
  imports from it and `metrics.py` never imports from here.
- **Calendar months come from the index as given.** `data.py` builds a UTC index, so months are UTC months.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from meteo.metrics import classification_metrics, regression_metrics

__all__ = [
    "CITY_REGION",
    "RAINY_MONTHS",
    "assert_design_only",
    "error_by_month",
    "error_by_season",
    "expected_calibration_error",
    "region_of",
    "reliability_bins",
    "season_labels",
]

#: Climatological region of each configured city (Bac / Trung / Nam).
CITY_REGION: dict[str, str] = {
    "hanoi": "north",
    "danang": "central",
    "hcmc": "south",
    "dalat": "south",  # Central Highlands share the southern (May-Nov) monsoon regime
}

#: Rainy-season months per region. Everything else is the dry season.
#: North: summer monsoon May-Oct. Central: autumn-winter rains Sep-Dec. South: May-Nov.
RAINY_MONTHS: dict[str, frozenset[int]] = {
    "north": frozenset({5, 6, 7, 8, 9, 10}),
    "central": frozenset({9, 10, 11, 12}),
    "south": frozenset({5, 6, 7, 8, 9, 10, 11}),
}

_REQUIRED = ("y_true", "y_pred")


def region_of(city: str) -> str:
    """Region (`north` / `central` / `south`) of a configured city key such as `"hanoi"`."""
    try:
        return CITY_REGION[city]
    except KeyError:
        raise ValueError(
            f"Unknown city {city!r}. Known: {sorted(CITY_REGION)}; or pass `region=` explicitly."
        ) from None


def assert_design_only(predictions: pd.DataFrame, holdout_start: str | pd.Timestamp | None) -> None:
    """Raise `ValueError` if any prediction is at or after `holdout_start` (UTC). No-op when `None`."""
    if holdout_start is None or predictions.empty:
        return
    cutoff = pd.Timestamp(holdout_start)
    cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")
    index = predictions.index
    last = index.max()
    last = last.tz_localize("UTC") if last.tzinfo is None else last.tz_convert("UTC")
    if last >= cutoff:
        raise ValueError(f"Predictions reach {last} which is not before holdout_start={cutoff}; analyse Design only.")


def _check(predictions: pd.DataFrame, task: str, holdout_start) -> None:
    if task not in ("temp", "rain"):
        raise ValueError(f"Unsupported task: {task!r}. Expected 'temp' or 'rain'.")
    needed = (*_REQUIRED, "proba") if task == "rain" else _REQUIRED
    missing = [c for c in needed if c not in predictions.columns]
    if missing:
        raise ValueError(f"predictions is missing column(s) {missing} required for task={task!r}.")
    if not isinstance(predictions.index, pd.DatetimeIndex):
        raise ValueError("predictions must have a DatetimeIndex.")
    assert_design_only(predictions, holdout_start)


def _group_metrics(group: pd.DataFrame, task: str, threshold: float) -> dict[str, float]:
    out: dict[str, float] = {"n": int(len(group))}
    if task == "rain":
        y = group["y_true"].astype(int)
        proba = group["proba"].astype(float)
        out.update(classification_metrics(y, proba, threshold=threshold))
        out["mean_proba"] = float(proba.mean())
    else:
        out.update(regression_metrics(group["y_true"].astype(float), group["y_pred"].astype(float)))
    return out


def _grouped_table(
    predictions: pd.DataFrame, keys: pd.Index | pd.Series | np.ndarray, name: str, task: str, threshold: float
) -> pd.DataFrame:
    rows = {k: _group_metrics(g, task, threshold) for k, g in predictions.groupby(keys, sort=True)}
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = name
    return table


def error_by_month(
    predictions: pd.DataFrame,
    task: str,
    *,
    threshold: float = 0.5,
    holdout_start: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Metrics per calendar month (1-12; months with no predictions are omitted).

    Columns: `n`, then `mae, rmse, bias` for `task="temp"` or
    `brier, pr_auc, csi, accuracy, rain_rate, mean_proba` for `task="rain"`.
    """
    _check(predictions, task, holdout_start)
    return _grouped_table(predictions, predictions.index.month, "month", task, threshold)


def season_labels(index: pd.DatetimeIndex, *, city: str | None = None, region: str | None = None) -> pd.Series:
    """`"rainy"` / `"dry"` label for each timestamp, by the regional monsoon calendar."""
    if (city is None) == (region is None):
        raise ValueError("Pass exactly one of `city` or `region`.")
    reg = region_of(city) if city is not None else region
    if reg not in RAINY_MONTHS:
        raise ValueError(f"Unknown region {reg!r}. Expected one of {sorted(RAINY_MONTHS)}.")
    rainy = RAINY_MONTHS[reg]
    return pd.Series(np.where(index.month.isin(rainy), "rainy", "dry"), index=index, name="season")


def error_by_season(
    predictions: pd.DataFrame,
    task: str,
    *,
    city: str | None = None,
    region: str | None = None,
    threshold: float = 0.5,
    holdout_start: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Metrics for the rainy and the dry season of the city's region (see `RAINY_MONTHS`).

    Give either `city` (a key of `CITY_REGION`) or `region` (`north` / `central` / `south`).
    """
    _check(predictions, task, holdout_start)
    season = season_labels(predictions.index, city=city, region=region)
    return _grouped_table(predictions, season.to_numpy(), "season", task, threshold)


def reliability_bins(
    predictions: pd.DataFrame,
    *,
    n_bins: int = 10,
    holdout_start: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Reliability (calibration) table of the rain probability on `n_bins` equal-width bins of [0, 1].

    Bins are `[lo, hi)` except the last, which is `[lo, 1]` so that `proba == 1.0` is counted.
    Empty bins are kept (`n == 0`, `NaN` statistics) so every row maps to a fixed x-position.

    Columns: `lower`, `upper`, `n`, `mean_proba` (mean forecast), `observed_freq` (observed rain
    frequency) and `gap = observed_freq - mean_proba` (> 0 means the model under-forecasts rain).
    The index is the 0-based bin id.
    """
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1.")
    _check(predictions, "rain", holdout_start)
    proba = predictions["proba"].to_numpy(dtype=float)
    y = predictions["y_true"].to_numpy(dtype=float)
    if np.isnan(proba).any() or ((proba < 0) | (proba > 1)).any():
        raise ValueError("proba must be finite and within [0, 1].")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ids = np.minimum(np.searchsorted(edges, proba, side="right") - 1, n_bins - 1)
    frame = pd.DataFrame({"bin": ids, "proba": proba, "y": y})
    grouped = frame.groupby("bin")
    stats = pd.DataFrame(
        {"n": grouped.size(), "mean_proba": grouped["proba"].mean(), "observed_freq": grouped["y"].mean()}
    ).reindex(range(n_bins))
    stats["n"] = stats["n"].fillna(0).astype(int)
    stats.insert(0, "upper", edges[1:])
    stats.insert(0, "lower", edges[:-1])
    stats["gap"] = stats["observed_freq"] - stats["mean_proba"]
    stats.index.name = "bin"
    return stats


def expected_calibration_error(bins: pd.DataFrame) -> float:
    """Expected Calibration Error: sample-weighted mean of `|observed_freq - mean_proba|` over bins."""
    filled = bins[bins["n"] > 0]
    total = filled["n"].sum()
    if total == 0:
        return float("nan")
    return float((filled["n"] * filled["gap"].abs()).sum() / total)
