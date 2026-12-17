"""Model-evaluation helpers shared by the Streamlit dashboard and the web API (owned by Member 5)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from meteo.pipeline import BASELINES

PRIMARY_ERROR = {"temp": "mae", "rain": "brier"}  # lower is better


def default_model(summary: pd.DataFrame, task: str) -> str:
    """Best non-baseline model by the primary error (MAE for temp, Brier for rain); else the first row."""
    col = PRIMARY_ERROR[task]
    candidates = summary.drop(index=[b for b in BASELINES if b in summary.index])
    if candidates.empty or col not in candidates:
        return summary.index[0]
    return candidates[col].idxmin()


def fold_metrics(exps: dict, task: str) -> pd.DataFrame:
    """Per-fold error (MAE for temp, Brier for rain) and MSE/Brier skill vs Climatology for every model.

    All models share the same walk-forward splits, so fold `k` covers the same test window for each of them.
    """
    clim = exps["climatology"].wf.predictions if "climatology" in exps else None
    rows = []
    for name, exp in exps.items():
        p = exp.wf.predictions
        fc = p["proba"] if task == "rain" else p["y_pred"]
        sq = (fc - p["y_true"]) ** 2
        if clim is not None and name != "climatology":
            clim_fc = (clim["proba"] if task == "rain" else clim["y_pred"]).reindex(p.index)
            clim_sq = (clim_fc - p["y_true"]) ** 2
        else:
            clim_sq = pd.Series(np.nan, index=p.index)
        for fold, idx in p.groupby("fold").groups.items():
            err = sq.loc[idx].mean() if task == "rain" else (fc.loc[idx] - p.loc[idx, "y_true"]).abs().mean()
            base = clim_sq.loc[idx].mean()
            skill = 1.0 - sq.loc[idx].mean() / base if base > 0 else np.nan
            rows.append(
                {"model": name, "fold": int(fold), "test_start": idx.min(), "error": err, "skill_vs_clim": skill}
            )
    return pd.DataFrame(rows)
