"""Meteorological forecast metrics (owned by Member 4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    roc_auc_score,
    root_mean_squared_error,
)


def skill_score(model_mse: float, baseline_mse: float) -> float:
    """Skill score = 1 - MSE_model / MSE_baseline (positive means better than baseline)."""
    if baseline_mse <= 0:
        return float("nan")
    return float(1.0 - model_mse / baseline_mse)


def critical_success_index(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> float:
    """Threat Score / CSI = TP / (TP + FP + FN), standard verification metric for rain events."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    denom = tp + fp + fn
    return float(tp / denom) if denom > 0 else float("nan")


def regression_metrics(
    y_true: pd.Series,
    y_pred: pd.Series,
    baseline_pred: pd.Series | None = None,
    *,
    clim_pred: pd.Series | None = None,
    pers_pred: pd.Series | None = None,
) -> dict[str, float]:
    """MAE, RMSE, bias, and optional MSE skill scores against Climatology and Persistence."""
    err = y_pred - y_true
    rmse = float(root_mean_squared_error(y_true, y_pred))
    mse = rmse**2
    out: dict[str, float] = {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": rmse,
        "bias": float(err.mean()),
    }
    if baseline_pred is not None:
        base_mse = float(np.mean((baseline_pred - y_true) ** 2))
        out["skill_score"] = skill_score(mse, base_mse)
    clim = baseline_pred if clim_pred is None else clim_pred
    if clim is not None:
        clim_mse = float(np.mean((clim - y_true) ** 2))
        out["skill_vs_clim"] = skill_score(mse, clim_mse)
    if pers_pred is not None:
        pers_mse = float(np.mean((pers_pred - y_true) ** 2))
        out["skill_vs_pers"] = skill_score(mse, pers_mse)
    return out


def classification_metrics(
    y_true: pd.Series,
    proba: pd.Series,
    threshold: float | pd.Series | np.ndarray = 0.5,
    baseline_proba: pd.Series | None = None,
    *,
    y_pred: pd.Series | np.ndarray | None = None,
    clim_proba: pd.Series | None = None,
    pers_proba: pd.Series | None = None,
) -> dict[str, float]:
    """Brier score, log loss, ROC/PR-AUC, CSI, accuracy, and Brier Skill Scores vs baselines."""
    pred = (
        np.asarray(y_pred, dtype=int)
        if y_pred is not None
        else (np.asarray(proba, dtype=float) >= np.asarray(threshold, dtype=float)).astype(int)
    )
    brier = float(brier_score_loss(y_true, proba))
    has_both_classes = y_true.nunique() > 1
    pr_auc = float(average_precision_score(y_true, proba)) if has_both_classes else float("nan")
    roc_auc = float(roc_auc_score(y_true, proba)) if has_both_classes else float("nan")
    clipped = np.clip(np.asarray(proba, dtype=float), 1e-15, 1.0 - 1e-15)
    ce_loss = float(log_loss(y_true, clipped, labels=[0, 1]))
    out: dict[str, float] = {
        "brier": brier,
        "log_loss": ce_loss,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "csi": critical_success_index(y_true, pred),
        "accuracy": float(accuracy_score(y_true, pred)),
        "rain_rate": float(y_true.mean()),
    }
    if baseline_proba is not None:
        base_brier = float(brier_score_loss(y_true, baseline_proba))
        out["brier_skill_score"] = skill_score(brier, base_brier)
    clim = baseline_proba if clim_proba is None else clim_proba
    if clim is not None:
        clim_brier = float(brier_score_loss(y_true, clim))
        out["skill_vs_clim"] = skill_score(brier, clim_brier)
    if pers_proba is not None:
        pers_brier = float(brier_score_loss(y_true, pers_proba))
        out["skill_vs_pers"] = skill_score(brier, pers_brier)
    return out
