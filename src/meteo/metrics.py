"""Meteorological forecast metrics (owned by Member 4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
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
) -> dict[str, float]:
    """MAE, RMSE, bias, and optional MSE skill score against a reference baseline."""
    err = y_pred - y_true
    rmse = float(root_mean_squared_error(y_true, y_pred))
    out: dict[str, float] = {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": rmse,
        "bias": float(err.mean()),
    }
    if baseline_pred is not None:
        base_mse = float(np.mean((baseline_pred - y_true) ** 2))
        out["skill_score"] = skill_score(rmse**2, base_mse)
    return out


def classification_metrics(
    y_true: pd.Series,
    proba: pd.Series,
    threshold: float = 0.5,
    baseline_proba: pd.Series | None = None,
) -> dict[str, float]:
    """Brier score, PR-AUC, CSI, accuracy, and Brier Skill Score for rain probability."""
    pred = (proba >= threshold).astype(int)
    brier = float(brier_score_loss(y_true, proba))
    pr_auc = float(average_precision_score(y_true, proba)) if y_true.nunique() > 1 else float("nan")
    out: dict[str, float] = {
        "brier": brier,
        "pr_auc": pr_auc,
        "csi": critical_success_index(y_true, pred),
        "accuracy": float(accuracy_score(y_true, pred)),
        "rain_rate": float(y_true.mean()),
    }
    if baseline_proba is not None:
        base_brier = float(brier_score_loss(y_true, baseline_proba))
        out["brier_skill_score"] = skill_score(brier, base_brier)
    return out
