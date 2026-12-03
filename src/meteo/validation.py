"""Walk-forward validation with embargo gap (owned by Member 4)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from meteo.models import feature_importance, make_model


def walk_forward_splits(n: int, train_min: int, test_size: int, gap: int = 1):
    """Yield chronological (train_idx, test_idx) with an embargo of `gap` bars between them."""
    if train_min <= 0 or test_size <= 0 or gap < 0:
        raise ValueError("train_min and test_size must be > 0, and gap must be >= 0.")
    start = train_min + gap
    while start < n:
        end = min(start + test_size, n)
        yield np.arange(0, start - gap), np.arange(start, end)
        start = end


@dataclass
class WalkForwardResult:
    predictions: pd.DataFrame  # time index: y_true, y_pred (and proba for 'rain'), fold
    folds: pd.DataFrame        # per-fold diagnostics
    importance: pd.Series | None = field(default=None)


def run_walk_forward(
    model_name: str,
    task: str,
    X: pd.DataFrame,
    y: pd.Series,
    train_min: int,
    test_size: int,
    gap: int = 1,
    prob_threshold: float = 0.5,
    rain_threshold_mm: float = 1.0,
) -> WalkForwardResult:
    """Refit `model_name` in each expanding fold and generate strictly out-of-sample predictions."""
    preds, folds, imps = [], [], []
    for fold_id, (tr, te) in enumerate(walk_forward_splits(len(X), train_min, test_size, gap)):
        X_tr, y_tr = X.iloc[tr], y.iloc[tr]
        X_te, y_te = X.iloc[te], y.iloc[te]

        model = make_model(model_name, task=task, rain_threshold_mm=rain_threshold_mm).fit(X_tr, y_tr)
        if task == "rain":
            proba = model.predict_proba(X_te)[:, 1]
            y_pred = (proba >= prob_threshold).astype(int)
            frame = pd.DataFrame({"y_true": y_te, "y_pred": y_pred, "proba": proba, "fold": fold_id}, index=X_te.index)
            fold_score = float(np.mean((proba - y_te.to_numpy()) ** 2))  # Brier score
            score_name = "brier"
        else:
            y_pred = model.predict(X_te)
            frame = pd.DataFrame({"y_true": y_te, "y_pred": y_pred, "fold": fold_id}, index=X_te.index)
            fold_score = float(np.mean(np.abs(y_pred - y_te.to_numpy())))  # MAE
            score_name = "mae"

        preds.append(frame)
        folds.append(
            {
                "fold": fold_id,
                "train_end": X.index[tr[-1]],
                "test_start": X.index[te[0]],
                "test_end": X.index[te[-1]],
                "n_test": len(te),
                score_name: fold_score,
            }
        )
        imp = feature_importance(model, X.columns)
        if imp is not None:
            imps.append(imp)

    if not preds:
        raise ValueError("Not enough rows for walk-forward: reduce train_min or test_size.")
    importance = pd.DataFrame(imps).mean().sort_values(ascending=False) if imps else None
    return WalkForwardResult(pd.concat(preds), pd.DataFrame(folds), importance)
