"""Walk-forward validation with embargo gap (owned by Member 4)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from meteo.metrics import critical_success_index
from meteo.models import CalibratedRainClassifier, feature_importance, make_model

_DEFAULT_THRESHOLD_GRID = np.round(np.linspace(0.05, 0.95, 19), 4)


def train_tail_split(
    train_idx: np.ndarray,
    val_frac: float = 0.2,
    gap: int = 0,
    min_train: int = 1,
    min_val: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Split a chronological training index into `(fit_idx, val_idx)` using its tail.

    Shared helper for fold-internal threshold tuning (Member 4) and probability calibration
    (Member 3), ensuring both evaluate on the exact same held-out tail with an embargo `gap`.
    """
    if not 0.0 < val_frac < 1.0:
        raise ValueError("val_frac must lie strictly in (0, 1).")
    if gap < 0 or min_train < 1 or min_val < 1:
        raise ValueError("gap must be >= 0, and min_train / min_val must be >= 1.")

    idx = np.asarray(train_idx)
    val_size = max(min_val, int(len(idx) * val_frac))
    fit_end = len(idx) - val_size - gap
    if fit_end < min_train:
        raise ValueError(
            f"Training fold of length {len(idx)} is too small for val_size={val_size}, "
            f"gap={gap}, and min_train={min_train}."
        )
    return idx[:fit_end], idx[len(idx) - val_size :]


def _f1_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    denom = 2 * tp + fp + fn
    return float((2 * tp) / denom) if denom > 0 else float("nan")


def select_prob_threshold(
    y_true: pd.Series | np.ndarray,
    proba: pd.Series | np.ndarray,
    metric: str = "csi",
    grid: np.ndarray | None = None,
    default: float = 0.5,
) -> float:
    """Pick the probability threshold on `grid` maximizing `metric` (`'csi'` or `'f1'`).

    Ties break toward `default`; falls back to `default` when no threshold yields a finite score.
    """
    if metric not in ("csi", "f1"):
        raise ValueError(f"Unsupported threshold metric {metric!r}; expected 'csi' or 'f1'.")

    candidates = _DEFAULT_THRESHOLD_GRID if grid is None else np.asarray(grid, dtype=float)
    if candidates.size == 0 or np.any((candidates <= 0.0) | (candidates >= 1.0) | ~np.isfinite(candidates)):
        raise ValueError("grid must be non-empty with values strictly in (0, 1).")

    yt = np.asarray(y_true, dtype=int)
    p = np.asarray(proba, dtype=float)
    scorer = critical_success_index if metric == "csi" else _f1_score

    best_key: tuple[float, float] | None = None
    best_thr = float(default)
    for thr in candidates:
        t = float(thr)
        score = scorer(yt, (p >= t).astype(int))
        if np.isnan(score):
            continue
        key = (score, -abs(t - default))
        if best_key is None or key > best_key:
            best_key = key
            best_thr = t
    return best_thr


def walk_forward_splits(
    n: int,
    train_min: int,
    test_size: int,
    gap: int = 1,
    window_type: str = "expanding",
    horizon: int | None = None,
):
    """Yield chronological `(train_idx, test_idx)` with an embargo of `gap` bars between them."""
    if train_min <= 0 or test_size <= 0 or gap < 0:
        raise ValueError("train_min and test_size must be > 0, and gap must be >= 0.")
    if window_type not in ("expanding", "sliding"):
        raise ValueError(f"Unsupported window_type {window_type!r}; expected 'expanding' or 'sliding'.")
    if horizon is not None and gap < horizon:
        raise ValueError(f"gap ({gap}) must be >= horizon ({horizon}) to prevent label overlap leakage.")

    start = train_min + gap
    while start < n:
        end = min(start + test_size, n)
        train_end = start - gap
        train_start = 0 if window_type == "expanding" else train_end - train_min
        yield np.arange(train_start, train_end), np.arange(start, end)
        start = end


@dataclass
class WalkForwardResult:
    predictions: pd.DataFrame  # time index: y_true, y_pred (plus proba, threshold for 'rain'), fold
    folds: pd.DataFrame  # per-fold diagnostics
    importance: pd.Series | None = field(default=None)


def _make_fold_model(model_name: str, task: str, rain_threshold_mm: float, gap: int, val_frac: float):
    """`make_model`, with any tail calibration using the fold's own embargo and tail size.

    Keeps calibration on the same tail as threshold tuning, and its embargo >= horizon.
    """
    model = make_model(model_name, task=task, rain_threshold_mm=rain_threshold_mm)
    if isinstance(model, CalibratedRainClassifier):
        model.set_params(gap=gap, val_frac=val_frac)
    return model


def _resolve_fold_threshold(
    model_name: str,
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    prob_threshold: float | str,
    rain_threshold_mm: float,
    gap: int,
    val_frac: float,
    threshold_metric: str,
) -> float:
    if prob_threshold != "auto":
        return float(prob_threshold)
    fit_idx, val_idx = train_tail_split(np.arange(len(X_tr)), val_frac=val_frac, gap=gap)
    y_fit = y_tr.iloc[fit_idx]
    if y_fit.nunique() < 2:
        return 0.5
    tail_model = _make_fold_model(model_name, "rain", rain_threshold_mm, gap, val_frac)
    tail_model.fit(X_tr.iloc[fit_idx], y_fit)
    val_proba = tail_model.predict_proba(X_tr.iloc[val_idx])[:, 1]
    return select_prob_threshold(y_tr.iloc[val_idx], val_proba, metric=threshold_metric)


def run_walk_forward(
    model_name: str,
    task: str,
    X: pd.DataFrame,
    y: pd.Series,
    train_min: int,
    test_size: int,
    gap: int = 1,
    prob_threshold: float | str = 0.5,
    rain_threshold_mm: float = 1.0,
    window_type: str = "expanding",
    horizon: int | None = None,
    threshold_metric: str = "csi",
    val_frac: float = 0.2,
) -> WalkForwardResult:
    """Refit `model_name` in each walk-forward fold and generate strictly out-of-sample predictions."""
    if isinstance(prob_threshold, str):
        if prob_threshold != "auto":
            raise ValueError(f"Unsupported prob_threshold {prob_threshold!r}; expected 'auto' or float in (0, 1).")
        if threshold_metric not in ("csi", "f1"):
            raise ValueError(f"Unsupported threshold_metric {threshold_metric!r}; expected 'csi' or 'f1'.")
    elif isinstance(prob_threshold, bool) or not 0.0 < float(prob_threshold) < 1.0:
        raise ValueError("prob_threshold must lie strictly in (0, 1) or equal 'auto'.")

    preds, folds, imps = [], [], []
    for fold_id, (tr, te) in enumerate(
        walk_forward_splits(len(X), train_min, test_size, gap, window_type=window_type, horizon=horizon)
    ):
        X_tr, y_tr = X.iloc[tr], y.iloc[tr]
        X_te, y_te = X.iloc[te], y.iloc[te]

        fold_thr: float | None = None
        if task == "rain":
            fold_thr = _resolve_fold_threshold(
                model_name, X_tr, y_tr, prob_threshold, rain_threshold_mm, gap, val_frac, threshold_metric
            )

        model = _make_fold_model(model_name, task, rain_threshold_mm, gap, val_frac).fit(X_tr, y_tr)
        if task == "rain":
            assert fold_thr is not None
            proba = model.predict_proba(X_te)[:, 1]
            y_pred = (proba >= fold_thr).astype(int)
            frame = pd.DataFrame(
                {"y_true": y_te, "y_pred": y_pred, "proba": proba, "threshold": fold_thr, "fold": fold_id},
                index=X_te.index,
            )
            fold_score = float(np.mean((proba - y_te.to_numpy()) ** 2))  # Brier score
            score_name = "brier"
        else:
            y_pred = model.predict(X_te)
            frame = pd.DataFrame({"y_true": y_te, "y_pred": y_pred, "fold": fold_id}, index=X_te.index)
            fold_score = float(np.mean(np.abs(y_pred - y_te.to_numpy())))  # MAE
            score_name = "mae"

        preds.append(frame)
        fold_row: dict[str, object] = {
            "fold": fold_id,
            "train_end": X.index[tr[-1]],
            "test_start": X.index[te[0]],
            "test_end": X.index[te[-1]],
            "n_test": len(te),
            score_name: fold_score,
        }
        if fold_thr is not None:
            fold_row["threshold"] = fold_thr
        folds.append(fold_row)
        imp = feature_importance(model, X.columns)
        if imp is not None:
            imps.append(imp)

    if not preds:
        raise ValueError("Not enough rows for walk-forward: reduce train_min or test_size.")
    importance = pd.DataFrame(imps).mean().sort_values(ascending=False) if imps else None
    return WalkForwardResult(pd.concat(preds), pd.DataFrame(folds), importance)
