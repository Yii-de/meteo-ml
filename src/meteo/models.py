"""Meteorological baselines and ML models (owned by Member 3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODEL_NAMES: dict[str, tuple[str, ...]] = {
    "temp": ("persistence", "climatology", "linear", "lightgbm"),
    "rain": ("persistence", "climatology", "linear", "lightgbm"),
}

# Chosen on the design period (Hanoi and Da Nang, 1d). Change them only from design-period results.
CLIMATOLOGY_WINDOW_DAYS = 15  # half-width: each day averages the training days within +/- this many days
# "sigmoid" (Platt), "isotonic" or None, for linear and lightgbm. Off: both raised the Brier score.
RAIN_CALIBRATION: str | None = None
CALIBRATION_GAP = 24  # embargo in bars between fit and calibration tail: the largest default horizon
LGBM_PARAMS: dict[str, float] = dict(
    n_estimators=200,
    learning_rate=0.03,
    num_leaves=15,
    max_depth=4,
    min_child_samples=30,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
)
LGBM_RAIN_PARAMS: dict[str, float] = dict(num_leaves=7, max_depth=3)  # overrides for task='rain'

_DAYS_IN_CYCLE = 366
_PROBA_EPS = 1e-6


class PersistenceRegressor(BaseEstimator, RegressorMixin):
    """Predict tomorrow's temperature equals today's temperature (`temp_lag0`)."""

    def __init__(self, col: str = "temp_lag0") -> None:
        self.col = col

    def fit(self, X: pd.DataFrame, y: pd.Series) -> PersistenceRegressor:
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X[self.col].to_numpy(dtype=float)


class PersistenceClassifier(BaseEstimator, ClassifierMixin):
    """Predict rain probability from current wet/dry state (`precip_lag0 > threshold`)."""

    def __init__(self, col: str = "precip_lag0", threshold_mm: float = 1.0) -> None:
        self.col = col
        self.threshold_mm = threshold_mm

    def fit(self, X: pd.DataFrame, y: pd.Series) -> PersistenceClassifier:
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        wet = (X[self.col].to_numpy(dtype=float) > self.threshold_mm).astype(float)
        # Keep slight uncertainty (0.05 / 0.95) so log-loss / Brier stay finite.
        p = np.where(wet > 0, 0.95, 0.05)
        return np.column_stack([1.0 - p, p])


class ClimatologyBaseline(BaseEstimator):
    """Training-data mean per (day of year, hour), smoothed over neighbouring days.

    The window is circular, so the first days of January also use the last days of December.
    `window_days=0` gives the unsmoothed (day of year, hour) mean.
    """

    def __init__(self, task: str = "temp", window_days: int = CLIMATOLOGY_WINDOW_DAYS) -> None:
        self.task = task
        self.window_days = window_days

    def fit(self, X: pd.DataFrame, y: pd.Series) -> ClimatologyBaseline:
        if not isinstance(X.index, pd.DatetimeIndex):
            raise TypeError("ClimatologyBaseline requires a DatetimeIndex.")
        if not 0 <= self.window_days < _DAYS_IN_CYCLE // 2:
            raise ValueError(f"window_days must be in [0, {_DAYS_IN_CYCLE // 2}).")
        values = np.asarray(y, dtype=float)
        self.global_mean_ = float(np.mean(values))

        total = np.zeros((_DAYS_IN_CYCLE, 24))
        count = np.zeros((_DAYS_IN_CYCLE, 24))
        slot = (X.index.day_of_year.to_numpy() - 1, X.index.hour.to_numpy())
        np.add.at(total, slot, values)
        np.add.at(count, slot, 1.0)
        shifts = range(-self.window_days, self.window_days + 1)
        total = sum(np.roll(total, k, axis=0) for k in shifts)
        count = sum(np.roll(count, k, axis=0) for k in shifts)
        self.table_ = np.divide(total, count, out=np.full_like(total, self.global_mean_), where=count > 0)
        if self.task == "rain":
            self.classes_ = np.array([0, 1])
        return self

    def _lookup(self, X: pd.DataFrame) -> np.ndarray:
        return self.table_[X.index.day_of_year.to_numpy() - 1, X.index.hour.to_numpy()]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        vals = self._lookup(X)
        if self.task == "rain":
            return (vals >= 0.5).astype(int)
        return vals

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.task != "rain":
            raise AttributeError("predict_proba is only supported for task='rain'.")
        p = np.clip(self._lookup(X), 1e-4, 1.0 - 1e-4)
        return np.column_stack([1.0 - p, p])


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, _PROBA_EPS, 1.0 - _PROBA_EPS)
    return np.log(p / (1.0 - p)).reshape(-1, 1)


class CalibratedRainClassifier(BaseEstimator, ClassifierMixin):
    """Calibrate a rain classifier on the chronological tail of its training data.

    The base model is fit on the head of the training fold and the calibrator on the tail, with an
    embargo of `gap` bars between them (`validation.train_tail_split`). If the fold is too short, or
    either part holds a single class, the base model is fit on the whole fold without calibration
    (`calibrator_` is None).
    """

    def __init__(self, estimator, method: str = "sigmoid", val_frac: float = 0.2, gap: int = CALIBRATION_GAP) -> None:
        self.estimator = estimator
        self.method = method
        self.val_frac = val_frac
        self.gap = gap

    def fit(self, X: pd.DataFrame, y: pd.Series) -> CalibratedRainClassifier:
        # Imported here because `validation` imports this module.
        from meteo.validation import train_tail_split

        if self.method not in ("sigmoid", "isotonic"):
            raise ValueError(f"Unknown calibration method {self.method!r}; expected 'sigmoid' or 'isotonic'.")
        self.classes_ = np.array([0, 1])
        self.calibrator_ = None
        labels = np.asarray(y, dtype=int)
        try:
            head, tail = train_tail_split(np.arange(len(X)), val_frac=self.val_frac, gap=self.gap)
        except ValueError:
            head = tail = None
        if head is None or len(np.unique(labels[head])) < 2 or len(np.unique(labels[tail])) < 2:
            self.model_ = clone(self.estimator).fit(X, y)
            return self

        self.model_ = clone(self.estimator).fit(X.iloc[head], y.iloc[head])
        raw = self.model_.predict_proba(X.iloc[tail])[:, 1]
        if self.method == "sigmoid":
            self.calibrator_ = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(raw), labels[tail])
        else:
            self.calibrator_ = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(raw, labels[tail])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = self.model_.predict_proba(X)[:, 1]
        if self.calibrator_ is not None:
            if self.method == "sigmoid":
                p = self.calibrator_.predict_proba(_logit(p))[:, 1]
            else:
                p = self.calibrator_.predict(p)
        return np.column_stack([1.0 - p, p])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def _calibrated(estimator):
    if RAIN_CALIBRATION is None:
        return estimator
    return CalibratedRainClassifier(estimator, method=RAIN_CALIBRATION)


def make_model(name: str, task: str, seed: int = 42, rain_threshold_mm: float = 1.0):
    """Instantiate a baseline or ML estimator for `task` ('temp' or 'rain')."""
    if task not in MODEL_NAMES:
        raise ValueError(f"Unknown task: {task}")
    if name not in MODEL_NAMES[task]:
        raise ValueError(f"Unknown model {name!r} for task {task!r}. Choose from {MODEL_NAMES[task]}")

    if name == "persistence":
        return PersistenceRegressor() if task == "temp" else PersistenceClassifier(threshold_mm=rain_threshold_mm)
    if name == "climatology":
        return ClimatologyBaseline(task=task, window_days=CLIMATOLOGY_WINDOW_DAYS)
    if name == "linear":
        if task == "temp":
            return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        return _calibrated(make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)))
    if name == "lightgbm":
        try:
            from lightgbm import LGBMClassifier, LGBMRegressor
        except ImportError as exc:
            raise ImportError("lightgbm is required for the 'lightgbm' model. Run `pip install -e .`") from exc

        common = dict(LGBM_PARAMS, random_state=seed, verbose=-1)
        if task == "temp":
            return LGBMRegressor(**common)
        return _calibrated(LGBMClassifier(**{**common, **LGBM_RAIN_PARAMS}))

    raise ValueError(f"Unhandled model: {name}")


def feature_importance(model, columns: pd.Index) -> dict[str, float] | None:
    """Return normalized absolute feature importances if supported by `model`."""
    if isinstance(model, CalibratedRainClassifier):
        model = model.model_
    if hasattr(model, "booster_"):
        imp = model.booster_.feature_importance(importance_type="gain")
        total = imp.sum()
        return dict(zip(columns, imp / total if total > 0 else imp, strict=True))
    if hasattr(model, "named_steps"):
        for step_name in ("ridge", "logisticregression"):
            if step_name in model.named_steps:
                coef = np.abs(np.ravel(model.named_steps[step_name].coef_))
                total = coef.sum()
                return dict(zip(columns, coef / total if total > 0 else coef, strict=True))
    return None
