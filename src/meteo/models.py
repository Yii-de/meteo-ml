"""Meteorological baselines and ML models (owned by Member 3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODEL_NAMES: dict[str, tuple[str, ...]] = {
    "temp": ("persistence", "climatology", "linear", "lightgbm"),
    "rain": ("persistence", "climatology", "linear", "lightgbm"),
}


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
    """Historical mean by (dayofyear, hour) computed strictly on training data."""

    def __init__(self, task: str = "temp") -> None:
        self.task = task

    def _keys(self, idx: pd.DatetimeIndex) -> pd.MultiIndex:
        return pd.MultiIndex.from_arrays([idx.dayofyear, idx.hour], names=["doy", "hour"])

    def fit(self, X: pd.DataFrame, y: pd.Series) -> ClimatologyBaseline:
        if not isinstance(X.index, pd.DatetimeIndex):
            raise TypeError("ClimatologyBaseline requires a DatetimeIndex.")
        keys = self._keys(X.index)
        self.global_mean_ = float(np.mean(y))
        self.table_ = pd.Series(np.asarray(y, dtype=float), index=keys).groupby(level=[0, 1]).mean()
        if self.task == "rain":
            self.classes_ = np.array([0, 1])
        return self

    def _lookup(self, X: pd.DataFrame) -> np.ndarray:
        keys = self._keys(X.index)
        vals = self.table_.reindex(keys).fillna(self.global_mean_).to_numpy(dtype=float)
        return vals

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


def make_model(name: str, task: str, seed: int = 42, rain_threshold_mm: float = 1.0):
    """Instantiate a baseline or ML estimator for `task` ('temp' or 'rain')."""
    if task not in MODEL_NAMES:
        raise ValueError(f"Unknown task: {task}")
    if name not in MODEL_NAMES[task]:
        raise ValueError(f"Unknown model {name!r} for task {task!r}. Choose from {MODEL_NAMES[task]}")

    if name == "persistence":
        return PersistenceRegressor() if task == "temp" else PersistenceClassifier(threshold_mm=rain_threshold_mm)
    if name == "climatology":
        return ClimatologyBaseline(task=task)
    if name == "linear":
        if task == "temp":
            return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000))
    if name == "lightgbm":
        try:
            from lightgbm import LGBMClassifier, LGBMRegressor
        except ImportError as exc:
            raise ImportError("lightgbm is required for the 'lightgbm' model. Run `pip install -e .`") from exc

        common = dict(
            n_estimators=200,
            learning_rate=0.03,
            num_leaves=15,
            max_depth=4,
            min_child_samples=30,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=seed,
            verbose=-1,
        )
        return LGBMRegressor(**common) if task == "temp" else LGBMClassifier(**common)

    raise ValueError(f"Unhandled model: {name}")


def feature_importance(model, columns: pd.Index) -> dict[str, float] | None:
    """Return normalized absolute feature importances if supported by `model`."""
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
