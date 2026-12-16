import numpy as np
import pandas as pd
import pytest

from meteo import models, validation
from meteo.decision import DEFAULT_COST_LOSS_RATIOS, cost_loss_curve, economic_value, expected_expense
from meteo.features import build_features
from meteo.labels import make_dataset
from meteo.metrics import (
    classification_metrics,
    critical_success_index,
    regression_metrics,
    skill_score,
)
from meteo.validation import (
    run_walk_forward,
    select_prob_threshold,
    train_tail_split,
    walk_forward_splits,
)
from tests.helpers import synthetic_weather


def test_walk_forward_splits_respect_gap_and_no_overlap():
    splits = list(walk_forward_splits(n=120, train_min=40, test_size=20, gap=3))
    assert splits
    tested = np.concatenate([te for _, te in splits])
    assert len(tested) == len(np.unique(tested))
    assert tested[-1] == 119
    for tr, te in splits:
        assert tr[0] == 0 and len(tr) >= 40
        assert te[0] - tr[-1] == 4  # gap of 3 bars


def test_walk_forward_splits_sliding_window_and_validation():
    splits = list(walk_forward_splits(n=120, train_min=40, test_size=20, gap=2, window_type="sliding", horizon=2))
    assert len(splits) == 4
    for tr, te in splits:
        assert len(tr) == 40
        assert te[0] - tr[-1] == 3  # gap of 2 bars

    with pytest.raises(ValueError, match="gap"):
        list(walk_forward_splits(n=120, train_min=40, test_size=20, gap=1, horizon=2))
    with pytest.raises(ValueError, match="window_type"):
        list(walk_forward_splits(n=120, train_min=40, test_size=20, window_type="rolling"))
    with pytest.raises(ValueError, match="train_min"):
        list(walk_forward_splits(n=120, train_min=0, test_size=20))


def test_train_tail_split_chronological_and_validates_bounds():
    train_idx = np.arange(10, 110)
    fit_idx, val_idx = train_tail_split(train_idx, val_frac=0.2, gap=3)
    assert len(val_idx) == 20
    assert val_idx[0] == 90 and val_idx[-1] == 109
    assert fit_idx[0] == 10 and fit_idx[-1] == 86
    assert val_idx[0] - fit_idx[-1] == 4  # gap of 3 bars
    assert set(fit_idx).issubset(train_idx) and set(val_idx).issubset(train_idx)

    with pytest.raises(ValueError, match="val_frac"):
        train_tail_split(train_idx, val_frac=1.0)
    with pytest.raises(ValueError, match="gap"):
        train_tail_split(train_idx, gap=-1)
    with pytest.raises(ValueError, match="too small"):
        train_tail_split(np.arange(10), val_frac=0.5, gap=5, min_train=2)


def test_select_prob_threshold_improves_imbalanced_csi_and_supports_f1():
    # ~6% rain rate where probabilities stay below 0.5 (fixed 0.5 yields CSI = 0)
    y = np.array([0] * 94 + [1] * 6)
    proba = np.concatenate([np.full(94, 0.05), np.full(6, 0.30)])
    assert critical_success_index(y, (proba >= 0.5).astype(int)) == 0.0

    thr_csi = select_prob_threshold(y, proba, metric="csi")
    thr_f1 = select_prob_threshold(y, proba, metric="f1")
    assert 0.05 < thr_csi <= 0.30
    assert 0.05 < thr_f1 <= 0.30
    assert critical_success_index(y, (proba >= thr_csi).astype(int)) == 1.0

    # All-zero labels and zero probabilities leave CSI/F1 undefined -> fall back to default
    assert select_prob_threshold(np.zeros(20, dtype=int), np.zeros(20), default=0.42) == 0.42

    with pytest.raises(ValueError, match="threshold metric"):
        select_prob_threshold(y, proba, metric="accuracy")
    with pytest.raises(ValueError, match="grid"):
        select_prob_threshold(y, proba, grid=np.array([0.0, 0.5]))


def test_offline_walk_forward_runs_for_baselines_and_linear():
    df = synthetic_weather(n=160)
    X, y, _ = make_dataset(build_features(df), df, task="rain", horizon=1)
    for model_name in ("persistence", "climatology", "linear"):
        res = run_walk_forward(model_name, "rain", X, y, train_min=80, test_size=20, gap=1)
        assert not res.predictions.empty
        assert {"y_true", "y_pred", "proba", "threshold", "fold"}.issubset(res.predictions.columns)


def test_auto_threshold_does_not_leak_test_data_and_supports_sliding_window():
    df = synthetic_weather(n=180, seed=7)
    X, y, _ = make_dataset(build_features(df), df, task="rain", horizon=1)
    clean = run_walk_forward(
        "linear", "rain", X, y, train_min=80, test_size=20, gap=1, prob_threshold="auto", window_type="sliding"
    )
    assert "threshold" in clean.predictions.columns
    assert "threshold" in clean.folds.columns
    assert (clean.predictions["threshold"] > 0.0).all() and (clean.predictions["threshold"] < 1.0).all()

    # Flipping all test labels in fold 0 must not alter fold 0's chosen threshold
    tampered_y = y.copy()
    fold0_idx = clean.predictions.index[clean.predictions["fold"] == 0]
    tampered_y.loc[fold0_idx] = 1 - tampered_y.loc[fold0_idx]
    dirty = run_walk_forward(
        "linear",
        "rain",
        X,
        tampered_y,
        train_min=80,
        test_size=20,
        gap=1,
        prob_threshold="auto",
        window_type="sliding",
    )
    assert clean.folds.loc[0, "threshold"] == dirty.folds.loc[0, "threshold"]

    # Single-class fit tail (while full train fold has both classes) falls back cleanly to 0.5
    tail_only_y = pd.Series(0, index=y.index)
    tail_only_y.iloc[70:] = 1
    fallback = run_walk_forward(
        "linear", "rain", X, tail_only_y, train_min=80, test_size=20, gap=1, prob_threshold="auto"
    )
    assert fallback.folds.loc[0, "threshold"] == 0.5

    # Temperature sliding walk-forward
    X_t, y_t, _ = make_dataset(build_features(df), df, task="temp", horizon=1)
    res_t = run_walk_forward("linear", "temp", X_t, y_t, train_min=80, test_size=20, gap=1, window_type="sliding")
    assert "mae" in res_t.folds.columns and "threshold" not in res_t.predictions.columns

    with pytest.raises(ValueError, match="prob_threshold"):
        run_walk_forward("linear", "rain", X, y, train_min=80, test_size=20, prob_threshold="invalid")
    with pytest.raises(ValueError, match="threshold_metric"):
        run_walk_forward(
            "linear", "rain", X, y, train_min=80, test_size=20, prob_threshold="auto", threshold_metric="x"
        )
    with pytest.raises(ValueError, match="prob_threshold"):
        run_walk_forward("linear", "rain", X, y, train_min=80, test_size=20, prob_threshold=True)
    with pytest.raises(ValueError, match="Not enough rows"):
        run_walk_forward("linear", "rain", X, y, train_min=500, test_size=20)


def test_metrics_dual_skills_roc_auc_log_loss_and_cost_loss():
    assert skill_score(2.0, 4.0) == 0.5
    assert np.isnan(skill_score(2.0, 0.0))
    assert critical_success_index([1, 0, 1, 0], [1, 1, 0, 0]) == 1 / 3

    yt_reg = pd.Series([10.0, 12.0, 14.0, 16.0])
    yp_reg = pd.Series([10.5, 12.0, 13.5, 16.0])
    clim_reg = pd.Series([13.0, 13.0, 13.0, 13.0])
    pers_reg = pd.Series([11.0, 11.0, 13.0, 15.0])
    reg_m = regression_metrics(yt_reg, yp_reg, baseline_pred=clim_reg, pers_pred=pers_reg)
    assert reg_m["skill_score"] == reg_m["skill_vs_clim"]
    assert reg_m["skill_vs_clim"] > 0.0 and reg_m["skill_vs_pers"] > 0.0

    yt_cls = pd.Series([1, 0, 1, 0])
    p_cls = pd.Series([0.8, 0.2, 0.6, 0.1])
    clim_p = pd.Series([0.5, 0.5, 0.5, 0.5])
    pers_p = pd.Series([0.4, 0.6, 0.4, 0.6])
    cls_m = classification_metrics(
        yt_cls, p_cls, threshold=pd.Series([0.5, 0.5, 0.5, 0.5]), baseline_proba=clim_p, pers_proba=pers_p
    )
    assert cls_m["brier_skill_score"] == cls_m["skill_vs_clim"]
    assert cls_m["skill_vs_clim"] > 0.0 and cls_m["skill_vs_pers"] > 0.0
    assert cls_m["roc_auc"] == 1.0 and np.isfinite(cls_m["log_loss"])

    single_cls = classification_metrics(pd.Series([0, 0, 0]), pd.Series([0.1, 0.2, 0.3]), y_pred=np.array([0, 0, 0]))
    assert np.isnan(single_cls["roc_auc"]) and np.isnan(single_cls["pr_auc"])
    assert np.isfinite(single_cls["log_loss"])

    y = np.array([1, 0, 1, 0])
    perfect = np.array([1.0, 0.0, 1.0, 0.0])
    assert expected_expense(y, perfect, cost_loss_ratio=0.2) == 0.1
    assert np.isclose(economic_value(y, perfect, climatology_rate=0.5, cost_loss_ratio=0.2), 1.0)
    assert np.isnan(economic_value(y, perfect, climatology_rate=0.2, cost_loss_ratio=0.8))

    curve_perf = cost_loss_curve(y, perfect, climatology_rate=0.5)
    assert len(curve_perf) == len(DEFAULT_COST_LOSS_RATIOS) == 19
    assert list(curve_perf.columns) == ["cost_loss_ratio", "expected_expense", "economic_value"]
    assert np.allclose(curve_perf.loc[curve_perf["cost_loss_ratio"] <= 0.5, "economic_value"], 1.0)

    curve_zero = cost_loss_curve(y, np.zeros(4))
    assert (curve_zero["economic_value"].dropna() <= 0.0).all()

    with pytest.raises(ValueError, match="ratios"):
        cost_loss_curve(y, perfect, ratios=[])
    with pytest.raises(ValueError, match="cost_loss_ratio"):
        expected_expense(y, perfect, cost_loss_ratio=1.0)


def test_walk_forward_calibration_uses_the_fold_gap_and_tail(monkeypatch):
    monkeypatch.setattr(models, "RAIN_CALIBRATION", "sigmoid")
    built = []

    def spy(*args, **kwargs):
        model = models.make_model(*args, **kwargs)
        built.append(model)
        return model

    monkeypatch.setattr(validation, "make_model", spy)
    df = synthetic_weather(n=400, freq="h")
    X, y, _ = make_dataset(build_features(df, timeframe="1h"), df, task="rain", horizon=30)
    run_walk_forward(
        "linear", "rain", X, y, train_min=250, test_size=50, gap=30, horizon=30, prob_threshold="auto", val_frac=0.3
    )
    assert built and all(isinstance(m, models.CalibratedRainClassifier) for m in built)
    assert {(m.gap, m.val_frac) for m in built} == {(30, 0.3)}
