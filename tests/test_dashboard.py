import numpy as np
import pandas as pd

import meteo.pipeline as pipeline
from meteo.dashboard import default_model, fold_metrics
from tests.helpers import synthetic_weather


def _exps(monkeypatch, task):
    cfg = pipeline.load_config()
    cfg["holdout_start"] = "2022-06-01"
    cfg["walk_forward"]["train_min"]["1d"] = 60
    cfg["walk_forward"]["test_size"]["1d"] = 20
    monkeypatch.setattr(pipeline, "load_weather", lambda *a, **k: synthetic_weather(n=200))
    return pipeline.run_all("hanoi", "1d", task, cfg, horizon=1)


def test_default_model_is_the_best_non_baseline():
    summary = pd.DataFrame({"mae": [0.5, 2.0, 1.2, 1.1]}, index=["persistence", "climatology", "linear", "lightgbm"])
    assert default_model(summary, "temp") == "lightgbm"
    assert default_model(summary.loc[["persistence", "climatology"]], "temp") == "persistence"


def test_fold_metrics_match_walk_forward_folds(monkeypatch):
    summary, exps = _exps(monkeypatch, "temp")
    folds = fold_metrics(exps, "temp")
    for name, exp in exps.items():
        np.testing.assert_allclose(folds.loc[folds.model == name, "error"], exp.wf.folds["mae"])
    assert folds.loc[folds.model == "climatology", "skill_vs_clim"].isna().all()
    assert folds.loc[folds.model == "lightgbm", "skill_vs_clim"].notna().all()


def test_fold_metrics_use_brier_for_rain(monkeypatch):
    _, exps = _exps(monkeypatch, "rain")
    folds = fold_metrics(exps, "rain")
    np.testing.assert_allclose(folds.loc[folds.model == "linear", "error"], exps["linear"].wf.folds["brier"])
