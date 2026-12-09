import json

import pandas as pd
import pytest

import meteo.pipeline as pipeline
from meteo.metrics import critical_success_index
from meteo.pipeline import (
    holdout_start,
    load_config,
    period_summary,
    run_all,
    run_and_save,
    run_batch,
    run_experiment,
    slice_period,
)
from tests.helpers import synthetic_weather


def test_run_experiment_temp_and_rain_offline():
    cfg = load_config()
    cfg["walk_forward"]["train_min"]["1d"] = 80
    cfg["walk_forward"]["test_size"]["1d"] = 20
    df = synthetic_weather(n=160)

    exp_temp = run_experiment(df, "1d", "temp", "linear", cfg, horizon=1)
    assert {"mae", "rmse", "bias"}.issubset(exp_temp.metrics)

    exp_rain = run_experiment(df, "1d", "rain", "climatology", cfg, horizon=1)
    assert {"brier", "pr_auc", "csi", "accuracy"}.issubset(exp_rain.metrics)


def _small_cfg(holdout: str = "2022-04-01") -> dict:
    cfg = load_config()
    cfg["holdout_start"] = holdout
    cfg["walk_forward"]["train_min"]["1d"] = 60
    cfg["walk_forward"]["test_size"]["1d"] = 20
    return cfg


def test_slice_period_is_half_open_and_reads_naive_bounds_as_utc():
    df = synthetic_weather(n=10)
    part = slice_period(df, start="2022-01-03", end="2022-01-06")
    assert list(part.index.day) == [3, 4, 5]
    assert len(slice_period(df)) == 10


def test_run_all_truncates_weather_at_holdout_by_default(monkeypatch):
    cfg = _small_cfg()
    df = synthetic_weather(n=200)  # 2022-01-01 .. 2022-07-19
    monkeypatch.setattr(pipeline, "load_weather", lambda *a, **k: df)

    summary, exps = run_all("hanoi", "1d", "temp", cfg, horizon=1, models=("climatology", "linear"))
    hs = holdout_start(cfg)
    for exp in exps.values():
        assert exp.wf.predictions.index.max() < hs
    assert list(summary.index) == ["climatology", "linear"]
    assert "skill_score" in summary.columns


def test_holdout_changes_do_not_affect_design_results(monkeypatch):
    cfg = _small_cfg()
    df = synthetic_weather(n=200)
    tampered = df.copy()
    tampered.loc[tampered.index >= holdout_start(cfg), "temp"] += 50.0

    monkeypatch.setattr(pipeline, "load_weather", lambda *a, **k: df)
    clean, _ = run_all("hanoi", "1d", "temp", cfg, horizon=1, models=("linear",))
    monkeypatch.setattr(pipeline, "load_weather", lambda *a, **k: tampered)
    dirty, _ = run_all("hanoi", "1d", "temp", cfg, horizon=1, models=("linear",))
    pd.testing.assert_frame_equal(clean, dirty)


def test_include_holdout_reports_design_and_holdout_separately(monkeypatch):
    cfg = _small_cfg()
    df = synthetic_weather(n=200)
    monkeypatch.setattr(pipeline, "load_weather", lambda *a, **k: df)

    design, exps = run_all(
        "hanoi", "1d", "rain", cfg, horizon=1, models=("climatology", "linear"), include_holdout=True
    )
    holdout = period_summary(exps, "rain", cfg, start=holdout_start(cfg))

    preds = exps["linear"].wf.predictions
    assert preds.index.max() >= holdout_start(cfg)
    assert design.loc["linear", "n"] == (preds.index < holdout_start(cfg)).sum()
    assert holdout.loc["linear", "n"] == (preds.index >= holdout_start(cfg)).sum()
    assert "brier_skill_score" in holdout.columns
    assert pd.isna(holdout.loc["climatology", "brier_skill_score"])  # no skill of a baseline vs itself


def test_run_and_save_writes_csvs_and_metadata(monkeypatch, tmp_path):
    cfg = _small_cfg()
    monkeypatch.setattr(pipeline, "load_weather", lambda *a, **k: synthetic_weather(n=200))

    run_and_save("hanoi", "1d", "temp", cfg, horizon=2, models=("climatology", "linear"), results_dir=tmp_path)

    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == [
        "hanoi_1d_temp_climatology_predictions.csv",
        "hanoi_1d_temp_linear_predictions.csv",
        "hanoi_1d_temp_meta.json",
        "hanoi_1d_temp_summary.csv",
    ]
    meta = json.loads((tmp_path / "hanoi_1d_temp_meta.json").read_text())
    assert meta["horizon"] == 2
    assert meta["walk_forward"] == {"train_min": 60, "test_size": 20, "gap": 2}
    assert meta["include_holdout"] is False
    assert meta["models"]["linear"]["n_folds"] >= 1
    assert meta["models"]["linear"]["last_prediction"] < "2022-04-01"


def test_run_batch_combines_every_city_timeframe_task(monkeypatch, tmp_path):
    cfg = _small_cfg()
    cfg["cities"] = {"hanoi": cfg["cities"]["hanoi"], "danang": cfg["cities"]["danang"]}
    cfg["timeframes"] = ["1d"]
    monkeypatch.setattr(pipeline, "load_weather", lambda *a, **k: synthetic_weather(n=200))

    table = run_batch(cfg, models=("climatology", "linear"), include_holdout=True, results_dir=tmp_path)

    assert list(table.columns[:5]) == ["city", "timeframe", "task", "period", "model"]
    assert len(table) == 2 * 1 * 2 * 2 * 2  # cities x tf x tasks x periods x models
    assert set(table["period"]) == {"design", "holdout"}
    saved = pd.read_csv(tmp_path / "all_summary.csv")
    assert len(saved) == len(table)


def test_run_experiment_passes_config_threshold_and_timeframe_to_features(monkeypatch):
    cfg = _small_cfg()
    cfg["rain_threshold_mm"] = 2.5
    seen = {}
    real = pipeline.build_features

    def spy(df, **kwargs):
        seen.update(kwargs)
        return real(df, **kwargs)

    monkeypatch.setattr(pipeline, "build_features", spy)
    run_experiment(synthetic_weather(n=160), "1d", "rain", "linear", cfg, horizon=1)
    assert seen == {"rain_threshold_mm": 2.5, "timeframe": "1d"}


def test_run_batch_raises_clear_error_when_no_model_matches(monkeypatch, tmp_path):
    cfg = _small_cfg()
    cfg["cities"] = {"hanoi": cfg["cities"]["hanoi"]}
    cfg["timeframes"] = ["1d"]
    monkeypatch.setattr(pipeline, "load_weather", lambda *a, **k: synthetic_weather(n=200))

    with pytest.raises(ValueError, match="No experiments ran"):
        run_batch(cfg, models=("no_such_model",), results_dir=tmp_path)


def test_period_summary_skips_models_without_predictions_in_window(monkeypatch):
    cfg = _small_cfg()
    monkeypatch.setattr(pipeline, "load_weather", lambda *a, **k: synthetic_weather(n=200))
    _, exps = run_all("hanoi", "1d", "temp", cfg, horizon=1, models=("climatology", "linear"))

    assert period_summary(exps, "temp", cfg, start="2030-01-01").empty


def test_run_metadata_survives_missing_git(monkeypatch):
    def no_git(*args, **kwargs):
        raise OSError("git not installed")

    monkeypatch.setattr(pipeline.subprocess, "run", no_git)
    assert pipeline._git_commit() is None


def _run_pipeline_cli(monkeypatch, argv: list[str]) -> dict:
    calls = {}
    monkeypatch.setattr(pipeline, "run_and_save", lambda *a, **k: calls.setdefault("single", (a, k)))
    monkeypatch.setattr(pipeline, "run_batch", lambda *a, **k: calls.setdefault("batch", (a, k)))
    monkeypatch.setattr("sys.argv", ["meteo.pipeline", *argv])
    pipeline.main()
    return calls


def test_pipeline_cli_single_run(monkeypatch):
    calls = _run_pipeline_cli(monkeypatch, ["--city", "dalat", "--tf", "1h", "--task", "temp", "--models", "linear"])
    args, kwargs = calls["single"]
    assert args[:3] == ("dalat", "1h", "temp")
    assert kwargs["models"] == ("linear",)
    assert kwargs["include_holdout"] is False
    assert "batch" not in calls


def test_pipeline_cli_all_runs_batch(monkeypatch):
    calls = _run_pipeline_cli(monkeypatch, ["--all", "--include-holdout"])
    _, kwargs = calls["batch"]
    assert kwargs["include_holdout"] is True
    assert kwargs["models"] is None
    assert "single" not in calls


def test_pipeline_cli_rejects_horizon_with_all(monkeypatch):
    with pytest.raises(SystemExit):
        _run_pipeline_cli(monkeypatch, ["--all", "--horizon", "3"])


@pytest.mark.parametrize("task", ["temp", "rain"])
def test_summary_reports_skill_against_climatology_and_persistence(monkeypatch, task):
    cfg = _small_cfg()
    monkeypatch.setattr(pipeline, "load_weather", lambda *a, **k: synthetic_weather(n=200))

    summary, exps = run_all("hanoi", "1d", task, cfg, horizon=1, models=("climatology", "persistence", "linear"))

    assert {"skill_vs_clim", "skill_vs_pers"}.issubset(summary.columns)
    assert pd.isna(summary.loc["climatology", "skill_vs_clim"])  # no skill of a baseline vs itself
    assert pd.isna(summary.loc["persistence", "skill_vs_pers"])
    assert pd.notna(summary.loc["climatology", "skill_vs_pers"])
    assert pd.notna(summary.loc["persistence", "skill_vs_clim"])

    col = "proba" if task == "rain" else "y_pred"
    lin = exps["linear"].wf.predictions
    pers = exps["persistence"].wf.predictions[col]
    lin_err = ((lin[col] - lin["y_true"]) ** 2).mean()
    pers_err = ((pers - lin["y_true"]) ** 2).mean()
    assert summary.loc["linear", "skill_vs_pers"] == pytest.approx(1 - lin_err / pers_err)


def test_run_experiment_skill_needs_baselines_on_shared_index():
    cfg = _small_cfg()
    df = synthetic_weather(n=160)
    clim = run_experiment(df, "1d", "temp", "climatology", cfg, horizon=1).wf.predictions["y_pred"]
    pers = run_experiment(df, "1d", "temp", "persistence", cfg, horizon=1).wf.predictions["y_pred"]

    exp = run_experiment(df, "1d", "temp", "linear", cfg, horizon=1, clim_preds=clim, pers_preds=pers.iloc[5:])
    assert {"skill_vs_clim", "skill_vs_pers"}.issubset(exp.metrics)
    assert exp.metrics["skill_vs_clim"] == exp.metrics["skill_score"]


def test_auto_threshold_scores_csi_with_each_folds_threshold(monkeypatch, tmp_path):
    cfg = _small_cfg()
    cfg["prob_threshold"] = "auto"
    monkeypatch.setattr(pipeline, "load_weather", lambda *a, **k: synthetic_weather(n=200))

    summary, exps = run_all("hanoi", "1d", "rain", cfg, horizon=1, models=("climatology", "linear"))

    preds = exps["linear"].wf.predictions
    assert preds["threshold"].between(0.0, 1.0, inclusive="neither").all()
    assert (preds["y_pred"] == (preds["proba"] >= preds["threshold"]).astype(int)).all()
    assert summary.loc["linear", "csi"] == critical_success_index(preds["y_true"], preds["y_pred"])

    run_and_save("hanoi", "1d", "rain", cfg, horizon=1, models=("linear",), results_dir=tmp_path)
    meta = json.loads((tmp_path / "hanoi_1d_rain_meta.json").read_text())
    assert meta["prob_threshold"] == "auto"
    assert len(meta["models"]["linear"]["fold_thresholds"]) == meta["models"]["linear"]["n_folds"]


def test_auto_threshold_ignores_holdout_data(monkeypatch):
    cfg = _small_cfg()
    cfg["prob_threshold"] = "auto"
    df = synthetic_weather(n=200)
    tampered = df.copy()
    tampered.loc[tampered.index >= holdout_start(cfg), "precip"] += 30.0

    monkeypatch.setattr(pipeline, "load_weather", lambda *a, **k: df)
    clean, clean_exps = run_all("hanoi", "1d", "rain", cfg, horizon=1, models=("linear",))
    monkeypatch.setattr(pipeline, "load_weather", lambda *a, **k: tampered)
    dirty, dirty_exps = run_all("hanoi", "1d", "rain", cfg, horizon=1, models=("linear",))

    pd.testing.assert_frame_equal(clean, dirty)
    pd.testing.assert_frame_equal(clean_exps["linear"].wf.folds, dirty_exps["linear"].wf.folds)


def test_prob_threshold_config_accepts_float_or_auto_only():
    assert pipeline.prob_threshold({}) == 0.5
    assert pipeline.prob_threshold({"prob_threshold": 0.3}) == 0.3
    assert pipeline.prob_threshold({"prob_threshold": "auto"}) == "auto"
    with pytest.raises(ValueError, match="prob_threshold"):
        pipeline.prob_threshold({"prob_threshold": "best"})
