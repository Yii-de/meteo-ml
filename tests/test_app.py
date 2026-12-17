"""Offline smoke tests for the model verification page (pages/model_check.py) using Streamlit's AppTest."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import meteo.pipeline as pipeline
from meteo.locations import Location
from tests.helpers import synthetic_weather

APP = str(Path(__file__).resolve().parents[1] / "pages" / "model_check.py")


@pytest.fixture
def offline_app(monkeypatch):
    """AppTest for app.py with synthetic weather and a small walk-forward, so no network is touched."""
    cfg = pipeline.load_config()
    cfg["holdout_start"] = "2022-06-01"
    cfg["walk_forward"]["train_min"]["1d"] = 60
    cfg["walk_forward"]["test_size"]["1d"] = 20
    weather = synthetic_weather(n=200)
    calls = []

    def fake_load_weather(city, cfg, timeframe="1d", refresh=False):
        calls.append((city, timeframe))
        return weather

    monkeypatch.setattr(pipeline, "load_config", lambda *a, **k: cfg)
    monkeypatch.setattr(pipeline, "load_weather", fake_load_weather)
    st.cache_data.clear()
    at = AppTest.from_file(APP, default_timeout=60)
    at.calls = calls
    return at


def _widget(widgets, label: str):
    return next(w for w in widgets if w.label == label)


def _run_walk_forward(at: AppTest, task: str = "temp") -> AppTest:
    at.run()
    _widget(at.selectbox, "Task").set_value(task)
    at.run()
    at.sidebar.button[0].click()
    return at.run()


def test_app_waits_for_the_button_before_running():
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    assert "Load & Run Walk-Forward" in at.info[0].value


@pytest.mark.parametrize("task", ["temp", "rain"])
def test_app_runs_walk_forward_offline(offline_app, task):
    at = _run_walk_forward(offline_app, task)
    assert not at.exception
    assert at.dataframe, "model comparison table is missing"


def test_results_stay_and_are_cached_when_another_widget_changes(offline_app):
    at = _run_walk_forward(offline_app)
    n_calls = len(at.calls)
    assert n_calls > 0
    inspect = _widget(at.selectbox, "Inspect model predictions")
    inspect.set_value(inspect.options[-1])
    at.run()
    assert not at.exception
    assert at.dataframe, "results disappeared after changing the inspected model"
    assert len(at.calls) == n_calls, "walk-forward was recomputed instead of read from the cache"


@pytest.mark.parametrize(("task", "first_kpi"), [("temp", "MAE (°C)"), ("rain", "Brier")])
def test_app_shows_every_model_and_kpi_cards_against_both_baselines(offline_app, task, first_kpi):
    at = _run_walk_forward(offline_app, task)
    table = at.dataframe[0].value
    assert list(table.index) == ["persistence", "climatology", "linear", "lightgbm"]
    assert {"Skill vs Clim", "Skill vs Pers"}.issubset(table.columns)

    labels = [m.label for m in at.metric]
    assert labels[0] == first_kpi
    assert any("Climatology" in label for label in labels) and any("Persistence" in label for label in labels)
    assert _widget(at.selectbox, "Inspect model predictions").value not in ("persistence", "climatology")
    assert all(m.value != "–" for m in at.metric), "an ML model should have a value for every KPI"


def test_kpi_cards_show_a_dash_for_a_baseline_skill_against_itself(offline_app):
    at = _run_walk_forward(offline_app)
    _widget(at.selectbox, "Inspect model predictions").set_value("climatology")
    at.run()
    assert not at.exception
    by_label = {m.label: m.value for m in at.metric}
    assert by_label["Skill vs Climatology"] == "–"
    assert by_label["Skill vs Persistence"] != "–"


def _figures(at: AppTest) -> list[dict]:
    return [json.loads(chart.proto.spec) for chart in at.get("plotly_chart")]


@pytest.mark.parametrize("task", ["temp", "rain"])
def test_app_draws_series_per_fold_and_importance_charts(offline_app, task):
    at = _run_walk_forward(offline_app, task)
    assert [t.label for t in at.tabs] == ["Actual vs Predicted", "Per-fold metrics", "Feature importance"]
    figs = _figures(at)
    assert len(figs) == 4, "series, per-fold error, per-fold skill and importance charts expected"

    importance = figs[-1]["data"][0]
    assert importance["orientation"] == "h"
    assert 0 < len(importance["y"]) <= 15


def test_per_fold_error_matches_walk_forward_folds(offline_app):
    at = _run_walk_forward(offline_app, "temp")
    error_fig = _figures(at)[1]
    by_model = {trace["name"]: trace["y"] for trace in error_fig["data"]}

    cfg = pipeline.load_config()
    _, exps = pipeline.run_all("hanoi", "1d", "temp", cfg, horizon=1)
    for name, exp in exps.items():
        np.testing.assert_allclose(_values(by_model[name]), exp.wf.folds["mae"].to_numpy())


def _values(y) -> np.ndarray:
    """Plotly may serialize arrays as a list or as a typed-array dict ({"dtype", "bdata"})."""
    if isinstance(y, dict):
        return np.frombuffer(base64.b64decode(y["bdata"]), dtype=y["dtype"])
    return np.asarray(y, dtype=float)


def test_baseline_has_no_feature_importance(offline_app):
    at = _run_walk_forward(offline_app)
    _widget(at.selectbox, "Inspect model predictions").set_value("persistence")
    at.run()
    assert not at.exception
    assert any("no feature importance" in info.value for info in at.info)


def test_going_back_to_a_selection_already_run_shows_it_without_the_button(offline_app):
    at = _run_walk_forward(offline_app, "temp")
    _widget(at.selectbox, "Task").set_value("rain")
    at.run()
    assert at.info and not at.dataframe, "a new selection must wait for the button"

    _widget(at.selectbox, "Task").set_value("temp")
    at.run()
    assert not at.exception
    assert at.dataframe, "results of a selection already run should come back from the cache"


@pytest.mark.parametrize("task", ["temp", "rain"])
def test_comparison_table_is_readable_without_duplicate_skill_columns(offline_app, task):
    at = _run_walk_forward(offline_app, task)
    table = at.dataframe[0].value
    assert "Skill vs Clim" in table.columns and "Skill vs Pers" in table.columns
    assert not {"skill_score", "brier_skill_score", "rain_rate"} & set(table.columns)
    assert ("MAE" in table.columns) == (task == "temp")
    assert ("Brier" in table.columns) == (task == "rain")


def test_app_uses_readable_labels_and_describes_the_run(offline_app):
    at = _run_walk_forward(offline_app, "rain")
    assert at.title[0].value == "Hanoi · Rain probability, +1 day ahead"
    assert _widget(at.number_input, "Horizon (days ahead)").value == 1
    assert any("walk-forward folds" in c.value and "rain threshold 0.50" in c.value for c in at.caption)


def test_charts_use_one_color_per_model_and_open_on_the_latest_year(offline_app):
    at = _run_walk_forward(offline_app, "temp")
    series, error, skill, _ = _figures(at)
    colors = {t["name"]: t["line"]["color"] for t in error["data"]}
    assert len(set(colors.values())) == 4
    assert all(t["line"]["color"] == colors[t["name"]] for t in skill["data"])

    xaxis = series["layout"]["xaxis"]
    assert xaxis["rangeslider"]["visible"] is True
    assert pd.Timestamp(xaxis["range"][1]) - pd.Timestamp(xaxis["range"][0]) <= pd.Timedelta(days=365)


@pytest.mark.parametrize("task", ["temp", "rain"])
def test_every_kpi_and_table_column_is_explained_in_vietnamese(offline_app, task):
    at = _run_walk_forward(offline_app, task)
    assert all(m.proto.help for m in at.metric), "every KPI card needs a tooltip"
    assert at.expander[0].label == "Giải thích thuật ngữ"
    glossary = at.expander[0].markdown[0].value
    for header in at.dataframe[0].value.columns:
        assert f"**{header}**" in glossary, f"{header} is not explained"


def test_model_check_runs_for_a_searched_place_with_daily_data_only(offline_app):
    hue = Location("Huế", 16.4619, 107.59546, "Việt Nam", "Asia/Bangkok")
    offline_app.session_state["recent_locations"] = [hue]
    offline_app.session_state["location"] = hue
    at = _run_walk_forward(offline_app)
    assert not at.exception
    assert _widget(at.selectbox, "Timeframe").options == ["Daily"]
    assert offline_app.calls[-1] == (hue.key, "1d")
    assert at.title[0].value.startswith("Huế, Việt Nam")
