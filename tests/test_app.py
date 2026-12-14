"""Offline smoke tests for the Streamlit dashboard (app.py) using Streamlit's AppTest."""

from __future__ import annotations

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import meteo.pipeline as pipeline
from tests.helpers import synthetic_weather

APP = str(Path(__file__).resolve().parents[1] / "app.py")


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
