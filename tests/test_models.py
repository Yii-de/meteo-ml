import numpy as np
import pandas as pd
import pytest

from meteo import models
from meteo.features import build_features
from meteo.labels import make_dataset
from meteo.models import MODEL_NAMES, CalibratedRainClassifier, ClimatologyBaseline, feature_importance, make_model
from tests.helpers import synthetic_weather


def _dataset(task: str, timeframe: str = "1d", horizon: int = 1):
    weather = synthetic_weather(n=500, freq="D" if timeframe == "1d" else "h")
    features = build_features(weather, timeframe=timeframe)
    X, y, _ = make_dataset(features, weather, task=task, horizon=horizon)
    return X, y


@pytest.mark.parametrize(("timeframe", "horizon"), [("1d", 1), ("1h", 24)])
@pytest.mark.parametrize("name", MODEL_NAMES["temp"])
def test_temp_models_fit_and_predict(name, timeframe, horizon):
    X, y = _dataset("temp", timeframe, horizon)
    pred = make_model(name, "temp").fit(X.iloc[:350], y.iloc[:350]).predict(X.iloc[350:])
    assert pred.shape == (len(X) - 350,)
    assert np.isfinite(pred).all()


@pytest.mark.parametrize(("timeframe", "horizon"), [("1d", 1), ("1h", 24)])
@pytest.mark.parametrize("name", MODEL_NAMES["rain"])
def test_rain_models_predict_probabilities(name, timeframe, horizon):
    X, y = _dataset("rain", timeframe, horizon)
    model = make_model(name, "rain").fit(X.iloc[:350], y.iloc[:350])
    proba = model.predict_proba(X.iloc[350:])
    assert proba.shape == (len(X) - 350, 2)
    assert ((proba >= 0) & (proba <= 1)).all()
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


def test_climatology_ignores_labels_outside_fit():
    X, y = _dataset("temp")
    train, test = X.iloc[:400], X.iloc[400:]
    changed = y.copy()
    changed.iloc[400:] = 1000.0
    a = make_model("climatology", "temp").fit(train, y.iloc[:400]).predict(test)
    b = make_model("climatology", "temp").fit(train, changed.iloc[:400]).predict(test)
    np.testing.assert_array_equal(a, b)


def test_climatology_window_wraps_around_new_year():
    idx = pd.DatetimeIndex(["2022-12-30", "2022-12-31", "2023-06-15"], tz="UTC")
    X = pd.DataFrame(index=idx)
    model = ClimatologyBaseline(window_days=7).fit(X, pd.Series([10.0, 20.0, 40.0], index=idx))
    new_year = pd.DataFrame(index=pd.DatetimeIndex(["2024-01-02"], tz="UTC"))
    assert model.predict(new_year)[0] == pytest.approx(15.0)


def test_climatology_falls_back_to_global_mean_and_without_smoothing():
    idx = pd.DatetimeIndex(["2022-03-01", "2022-03-03"], tz="UTC")
    X = pd.DataFrame(index=idx)
    model = ClimatologyBaseline(window_days=0).fit(X, pd.Series([10.0, 30.0], index=idx))
    query = pd.DataFrame(index=pd.DatetimeIndex(["2023-03-01", "2023-09-01"], tz="UTC"))
    np.testing.assert_allclose(model.predict(query), [10.0, 20.0])


def test_climatology_rejects_bad_input():
    with pytest.raises(TypeError):
        ClimatologyBaseline().fit(pd.DataFrame({"a": [1.0]}), pd.Series([1.0]))
    with pytest.raises(ValueError, match="window_days"):
        ClimatologyBaseline(window_days=-1).fit(*_dataset("temp"))


@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_calibration_uses_only_the_embargoed_tail(method):
    X, y = _dataset("rain")
    base = make_model("linear", "rain")
    model = CalibratedRainClassifier(base, method=method, val_frac=0.2, gap=24).fit(X, y)
    assert model.calibrator_ is not None
    head = len(X) - int(len(X) * 0.2) - 24
    assert model.model_.named_steps["standardscaler"].n_samples_seen_ == head
    assert set(model.predict(X)) <= {0, 1}


def test_calibration_is_skipped_when_the_tail_has_one_class(monkeypatch):
    monkeypatch.setattr(models, "RAIN_CALIBRATION", "sigmoid")
    X, y = _dataset("rain")
    y = y.copy()
    y.iloc[-150:] = 0
    model = make_model("linear", "rain").fit(X, y)
    assert model.calibrator_ is None
    assert model.predict_proba(X).shape == (len(X), 2)


def test_calibration_is_skipped_on_a_short_fold(monkeypatch):
    monkeypatch.setattr(models, "RAIN_CALIBRATION", "sigmoid")
    X, y = _dataset("rain")
    y = pd.Series([0, 1] * 10, index=y.index[:20])
    assert make_model("linear", "rain").fit(X.iloc[:20], y).calibrator_ is None


def test_calibration_rejects_unknown_method():
    with pytest.raises(ValueError, match="calibration method"):
        CalibratedRainClassifier(None, method="beta").fit(*_dataset("rain"))


def test_calibration_is_off_by_default_and_can_be_enabled(monkeypatch):
    assert not isinstance(make_model("linear", "rain"), CalibratedRainClassifier)
    monkeypatch.setattr(models, "RAIN_CALIBRATION", "isotonic")
    assert make_model("linear", "rain").method == "isotonic"


def test_lightgbm_rain_uses_shallower_trees_than_temp():
    rain, temp = make_model("lightgbm", "rain"), make_model("lightgbm", "temp")
    assert (rain.num_leaves, rain.max_depth) == (7, 3)
    assert (temp.num_leaves, temp.max_depth) == (15, 4)


@pytest.mark.parametrize("name", ["linear", "lightgbm"])
def test_feature_importance_works_through_calibration(name, monkeypatch):
    monkeypatch.setattr(models, "RAIN_CALIBRATION", "sigmoid")
    X, y = _dataset("rain")
    imp = feature_importance(make_model(name, "rain").fit(X, y), X.columns)
    assert list(imp) == list(X.columns)
    assert sum(imp.values()) == pytest.approx(1.0)


def test_make_model_rejects_unknown_names():
    with pytest.raises(ValueError, match="Unknown task"):
        make_model("linear", "snow")
    with pytest.raises(ValueError, match="Unknown model"):
        make_model("svm", "temp")
