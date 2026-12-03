import numpy as np

from meteo.decision import economic_value, expected_expense
from meteo.features import build_features
from meteo.labels import make_dataset
from meteo.metrics import critical_success_index, skill_score
from meteo.validation import run_walk_forward, walk_forward_splits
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


def test_offline_walk_forward_runs_for_baselines_and_linear():
    df = synthetic_weather(n=160)
    X, y, _ = make_dataset(build_features(df), df, task="rain", horizon=1)
    for model_name in ("persistence", "climatology", "linear"):
        res = run_walk_forward(model_name, "rain", X, y, train_min=80, test_size=20, gap=1)
        assert not res.predictions.empty
        assert {"y_true", "y_pred", "proba", "fold"}.issubset(res.predictions.columns)


def test_metrics_and_cost_loss_sanity():
    assert skill_score(2.0, 4.0) == 0.5
    assert critical_success_index([1, 0, 1, 0], [1, 1, 0, 0]) == 1 / 3
    y = np.array([1, 0, 1, 0])
    perfect = np.array([1.0, 0.0, 1.0, 0.0])
    assert expected_expense(y, perfect, cost_loss_ratio=0.2) == 0.1
    assert np.isclose(economic_value(y, perfect, climatology_rate=0.5, cost_loss_ratio=0.2), 1.0)
