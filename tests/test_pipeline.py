from meteo.pipeline import load_config, run_experiment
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
