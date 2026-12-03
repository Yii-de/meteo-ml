import numpy as np
import pandas as pd

from meteo.features import build_features
from meteo.labels import forward_temp, make_dataset, rain_label
from tests.helpers import synthetic_weather


def test_features_do_not_use_future_data():
    """Corrupting future weather observations after time t must not alter features <= t."""
    df = synthetic_weather(n=120)
    t = 80
    base = build_features(df)

    tampered = df.copy()
    tampered.iloc[t + 1 :] *= 3.0
    after = build_features(tampered)

    pd.testing.assert_frame_equal(base.iloc[: t + 1], after.iloc[: t + 1])


def test_labels_alignment_for_temp_and_rain():
    df = synthetic_weather(n=30)
    ft = forward_temp(df["temp"], horizon=2)
    assert np.isclose(ft.iloc[0], df["temp"].iloc[2])
    assert ft.iloc[-2:].isna().all()

    rl = rain_label(df["precip"], threshold_mm=1.0, horizon=2)
    assert rl.iloc[-2:].isna().all()

    X, y, cur = make_dataset(build_features(df), df, task="rain", horizon=2, rain_threshold_mm=1.0)
    assert len(X) == len(y) == len(cur)
    assert not X.isna().any().any()
    assert X.index[-1] == df.index[-3]
