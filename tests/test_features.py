"""Causality and sanity tests for the weather feature set (owned by Member 2).

The golden rule (`docs/CONTRACTS.md` section 4.1): a feature at time `t` may only use
observations at `<= t`. Every test that tampers with the tail of the input and compares the
head of the output is a look-ahead guard; keep one for each new feature family.
"""

import numpy as np
import pandas as pd
import pytest

from meteo.features import (
    DAILY_WINDOWS,
    HOURLY_WINDOWS,
    add_cross_city_features,
    build_features,
    feature_windows,
    infer_timeframe,
)
from meteo.labels import forward_precip_sum, forward_temp, make_dataset, rain_label
from tests.helpers import synthetic_weather


def _tamper_after(df: pd.DataFrame, t: int) -> pd.DataFrame:
    """Corrupt every observation strictly after position `t` (shift + scale + sign flip)."""
    tampered = df.copy()
    tampered.iloc[t + 1 :] = tampered.iloc[t + 1 :] * -3.0 + 17.0
    return tampered


# --------------------------------------------------------------------------------------
# Look-ahead guards
# --------------------------------------------------------------------------------------


def test_features_do_not_use_future_data():
    """Corrupting future weather observations after time t must not alter features <= t."""
    df = synthetic_weather(n=120)
    t = 80
    base = build_features(df)
    after = build_features(_tamper_after(df, t))

    pd.testing.assert_frame_equal(base.iloc[: t + 1], after.iloc[: t + 1])


@pytest.mark.parametrize(("freq", "n", "t"), [("D", 400, 300), ("h", 800, 600)])
def test_features_do_not_use_future_data_for_both_timeframes(freq, n, t):
    """Same look-ahead guard on the 1d and 1h window sets (different rolling windows)."""
    df = synthetic_weather(n=n, freq=freq)
    base = build_features(df)
    after = build_features(_tamper_after(df, t))

    assert len(base.columns) > len(df.columns)
    pd.testing.assert_frame_equal(base.iloc[: t + 1], after.iloc[: t + 1])


def test_cross_city_features_do_not_use_future_data():
    """Corrupting a neighbour city's future observations must not alter features <= t."""
    df = synthetic_weather(n=200, seed=0)
    neighbours = {"danang": synthetic_weather(n=200, seed=1), "dalat": synthetic_weather(n=200, seed=2)}
    t = 150

    base = build_features(df, cross_city=neighbours)
    tampered = {city: _tamper_after(nb, t) for city, nb in neighbours.items()}
    after = build_features(df, cross_city=tampered)

    assert any(c.startswith("x_danang_") for c in base.columns)
    assert any(c.startswith("x_dalat_") for c in base.columns)
    pd.testing.assert_frame_equal(base.iloc[: t + 1], after.iloc[: t + 1])


def test_cross_city_alignment_uses_last_neighbour_bar_at_or_before_t():
    """A neighbour reporting on a coarser grid is forward-filled, never back-filled."""
    df = synthetic_weather(n=40, seed=0)
    neighbour = synthetic_weather(n=40, seed=1)
    sparse = neighbour.iloc[::4]  # neighbour observed every 4th day only

    out = add_cross_city_features(build_features(df), df, {"hcmc": sparse})
    aligned = out["x_hcmc_temp_lag0"]

    assert np.isclose(aligned.iloc[4], neighbour["temp"].iloc[4])
    # Days 5-7 have no fresh neighbour bar yet: they must repeat day 4, not peek at day 8.
    assert np.allclose(aligned.iloc[5:8], neighbour["temp"].iloc[4])
    assert not np.isclose(aligned.iloc[5], neighbour["temp"].iloc[8])


def test_cross_city_skips_the_local_city_frame():
    df = synthetic_weather(n=60, seed=0)
    out = build_features(df, cross_city={"hanoi": df, "danang": synthetic_weather(n=60, seed=1)})

    assert not any(c.startswith("x_hanoi_") for c in out.columns)
    assert any(c.startswith("x_danang_") for c in out.columns)


# --------------------------------------------------------------------------------------
# Contract guarantees: schema, no all-NaN / inf columns
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(("freq", "n"), [("D", 400), ("h", 800)])
def test_no_all_nan_and_no_inf_columns(freq, n):
    """DoD: on both 1d and 1h no feature column is entirely NaN and none contains inf."""
    df = synthetic_weather(n=n, freq=freq)
    f = build_features(df, cross_city={"danang": synthetic_weather(n=n, freq=freq, seed=1)})

    all_nan = [c for c in f.columns if f[c].isna().all()]
    assert all_nan == []
    assert np.isfinite(f.to_numpy(dtype=float)[~np.isnan(f.to_numpy(dtype=float))]).all()
    assert f.index.equals(df.index)
    assert f.columns.is_unique


def test_persistence_baseline_columns_are_preserved():
    """`PersistenceRegressor` / `PersistenceClassifier` read these two columns directly."""
    df = synthetic_weather(n=90)
    f = build_features(df)

    assert {"temp_lag0", "precip_lag0"} <= set(f.columns)
    pd.testing.assert_series_equal(f["temp_lag0"], df["temp"], check_names=False)
    pd.testing.assert_series_equal(f["precip_lag0"], df["precip"], check_names=False)


def test_warmup_nans_are_bounded_and_dataset_is_not_empty():
    """Warm-up NaNs are allowed, but must not swallow a 3-month series."""
    df = synthetic_weather(n=90)
    f = build_features(df)
    X, y, cur = make_dataset(f, df, task="temp", horizon=1)

    assert f.dropna().index[0] <= df.index[max(DAILY_WINDOWS) // 2]
    assert len(X) == len(y) == len(cur) > 60
    assert not X.isna().any().any()


def test_timeframe_inference_and_window_sets():
    assert infer_timeframe(synthetic_weather(n=10, freq="D").index) == "1d"
    assert infer_timeframe(synthetic_weather(n=10, freq="h").index) == "1h"
    assert feature_windows("1d") == DAILY_WINDOWS
    assert feature_windows("1h") == HOURLY_WINDOWS
    with pytest.raises(ValueError):
        feature_windows("1w")


# --------------------------------------------------------------------------------------
# Feature semantics
# --------------------------------------------------------------------------------------


def test_pressure_tendency_equals_change_over_the_window():
    """Once the window is full, `pressure_tendency_w` is p(t) - p(t - w)."""
    df = synthetic_weather(n=200)
    f = build_features(df)

    for w in DAILY_WINDOWS:
        expected = df["pressure"] - df["pressure"].shift(w)
        pd.testing.assert_series_equal(f[f"pressure_tendency_{w}"].iloc[w:], expected.iloc[w:], check_names=False)
    pd.testing.assert_series_equal(f["pressure_tendency_1"], df["pressure"].diff(), check_names=False)


def test_dry_and_wet_spell_lengths_count_consecutive_bars():
    df = synthetic_weather(n=10)
    df = df.assign(precip=[0.0, 0.0, 5.0, 7.0, 3.0, 0.0, 0.0, 0.0, 9.0, 0.0])
    f = build_features(df, rain_threshold_mm=1.0)

    assert f["wet_spell_len"].to_list() == [0, 0, 1, 2, 3, 0, 0, 0, 1, 0]
    assert f["dry_spell_len"].to_list() == [1, 2, 0, 0, 0, 1, 2, 3, 0, 1]


def test_wind_components_match_meteorological_convention():
    """wind_dir is the direction the wind blows *from*: a 0 deg (north) wind has v < 0."""
    df = synthetic_weather(n=5)
    df = df.assign(wind_speed=[10.0] * 5, wind_dir=[0.0, 90.0, 180.0, 270.0, 0.0])
    f = build_features(df)

    assert np.allclose(f["wind_u_lag0"].to_numpy(), [0.0, -10.0, 0.0, 10.0, 0.0], atol=1e-9)
    assert np.allclose(f["wind_v_lag0"].to_numpy(), [-10.0, 0.0, 10.0, 0.0, -10.0], atol=1e-9)
    assert np.allclose(np.hypot(f["wind_u_lag0"], f["wind_v_lag0"]), df["wind_speed"])


def test_clear_sky_index_survives_zero_radiation_nights():
    """Hourly night-time radiation is exactly 0: the ratio must stay finite and in [0, 1]."""
    df = synthetic_weather(n=240, freq="h")
    df = df.assign(radiation=np.where(df.index.hour.to_numpy() < 6, 0.0, df["radiation"]))
    col = f"clear_sky_index_{max(HOURLY_WINDOWS)}"
    csi = build_features(df)[col].dropna()

    assert np.isfinite(csi).all()
    assert csi.min() >= 0.0
    assert csi.max() <= 1.0 + 1e-9


def test_rolling_min_max_bracket_the_observation():
    df = synthetic_weather(n=200)
    f = build_features(df)
    w = max(DAILY_WINDOWS)
    mask = f[f"temp_roll{w}_min"].notna()

    assert (f.loc[mask, f"temp_roll{w}_min"] <= df.loc[mask, "temp"] + 1e-9).all()
    assert (f.loc[mask, f"temp_roll{w}_max"] >= df.loc[mask, "temp"] - 1e-9).all()
    assert (f.loc[mask, f"temp_roll{w}_range"] >= -1e-9).all()


def test_dew_point_spread_is_temperature_minus_dew_point():
    df = synthetic_weather(n=60)
    f = build_features(df)

    pd.testing.assert_series_equal(f["dew_point_spread"], df["temp"] - df["dew_point"], check_names=False)
    assert (f["dew_point_spread"] >= -1e-9).all()


# --------------------------------------------------------------------------------------
# Labels
# --------------------------------------------------------------------------------------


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


def test_forward_precip_sum_accumulates_the_next_h_bars():
    df = synthetic_weather(n=20)
    out = forward_precip_sum(df["precip"], horizon=3)

    assert np.isclose(out.iloc[0], df["precip"].iloc[1:4].sum())
    assert np.isclose(out.iloc[5], df["precip"].iloc[6:9].sum())
    assert out.iloc[-3:].isna().all()


@pytest.mark.parametrize("horizon", [0, -1])
def test_non_positive_horizons_are_rejected(horizon):
    df = synthetic_weather(n=20)
    with pytest.raises(ValueError):
        forward_temp(df["temp"], horizon=horizon)
    with pytest.raises(ValueError):
        rain_label(df["precip"], horizon=horizon)
    with pytest.raises(ValueError):
        make_dataset(build_features(df), df, task="rain", horizon=horizon)


def test_cross_city_skips_a_separately_loaded_frame_of_the_local_city_by_name():
    """A distinct-but-equal frame under the local city's key must not produce `x_<city>_*` columns."""
    df = synthetic_weather(n=60, seed=0)
    reloaded = df.copy()  # same city loaded a second time: `reloaded is df` is False
    neighbours = {"hanoi": reloaded, "danang": synthetic_weather(n=60, seed=1)}

    by_object = build_features(df, cross_city=neighbours)
    by_name = build_features(df, cross_city=neighbours, city="hanoi")

    assert any(c.startswith("x_hanoi_") for c in by_object.columns)  # old behaviour, no city given
    assert not any(c.startswith("x_hanoi_") for c in by_name.columns)
    assert any(c.startswith("x_danang_") for c in by_name.columns)


def test_pressure_tendency_with_interior_nan_stays_causal_and_finite_elsewhere():
    """A NaN pressure reading gives a partial-window tendency but never leaks future values."""
    df = synthetic_weather(n=60, seed=0)
    gappy = df.copy()
    gappy.iloc[30, gappy.columns.get_loc("pressure")] = np.nan

    clean = build_features(df)
    out = build_features(gappy)

    # Rows before the gap are untouched, i.e. the gap cannot influence the past.
    pd.testing.assert_frame_equal(clean.iloc[:30], out.iloc[:30])
    # With a full window and no gap the tendency is exactly p(t) - p(t - w).
    w = 7
    expected = df["pressure"] - df["pressure"].shift(w)
    assert np.allclose(clean[f"pressure_tendency_{w}"].iloc[w:], expected.iloc[w:])
    # Across the gap the value is a partial sum, not p(t) - p(t - w) (documented in features.py).
    assert not np.isclose(out[f"pressure_tendency_{w}"].iloc[31], expected.iloc[31])
