"""Offline tests for meteo.blend: source alignment, causality, EMOS and scores (synthetic data only)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import meteo.blend as bl
from meteo.analysis import brier_decomposition
from tests.helpers import synthetic_weather


def _nwp(weather: pd.DataFrame, bias: float, noise: float, seed: int, start: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = weather.index[start:]
    out = {}
    for n in (1, 2):
        out[f"temp_d{n}"] = weather["temp"].iloc[start:] + bias + rng.normal(0, noise * n, len(idx))
        out[f"precip_d{n}"] = (weather["precip"].iloc[start:] * (1 + rng.normal(0, 0.3, len(idx)))).clip(lower=0)
    return pd.DataFrame(out, index=idx)


@pytest.fixture
def setup():
    weather = synthetic_weather(n=700)
    nwp = {"good": _nwp(weather, 2.0, 0.4, 1, start=100), "noisy": _nwp(weather, -1.0, 1.5, 2, start=100)}
    return weather, nwp


def test_source_table_aligns_truth_persistence_and_lead(setup):
    weather, nwp = setup
    table = bl.source_table(weather, nwp, horizon=2)
    assert table.index[0] == weather.index[100]
    day = table.index[50]
    assert table.loc[day, "persistence_temp"] == weather.loc[day - pd.Timedelta(days=2), "temp"]
    assert table.loc[day, "good_temp"] == nwp["good"].loc[day, "temp_d2"]
    assert table.loc[day, "obs_precip"] == weather.loc[day, "precip"]
    with pytest.raises(ValueError):
        bl.source_table(weather, nwp, horizon=0)
    assert bl.source_table(weather, {}, horizon=1).empty


def test_climatology_ignores_days_after_the_cutoff(setup):
    weather, _ = setup
    cut = weather.index[400]
    base = bl.Climatology.fit(weather, cut, 1.0)
    tampered = weather.copy()
    tampered.loc[tampered.index >= cut, ["temp", "precip"]] = 99.0
    again = bl.Climatology.fit(tampered, cut, 1.0)
    np.testing.assert_allclose(base.temp_coef, again.temp_coef)
    np.testing.assert_allclose(base.rain_coef, again.rain_coef)
    probs = base.rain(weather.index)
    assert probs.min() >= 0.01 and probs.max() <= 0.99


def test_crps_gaussian_matches_known_values():
    assert bl.crps_gaussian(np.array([0.0]), np.array([0.0]), np.array([1.0]))[0] == pytest.approx(
        (np.sqrt(2) - 1) / np.sqrt(np.pi)
    )
    # Far from the mean the CRPS tends to the absolute error minus a constant.
    far = bl.crps_gaussian(np.array([10.0]), np.array([0.0]), np.array([1.0]))[0]
    assert far == pytest.approx(10.0 - 1 / np.sqrt(np.pi), abs=1e-6)


def test_emos_removes_bias_and_scales_spread():
    rng = np.random.default_rng(0)
    y = rng.normal(25, 3, 600)
    x = np.column_stack([y + 2.0 + rng.normal(0, 0.5, 600), y - 1.0 + rng.normal(0, 1.5, 600)])
    spread = np.abs(x[:, 0] - x[:, 1])
    emos = bl.Emos.fit(x, spread, y)
    mu, sigma = emos.predict(x, spread)
    assert np.abs(mu - y).mean() < np.abs(x[:, 0] - y).mean() / 2
    assert np.all(sigma > 0)


def test_walk_forward_blend_beats_the_raw_models(setup):
    weather, nwp = setup
    table = bl.source_table(weather, nwp, horizon=1)
    preds = bl.walk_forward_blend(table, weather, ["good", "noisy"], 1, train_min=200, test_size=60)
    assert preds["fold"].nunique() >= 5
    scores = bl.score(preds, [*bl.BASELINES, "good", "noisy", "nwp_mean", "blend"])
    assert scores.loc["blend", "mae"] < min(scores.loc[["good", "noisy", "nwp_mean", *bl.BASELINES], "mae"])
    assert scores.loc["blend", "crps"] < scores.loc["blend", "mae"]
    assert 0.65 < scores.loc["blend", "cover80"] < 0.95
    assert np.isnan(scores.loc["good", "cover80"]) and scores.loc["good", "crps"] == scores.loc["good", "mae"]
    assert scores.loc["blend", "bss_vs_clim"] > 0
    assert scores.loc["climatology", "bss_vs_clim"] == pytest.approx(0.0)
    assert scores.loc["nwp_mean", "crps_skill"] == pytest.approx(0.0) and scores.loc["nwp_mean", "bss"] == 0.0
    assert scores.loc["blend", "crps_skill"] > 0.5
    assert scores.loc["climatology", "crps_skill"] < 0 < scores.loc["blend", "bss"]


def test_skill_against_the_reference_uses_the_same_days():
    idx = pd.date_range("2024-01-01", periods=4, tz="UTC")
    preds = pd.DataFrame(
        {
            "obs_temp": [20.0, 20.0, 20.0, 20.0],
            "nwp_mean_temp": [21.0, 21.0, 23.0, 23.0],
            "late_temp": [np.nan, np.nan, 21.0, 21.0],
            "obs_rain": [0, 1, 0, 1],
            "nwp_mean_rain": [0.5, 0.5, 0.5, 0.5],
            "late_rain": [np.nan, np.nan, 0.0, 1.0],
        },
        index=idx,
    )
    s = bl.score(preds, ["late", "nwp_mean"])
    # On the two days "late" exists the reference errs by 3 degrees, so the skill is 1 - 1/3, not 1 - 1/2.
    assert s.loc["late", "crps_skill"] == pytest.approx(2 / 3)
    assert s.loc["late", "bss"] == pytest.approx(1.0) and s.loc["late", "n"] == 2
    assert np.isnan(s.loc["late", "bss_vs_clim"])


def test_walk_forward_blend_does_not_look_ahead(setup):
    weather, nwp = setup
    h = 2
    table = bl.source_table(weather, nwp, horizon=h)
    base = bl.walk_forward_blend(table, weather, ["good", "noisy"], h, train_min=200, test_size=60)
    fold_start = base.index[base["fold"] == 3][0]
    # Tamper with everything observed from the day before fold 3 starts on: earlier folds must not change.
    cut = fold_start - pd.Timedelta(days=1)
    w2 = weather.copy()
    w2.loc[w2.index >= cut, ["temp", "precip"]] += 50.0
    t2 = bl.source_table(w2, nwp, horizon=h)
    again = bl.walk_forward_blend(t2, w2, ["good", "noisy"], h, train_min=200, test_size=60)
    early = base.index[base["fold"] < 3]
    cols = ["blend_temp", "blend_sigma", "blend_spread_factor", "blend_rain", "climatology_temp"]
    pd.testing.assert_frame_equal(base.loc[early, cols], again.loc[early, cols])


def test_models_with_little_training_history_are_left_out(setup):
    weather, nwp = setup
    nwp = {**nwp, "late": _nwp(weather, 0.0, 0.1, 3, start=650)}
    table = bl.source_table(weather, nwp, horizon=1)
    preds = bl.walk_forward_blend(table, weather, ["good", "noisy", "late"], 1, train_min=200, test_size=60)
    # "late" is scored where it exists but never enters the blend, so the blend stays well defined everywhere.
    assert preds["blend_temp"].notna().all()
    assert preds["late_temp"].notna().sum() == len(preds.loc[preds.index >= weather.index[650]])
    both = bl.common_days(preds, ["good", "late"])
    assert len(both) == preds["late_temp"].notna().sum()


def test_walk_forward_blend_with_too_little_data(setup):
    weather, nwp = setup
    table = bl.source_table(weather, nwp, horizon=1).iloc[:150]
    assert bl.walk_forward_blend(table, weather, ["good"], 1, train_min=200, test_size=60).empty


def test_nwp_mean_averages_only_the_ensemble_and_skips_missing_rain(setup):
    weather, nwp = setup
    nwp["good"].loc[nwp["good"].index[400:], "precip_d1"] = np.nan
    table = bl.source_table(weather, nwp, horizon=1)
    preds = bl.walk_forward_blend(table, weather, ["good", "noisy"], 1, train_min=200, test_size=60, ensemble=["noisy"])
    pd.testing.assert_series_equal(preds["nwp_mean_temp"], preds["noisy_temp"], check_names=False)
    late = preds.index[preds.index >= nwp["good"].index[400]]
    pd.testing.assert_series_equal(preds.loc[late, "nwp_mean_rain"], preds.loc[late, "noisy_rain"], check_names=False)
    both = bl.walk_forward_blend(table, weather, ["good", "noisy"], 1, train_min=200, test_size=60)
    # "good" has no rain forecast on the late days, so the share of wet models is the other model alone.
    pd.testing.assert_series_equal(both.loc[late, "nwp_mean_rain"], both.loc[late, "noisy_rain"], check_names=False)


def test_leaderboard_ranks_sources_by_skill_within_each_city_and_horizon():
    a = pd.DataFrame(
        {"n": 1, "crps_skill": [0.4, -0.5, 0.1], "crps": [0.5, 0.9, 0.7]},
        index=pd.Index(["blend", "persistence", "gfs"], name="source"),
    )
    # "gfs" has the lower raw CRPS (a shorter, easier period) but less skill on its own days: skill decides.
    b = pd.DataFrame(
        {"n": [1000, 100], "crps_skill": [0.3, 0.2], "crps": [1.2, 1.0]},
        index=pd.Index(["blend", "gfs"], name="source"),
    )
    board = bl.leaderboard({("hanoi", 1): a, ("hanoi", 3): b})
    assert board[["city", "horizon", "source", "rank"]].values.tolist() == [
        ["hanoi", 1, "blend", 1],
        ["hanoi", 1, "gfs", 2],
        ["hanoi", 1, "persistence", 3],
        ["hanoi", 3, "blend", 1],
        ["hanoi", 3, "gfs", 2],
    ]
    assert bl.leaderboard({}).empty


def test_rolling_window_lets_a_late_model_into_the_blend(setup):
    weather, nwp = setup
    nwp = {**nwp, "late": _nwp(weather, 0.0, 0.05, 3, start=450)}
    table = bl.source_table(weather, nwp, horizon=1)
    models = ["good", "noisy", "late"]
    expanding = bl.walk_forward_blend(table, weather, models, 1, train_min=200, test_size=30)
    rolling = bl.walk_forward_blend(table, weather, models, 1, train_min=200, test_size=30, window=60)
    # Over the last month "late" covers the whole 60-day window but < 50% of the expanding window.
    last = expanding.index[expanding["fold"] == expanding["fold"].max()]
    err_expanding = (expanding.loc[last, "blend_temp"] - expanding.loc[last, "obs_temp"]).abs().mean()
    err_rolling = (rolling.loc[last, "blend_temp"] - rolling.loc[last, "obs_temp"]).abs().mean()
    assert err_rolling < err_expanding / 2


@pytest.mark.parametrize(
    ("blend", "released", "expected"),
    [
        ({}, False, "2025-01-01"),
        ({"holdout_start": "2026-01-01"}, False, "2025-01-01"),
        ({"holdout_start": "2026-01-01"}, True, "2026-01-01"),
        ({"holdout_start": "2024-07-01"}, False, "2024-07-01"),
    ],
)
def test_blend_design_extends_past_the_era5_holdout_only_after_its_release(blend, released, expected):
    cfg = {"holdout_start": "2025-01-01", "blend": blend, "holdout_released": released}
    end, reason = bl.blend_design_end(cfg)
    assert end == pd.Timestamp(expected, tz="UTC")
    assert ("not released" in reason) == (expected == "2025-01-01" and "holdout_start" in blend)


def test_leaderboard_leaves_out_sources_without_forecasts():
    table = pd.DataFrame(
        {"n": [300, 0], "crps_skill": [0.3, np.nan], "crps": [0.5, np.nan]},
        index=pd.Index(["blend", "ecmwf_aifs"], name="source"),
    )
    board = bl.leaderboard({("hanoi", 1): table})
    assert board["source"].tolist() == ["blend"] and board["rank"].tolist() == [1]


def test_spread_factor_uses_only_days_observed_by_the_issue_day():
    idx = pd.date_range("2024-01-01", periods=100, tz="UTC")
    z = pd.Series(2.0, index=idx)
    z.iloc[80:] = 100.0  # observed after the issue day: must be ignored
    assert bl.spread_factor(z, idx[79], min_days=60) == pytest.approx(2.0)
    assert bl.spread_factor(z, idx[30], min_days=60) == 1.0  # not enough history yet
    assert bl.spread_factor(pd.Series(10.0, index=idx), idx[-1], min_days=60) == 3.0  # clipped
    assert bl.spread_factor(pd.Series(0.1, index=idx), idx[-1], min_days=60) == 0.5
    assert bl.spread_factor(pd.Series(dtype=float), idx[-1]) == 1.0


def test_recalibration_widens_an_overconfident_blend():
    # Eight noisy, redundant sources on a short window: EMOS overfits its training days and is overconfident.
    weather = synthetic_weather(n=400)
    nwp = {f"m{i}": _nwp(weather, 0.5 * (i % 3), 1.2, 10 + i) for i in range(8)}
    table = bl.source_table(weather, nwp, horizon=1)
    kw = {"train_min": 60, "test_size": 20, "window": 40}
    raw = bl.walk_forward_blend(table, weather, list(nwp), 1, recalibrate=False, **kw)
    fixed = bl.walk_forward_blend(table, weather, list(nwp), 1, **kw)
    later = raw.index[raw.index >= raw.index[0] + pd.Timedelta(days=120)]
    cover_raw = bl.score(raw.loc[later], ["blend", "nwp_mean"]).loc["blend", "cover80"]
    cover_fixed = bl.score(fixed.loc[later], ["blend", "nwp_mean"]).loc["blend", "cover80"]
    assert cover_raw < 0.75
    assert abs(cover_fixed - 0.8) < abs(cover_raw - 0.8)
    assert (fixed.loc[later, "blend_spread_factor"] > 1).all()
    pd.testing.assert_series_equal(raw["blend_temp"], fixed["blend_temp"])


def test_blend_settings_fall_back_to_config_only_when_unset():
    cfg = {"blend": {"train_min": 400, "window": 180}}
    assert bl.blend_settings(cfg) == (400, 180)
    assert bl.blend_settings(cfg, train_min=200, window=0) == (200, 0)  # 0 is a value, not "unset"
    assert bl.blend_settings({}) == (365, None)


def _live(weather, nwp, today, shift=0.0):
    """Today's runs: every model forecasts the last observation + N degrees for `today + N`, optionally shifted."""
    out = {}
    for name in nwp:
        live = pd.DataFrame(index=pd.DatetimeIndex([today + pd.Timedelta(days=n) for n in (1, 2)], name="time"))
        for n in (1, 2):
            target = today + pd.Timedelta(days=n)
            live[f"temp_d{n}"] = np.where(live.index == target, weather["temp"].iloc[-1] + shift + n, np.nan)
            live[f"precip_d{n}"] = np.where(live.index == target, 2.0, np.nan)
        out[name] = live
    return out


def test_live_blend_gives_a_calibrated_interval_for_each_lead(setup):
    weather, nwp = setup
    today = weather.index[-1] + pd.Timedelta(days=1)
    out = bl.live_blend(weather, nwp, _live(weather, nwp, today), today=today, window=120, lead_days=(1, 2))
    assert list(out.index) == [today + pd.Timedelta(days=1), today + pd.Timedelta(days=2)]
    assert (out["blend_lo80"] < out["blend_temp"]).all() and (out["blend_temp"] < out["blend_hi80"]).all()
    assert out["blend_rain"].between(0, 1).all()
    assert (out["spread_factor"] > 0).all() and out.attrs["last_obs"] == weather.index[-1]
    assert out.loc[out.index[0], "good_temp"] == pytest.approx(weather["temp"].iloc[-1] + 1)
    # The "good" model runs 2 degrees warm in the archive; the blend learns to correct that.
    assert out["blend_temp"].iloc[0] < out["nwp_mean_temp"].iloc[0]


def test_live_blend_follows_todays_runs_and_survives_missing_ones(setup):
    weather, nwp = setup
    today = weather.index[-1] + pd.Timedelta(days=1)
    base = bl.live_blend(weather, nwp, _live(weather, nwp, today), today=today, window=120, lead_days=(1,))
    warm = bl.live_blend(weather, nwp, _live(weather, nwp, today, shift=3.0), today=today, window=120, lead_days=(1,))
    assert warm["blend_temp"].iloc[0] > base["blend_temp"].iloc[0] + 1
    none = bl.live_blend(weather, nwp, {}, today=today, window=120, lead_days=(1,))
    assert np.isnan(none["blend_temp"].iloc[0]) and np.isnan(none["nwp_mean_temp"].iloc[0])


def test_live_blend_accepts_a_naive_today_as_utc(setup):
    weather, nwp = setup
    today = weather.index[-1] + pd.Timedelta(days=1)
    naive = today.tz_localize(None).strftime("%Y-%m-%d")
    out = bl.live_blend(weather, nwp, _live(weather, nwp, today), today=naive, window=120, lead_days=(1,))
    ref = bl.live_blend(weather, nwp, _live(weather, nwp, today), today=today, window=120, lead_days=(1,))
    pd.testing.assert_frame_equal(out, ref)


def test_source_table_can_lag_persistence_further_than_the_lead(setup):
    weather, nwp = setup
    table = bl.source_table(weather, nwp, horizon=1, persistence_lag=3)
    day = table.index[50]
    assert table.loc[day, "persistence_temp"] == weather.loc[day - pd.Timedelta(days=3), "temp"]
    assert table.loc[day, "good_temp"] == nwp["good"].loc[day, "temp_d1"]
    with pytest.raises(ValueError):
        bl.source_table(weather, nwp, horizon=2, persistence_lag=1)


def test_live_blend_trains_on_the_persistence_lag_it_forecasts_with(setup, monkeypatch):
    weather, nwp = setup
    today = weather.index[-1] + pd.Timedelta(days=1)  # today has not closed: the last observation is yesterday
    lags = []
    real = bl.source_table

    def spy(weather, sources, horizon, **kw):
        lags.append((horizon, kw.get("persistence_lag", horizon)))
        return real(weather, sources, horizon, **kw)

    monkeypatch.setattr(bl, "source_table", spy)
    bl.live_blend(weather, nwp, _live(weather, nwp, today), today=today, window=120, lead_days=(1, 2))
    assert lags == [(1, 2), (2, 3)]  # target today + h is h + 1 days after the last observation


def test_foundation_names_select_none_all_or_the_named_models():
    from meteo.foundation import FOUNDATION_MODELS

    assert bl.foundation_names() == bl.foundation_names(False) == bl.foundation_names([]) == []
    assert bl.foundation_names(True) == list(FOUNDATION_MODELS)
    assert bl.foundation_names(["timesfm"]) == ["timesfm"]
    assert bl.foundation_names(["timesfm", "chronos", "timesfm"]) == ["timesfm", "chronos"]
    with pytest.raises(ValueError, match="Unknown foundation model"):
        bl.foundation_names(["moirai"])


def test_cli_foundation_flags_stay_backward_compatible():
    from meteo.foundation import FOUNDATION_MODELS

    assert bl.parse_args([]).foundation_names == []
    assert bl.parse_args(["--foundation"]).foundation_names == list(FOUNDATION_MODELS)  # old flag: all models
    assert bl.parse_args(["--foundation-model", "timesfm"]).foundation_names == ["timesfm"]
    both = bl.parse_args(["--foundation", "--foundation-model", "chronos"])
    assert both.foundation_names == ["chronos"]  # the named model wins over the bare flag
    with pytest.raises(SystemExit):
        bl.parse_args(["--foundation-model", "moirai"])


# ---------------------------------------------------------------------------------------------------------------
# Rain calibration and extra rain features


CHANGES_RAIN = [{"rain_calibration": "isotonic"}, {"rain_calibration": "platt"}, {"rain_features": ("wet5", "season")}]
COMBINED = {"rain_calibration": "isotonic", "rain_features": ("wet5", "season")}


def _drifting_rain(n: int = 900, seed: int = 4):
    """One score x per day; rain turns more likely in the last quarter than the logistic regression learnt."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 1))
    shift = np.where(np.arange(n) < int(n * 0.75), -1.0, 1.0)
    wet = (rng.random(n) < 1 / (1 + np.exp(-(x[:, 0] + shift)))).astype(int)
    return x, wet


@pytest.mark.parametrize("method", bl.RAIN_CALIBRATIONS)
def test_calibration_on_the_last_days_corrects_a_drift_the_logit_has_not_seen(method):
    x, wet = _drifting_rain()
    rng = np.random.default_rng(9)
    x_new = rng.normal(size=(4000, 1))
    wet_new = (rng.random(4000) < 1 / (1 + np.exp(-(x_new[:, 0] + 1.0)))).astype(int)  # the recent regime goes on

    def brier(model):
        return float(np.mean((model.predict(x_new) - wet_new) ** 2))

    plain, calibrated = bl.RainModel(x, wet), bl.RainModel(x, wet, method)
    assert calibrated.method == method and plain.method is None
    assert brier(calibrated) < brier(plain) - 0.01


def test_calibration_improves_reliability_on_over_confident_probabilities():
    rng = np.random.default_rng(1)
    x = rng.uniform(size=(2000, 1))
    wet = (rng.random(2000) < np.where(x[:, 0] < 0.6, 0.05, 0.9)).astype(int)  # a step: not a logistic curve
    plain, iso = bl.RainModel(x, wet), bl.RainModel(x, wet, "isotonic")
    x_new = rng.uniform(size=(6000, 1))
    wet_new = (rng.random(6000) < np.where(x_new[:, 0] < 0.6, 0.05, 0.9)).astype(int)
    idx = pd.date_range("2024-01-01", periods=6000, freq="D", tz="UTC")

    def reliability(model):
        p = model.predict(x_new)
        frame = pd.DataFrame({"y_true": wet_new, "y_pred": p, "proba": p}, index=idx)
        return brier_decomposition(frame, n_bins=10)["reliability"]

    assert reliability(iso) < reliability(plain)


def test_rain_model_falls_back_to_the_plain_logit_when_it_cannot_calibrate():
    x, wet = _drifting_rain(n=900)
    plain = bl.RainModel(x, wet).predict(x)
    # Too few days for the calibration tail.
    short = bl.RainModel(x[:100], wet[:100], "isotonic")
    assert short.method is None
    np.testing.assert_allclose(short.predict(x), bl.RainModel(x[:100], wet[:100]).predict(x))
    # The tail has no wet day (so there is nothing to calibrate on).
    dry_tail = wet.copy()
    dry_tail[-225:] = 0
    model = bl.RainModel(x, dry_tail, "platt")
    assert model.method is None
    np.testing.assert_allclose(model.predict(x), bl.RainModel(x, dry_tail).predict(x))
    # The head has one class only.
    dry_head = wet.copy()
    dry_head[:-225] = 0
    assert bl.RainModel(x, dry_head, "isotonic").method is None
    assert plain.shape == (900,)


def test_rain_model_without_both_classes_returns_none_and_rejects_unknown_methods():
    x = np.arange(10.0).reshape(-1, 1)
    model = bl.RainModel(x, np.zeros(10, dtype=int), "isotonic")
    assert not model.fitted and model.predict(x) is None
    with pytest.raises(ValueError, match="Unknown rain calibration"):
        bl.RainModel(x, np.arange(10) % 2, "bogus")


def test_isotonic_probabilities_stay_in_the_unit_interval_for_new_extremes():
    x, wet = _drifting_rain()
    p = bl.RainModel(x, wet, "isotonic").predict(np.array([[-50.0], [0.0], [50.0]]))
    assert ((p >= 0) & (p <= 1)).all()


def test_rain_features_add_columns_without_changing_the_others(setup):
    weather, nwp = setup
    table = bl.source_table(weather, nwp, horizon=1).dropna(subset=["good_precip", "noisy_precip"])
    clim = bl.Climatology.fit(weather, table.index[-1], 1.0)
    *_, base = bl._features(table, ["good", "noisy"], clim, 1.0)
    *_, extra = bl._features(table, ["good", "noisy"], clim, 1.0, ("wet5", "season"))
    assert extra.shape[1] == base.shape[1] + 3
    np.testing.assert_allclose(extra[:, : base.shape[1]], base)
    rains = table[["good_precip", "noisy_precip"]]
    np.testing.assert_allclose(extra[:, base.shape[1]], (rains > bl.HEAVY_RAIN_MM).mean(axis=1))
    angle = 2 * np.pi * (table.index.day_of_year.to_numpy() - 1) / 365.25
    np.testing.assert_allclose(extra[:, -2:], np.column_stack([np.sin(angle), np.cos(angle)]))


def test_season_feature_depends_on_the_calendar_only(setup):
    weather, nwp = setup
    table = bl.source_table(weather, nwp, horizon=1).dropna(subset=["good_precip", "noisy_precip"])
    clim = bl.Climatology.fit(weather, table.index[-1], 1.0)
    shifted = table.copy()
    shifted[["good_precip", "noisy_precip", "persistence_precip", "obs_precip"]] *= 3.0
    a = bl._features(table, ["good", "noisy"], clim, 1.0, ("season",))[2][:, -2:]
    b = bl._features(shifted, ["good", "noisy"], clim, 1.0, ("season",))[2][:, -2:]
    np.testing.assert_allclose(a, b)


def test_walk_forward_blend_rejects_an_unknown_rain_feature(setup):
    weather, nwp = setup
    table = bl.source_table(weather, nwp, horizon=1)
    with pytest.raises(ValueError, match="Unknown rain feature"):
        bl.walk_forward_blend(table, weather, ["good", "noisy"], 1, rain_features=("humidity",))


@pytest.mark.parametrize("variant", CHANGES_RAIN)
def test_calibrated_blend_changes_only_the_rain_probability(setup, variant):
    weather, nwp = setup
    table = bl.source_table(weather, nwp, horizon=1)
    base = bl.walk_forward_blend(table, weather, ["good", "noisy"], 1, train_min=250, test_size=60)
    alt = bl.walk_forward_blend(table, weather, ["good", "noisy"], 1, train_min=250, test_size=60, **variant)
    pd.testing.assert_frame_equal(base.drop(columns="blend_rain"), alt.drop(columns="blend_rain"))
    assert not np.allclose(base["blend_rain"], alt["blend_rain"])
    assert alt["blend_rain"].between(0, 1).all()


@pytest.mark.parametrize("variant", [*CHANGES_RAIN, COMBINED])
def test_rain_calibration_does_not_look_ahead(setup, variant):
    weather, nwp = setup
    h = 2
    table = bl.source_table(weather, nwp, horizon=h)
    kwargs = {"train_min": 250, "test_size": 60, **variant}
    base = bl.walk_forward_blend(table, weather, ["good", "noisy"], h, **kwargs)
    # Make everything observed on or after the first test day of fold k absurd: the first `h` test days of that fold
    # are issued before (their persistence reads the day `h` earlier), so neither the calibrator nor the fit of
    # fold k, nor the folds before it, may react.
    for fold in (2, 4):
        first = base.index[base["fold"] == fold][0]
        w2 = weather.copy()
        w2.loc[w2.index >= first, ["temp", "precip"]] = [-40.0, 400.0]
        again = bl.walk_forward_blend(bl.source_table(w2, nwp, horizon=h), w2, ["good", "noisy"], h, **kwargs)
        keep = base.index[base["fold"] < fold].union(base.index[base["fold"] == fold][:h])
        pd.testing.assert_series_equal(base.loc[keep, "blend_rain"], again.loc[keep, "blend_rain"])


def test_rain_calibration_ignores_the_labels_of_the_calibration_gap(setup):
    weather, nwp = setup
    h = 2
    table = bl.source_table(weather, nwp, horizon=h)
    kwargs = {"train_min": 250, "test_size": 60, "rain_calibration": "isotonic"}
    base = bl.walk_forward_blend(table, weather, ["good", "noisy"], h, **kwargs)
    fold = 3
    first = base.index[base["fold"] == fold][0]
    gap_days = weather.index[(weather.index > first - pd.Timedelta(days=h)) & (weather.index <= first)]
    w2 = weather.copy()
    w2.loc[gap_days, "precip"] = 500.0  # days inside the embargo window of the fold: never in its training set
    again = bl.walk_forward_blend(bl.source_table(w2, nwp, horizon=h), w2, ["good", "noisy"], h, **kwargs)
    first_day = base.index[base["fold"] == fold][0]
    assert base.loc[first_day, "blend_rain"] == pytest.approx(again.loc[first_day, "blend_rain"])


def test_calibration_is_active_with_the_default_rolling_window_of_config():
    x, wet = _drifting_rain(n=180)  # `blend.window: 180` days: 25% is 45 days, enough to calibrate
    assert bl.RainModel(x, wet, "platt").method == "platt"
    assert bl.RainModel(x, wet, "isotonic", share=0.4).method == "isotonic"
    assert bl.RainModel(x, wet, "isotonic", share=0.1).method is None  # 18 days: below `MIN_CALIBRATION_DAYS`


def test_the_calibration_share_reaches_the_fold_fit(setup):
    weather, nwp = setup
    table = bl.source_table(weather, nwp, horizon=1)
    kwargs = {"train_min": 250, "test_size": 60, "rain_calibration": "platt"}
    a = bl.walk_forward_blend(table, weather, ["good", "noisy"], 1, **kwargs)
    b = bl.walk_forward_blend(table, weather, ["good", "noisy"], 1, rain_calibration_share=0.5, **kwargs)
    assert not np.allclose(a["blend_rain"], b["blend_rain"])


def test_rain_calibration_leaves_an_embargo_of_gap_days_before_its_tail():
    x, wet = _drifting_rain(n=400)
    n_tail, gap = int(400 * bl.CALIBRATION_SHARE), 3
    embargo = slice(400 - n_tail - gap, 400 - n_tail)  # the `gap` days just before the calibration tail
    flipped = wet.copy()
    flipped[embargo] = 1 - flipped[embargo]

    def proba(labels, gap):
        model = bl.RainModel(x, labels, "platt", gap=gap)
        assert model.method == "platt"
        return model.predict(x)

    np.testing.assert_allclose(proba(wet, gap), proba(flipped, gap))  # embargoed labels reach neither fit
    assert not np.allclose(proba(wet, 0), proba(flipped, 0))  # without the embargo they are in the logit's days


def test_rain_model_falls_back_when_the_embargo_leaves_too_few_days():
    x, wet = _drifting_rain(n=180)
    assert bl.RainModel(x, wet, "isotonic", gap=135).method is None  # 180 - 45 - 135: no day left to fit
    np.testing.assert_allclose(bl.RainModel(x, wet, "isotonic", gap=135).predict(x), bl.RainModel(x, wet).predict(x))
