"""Tests for seasonal error analysis and reliability bins (owned by Member 2). Offline, synthetic only."""

import numpy as np
import pandas as pd
import pytest

from meteo.analysis import (
    RAINY_MONTHS,
    assert_design_only,
    brier_decomposition,
    error_by_month,
    error_by_season,
    expected_calibration_error,
    rain_reliability_table,
    region_of,
    reliability_bins,
    season_labels,
)


def _rain_predictions(n: int = 730, seed: int = 0) -> pd.DataFrame:
    """Two years of daily probabilistic forecasts whose true rain frequency equals the forecast."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01", periods=n, freq="D", tz="UTC")
    proba = rng.uniform(0.0, 1.0, n)
    y = (rng.random(n) < proba).astype(int)
    return pd.DataFrame({"y_true": y, "y_pred": (proba >= 0.5).astype(int), "proba": proba, "fold": 0}, index=idx)


def _temp_predictions(n: int = 730, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01", periods=n, freq="D", tz="UTC")
    y = 25.0 + rng.normal(0, 2.0, n)
    return pd.DataFrame({"y_true": y, "y_pred": y + 0.5, "fold": 0}, index=idx)


# --------------------------------------------------------------------------------------
# By month / by season
# --------------------------------------------------------------------------------------


def test_error_by_month_counts_match_the_calendar():
    preds = _rain_predictions()
    table = error_by_month(preds, "rain")

    expected = preds.groupby(preds.index.month).size()
    assert list(table.index) == list(range(1, 13))
    assert table["n"].to_dict() == expected.to_dict()
    assert table["n"].sum() == len(preds)


def test_error_by_month_omits_months_without_predictions():
    preds = _rain_predictions(n=90)  # Jan-Mar 2022 only
    table = error_by_month(preds, "rain")
    assert list(table.index) == [1, 2, 3]


def test_error_by_month_temp_metrics_are_exact_for_constant_bias():
    table = error_by_month(_temp_predictions(), "temp")

    assert np.allclose(table["bias"], 0.5)
    assert np.allclose(table["mae"], 0.5)
    assert np.allclose(table["rmse"], 0.5)


def test_error_by_month_rain_metrics_match_a_manual_computation():
    preds = _rain_predictions()
    table = error_by_month(preds, "rain")

    jan = preds[preds.index.month == 1]
    assert table.loc[1, "brier"] == pytest.approx(np.mean((jan["proba"] - jan["y_true"]) ** 2))
    assert table.loc[1, "rain_rate"] == pytest.approx(jan["y_true"].mean())
    assert table.loc[1, "mean_proba"] == pytest.approx(jan["proba"].mean())


@pytest.mark.parametrize(
    ("city", "region"), [("hanoi", "north"), ("danang", "central"), ("hcmc", "south"), ("dalat", "south")]
)
def test_error_by_season_counts_follow_the_regional_calendar(city, region):
    preds = _rain_predictions()
    table = error_by_season(preds, "rain", city=city)

    rainy = preds.index.month.isin(RAINY_MONTHS[region])
    assert set(table.index) == {"rainy", "dry"}
    assert table.loc["rainy", "n"] == int(rainy.sum())
    assert table.loc["dry", "n"] == int((~rainy).sum())
    assert table["n"].sum() == len(preds)


def test_seasons_differ_between_regions_for_the_same_month():
    idx = pd.DatetimeIndex(["2022-01-15", "2022-07-15", "2022-11-15"], tz="UTC")

    assert season_labels(idx, city="hanoi").tolist() == ["dry", "rainy", "dry"]
    assert season_labels(idx, city="danang").tolist() == ["dry", "dry", "rainy"]
    assert season_labels(idx, region="south").tolist() == ["dry", "rainy", "rainy"]


def test_season_requires_exactly_one_of_city_or_region():
    idx = pd.date_range("2022-01-01", periods=3, freq="D", tz="UTC")
    with pytest.raises(ValueError, match="exactly one"):
        season_labels(idx)
    with pytest.raises(ValueError, match="exactly one"):
        season_labels(idx, city="hanoi", region="north")
    with pytest.raises(ValueError, match="Unknown city"):
        region_of("paris")
    with pytest.raises(ValueError, match="Unknown region"):
        season_labels(idx, region="west")


def test_single_class_month_does_not_crash():
    preds = _rain_predictions()
    preds.loc[preds.index.month == 1, "y_true"] = 0
    table = error_by_month(preds, "rain")

    assert table.loc[1, "rain_rate"] == 0.0
    assert np.isnan(table.loc[1, "pr_auc"])


# --------------------------------------------------------------------------------------
# Reliability bins
# --------------------------------------------------------------------------------------


def test_reliability_bin_counts_and_frequencies_match_hand_built_data():
    idx = pd.date_range("2022-01-01", periods=8, freq="D", tz="UTC")
    preds = pd.DataFrame(
        {
            "y_true": [0, 1, 1, 1, 0, 0, 1, 1],
            "proba": [0.05, 0.15, 0.45, 0.45, 0.45, 0.95, 0.95, 1.0],
        },
        index=idx,
    )
    preds["y_pred"] = (preds["proba"] >= 0.5).astype(int)

    bins = reliability_bins(preds, n_bins=10)

    assert len(bins) == 10
    assert bins["n"].tolist() == [1, 1, 0, 0, 3, 0, 0, 0, 0, 3]
    assert bins.loc[4, "observed_freq"] == pytest.approx(2 / 3)
    assert bins.loc[4, "mean_proba"] == pytest.approx(0.45)
    assert bins.loc[4, "gap"] == pytest.approx(2 / 3 - 0.45)
    # proba == 1.0 belongs to the last bin; 0.95, 0.95, 1.0 -> 2 of 3 rainy.
    assert bins.loc[9, "n"] == 3
    assert bins.loc[9, "observed_freq"] == pytest.approx(2 / 3)
    assert bins[bins["n"] == 0][["mean_proba", "observed_freq", "gap"]].isna().all().all()
    assert bins["n"].sum() == len(preds)


def test_reliability_bins_are_calibrated_on_a_calibrated_simulation():
    preds = _rain_predictions(n=20000, seed=3)
    bins = reliability_bins(preds, n_bins=10)

    assert bins["n"].sum() == len(preds)
    assert (bins["gap"].abs() < 0.05).all()
    assert expected_calibration_error(bins) < 0.02


def test_reliability_bins_expose_overconfidence():
    """Forecasts that always claim 0.9 while rain happens 50% of the time must show a -0.4 gap."""
    idx = pd.date_range("2022-01-01", periods=1000, freq="D", tz="UTC")
    y = np.tile([0, 1], 500)
    preds = pd.DataFrame({"y_true": y, "y_pred": 1, "proba": 0.9}, index=idx)

    bins = reliability_bins(preds, n_bins=10)

    assert bins.loc[9, "n"] == 1000
    assert bins.loc[9, "gap"] == pytest.approx(-0.4)
    assert expected_calibration_error(bins) == pytest.approx(0.4)


def test_reliability_bins_validate_inputs():
    preds = _rain_predictions(n=30)
    with pytest.raises(ValueError, match="n_bins"):
        reliability_bins(preds, n_bins=0)
    bad = preds.copy()
    bad.iloc[0, bad.columns.get_loc("proba")] = 1.2
    with pytest.raises(ValueError, match=r"within \[0, 1\]"):
        reliability_bins(bad)
    with pytest.raises(ValueError, match="missing column"):
        reliability_bins(preds.drop(columns="proba"))


def test_expected_calibration_error_of_empty_table_is_nan():
    empty = reliability_bins(_rain_predictions(n=5).iloc[:0])
    assert np.isnan(expected_calibration_error(empty))


# --------------------------------------------------------------------------------------
# Design-only guard
# --------------------------------------------------------------------------------------


def test_holdout_predictions_are_rejected():
    preds = _rain_predictions()  # 2022-01-01 .. 2023-12-31

    error_by_month(preds, "rain", holdout_start="2024-01-01")  # entirely before: fine
    for call in (
        lambda: error_by_month(preds, "rain", holdout_start="2023-06-01"),
        lambda: error_by_season(preds, "rain", city="hanoi", holdout_start="2023-06-01"),
        lambda: reliability_bins(preds, holdout_start="2023-06-01"),
    ):
        with pytest.raises(ValueError, match="holdout_start"):
            call()


def test_holdout_boundary_is_exclusive_and_timezone_safe():
    idx = pd.DatetimeIndex(["2024-12-31"], tz="UTC")
    frame = pd.DataFrame({"y_true": [1], "y_pred": [1]}, index=idx)

    assert_design_only(frame, "2025-01-01")
    assert_design_only(frame, pd.Timestamp("2025-01-01", tz="Asia/Bangkok"))
    with pytest.raises(ValueError):
        assert_design_only(frame, "2024-12-31")  # a bar exactly at holdout_start is holdout


def test_unsupported_task_is_rejected():
    with pytest.raises(ValueError, match="Unsupported task"):
        error_by_month(_rain_predictions(n=30), "snow")


def test_predictions_without_a_datetime_index_are_rejected():
    preds = _rain_predictions(n=30).reset_index(drop=True)
    with pytest.raises(ValueError, match="DatetimeIndex"):
        error_by_month(preds, "rain")


def _rain_frame(proba, y):
    proba = np.asarray(proba, dtype=float)
    idx = pd.date_range("2024-01-01", periods=len(proba), freq="D", tz="UTC")
    return pd.DataFrame({"y_true": np.asarray(y, dtype=float), "y_pred": proba, "proba": proba}, index=idx)


def test_brier_decomposition_matches_a_hand_computation():
    # Two bins with constant forecasts: 0.2 (4 days, 1 wet) and 0.8 (4 days, 3 wet). Overall rain rate 0.5.
    frame = _rain_frame([0.2] * 4 + [0.8] * 4, [1, 0, 0, 0, 1, 1, 1, 0])
    d = brier_decomposition(frame, n_bins=10)
    assert d["n"] == 8
    # Bin 1: mean 0.2, observed 0.25. Bin 2: mean 0.8, observed 0.75. Both gaps are 0.05.
    assert d["reliability"] == pytest.approx(0.05**2)
    assert d["resolution"] == pytest.approx(0.25**2)  # |0.25 - 0.5| and |0.75 - 0.5|
    assert d["uncertainty"] == pytest.approx(0.25)
    assert d["brier"] == pytest.approx(0.5 * (0.25 * 0.64 + 0.75 * 0.04) + 0.5 * (0.75 * 0.04 + 0.25 * 0.64))
    assert d["binning_error"] == pytest.approx(0.0, abs=1e-12)
    assert d["reliability"] - d["resolution"] + d["uncertainty"] == pytest.approx(d["brier"])


def test_brier_decomposition_sums_to_the_brier_score_up_to_the_binning_error():
    rng = np.random.default_rng(3)
    proba = rng.random(5000)
    y = (rng.random(5000) < proba**2).astype(int)  # forecasts are over-confident about rain
    d = brier_decomposition(_rain_frame(proba, y), n_bins=10)
    assert abs(d["binning_error"]) < 0.01
    assert d["reliability"] > 0.02  # the miscalibration shows up as reliability, not as resolution
    fine = brier_decomposition(_rain_frame(proba, y), n_bins=50)
    assert abs(fine["binning_error"]) < abs(d["binning_error"])


def test_brier_decomposition_is_exact_for_yes_no_forecasts_and_handles_no_data():
    frame = _rain_frame([0.0, 0.0, 1.0, 1.0, 1.0], [0, 1, 1, 1, 0])
    d = brier_decomposition(frame, n_bins=10)
    assert d["binning_error"] == pytest.approx(0.0, abs=1e-12)
    empty = brier_decomposition(frame.iloc[:0])
    assert empty["n"] == 0 and np.isnan(empty["brier"])


def test_rain_reliability_table_scores_each_source_on_its_own_days():
    idx = pd.date_range("2024-01-01", periods=6, freq="D", tz="UTC")
    preds = pd.DataFrame(
        {
            "obs_rain": [1, 0, 1, 0, 1, 0],
            "blend_rain": [0.9, 0.1, 0.8, 0.2, 0.7, 0.3],
            "late_rain": [np.nan, np.nan, 1.0, 0.0, 1.0, 1.0],
        },
        index=idx,
    )
    t = rain_reliability_table(preds, ["blend", "late"])
    assert list(t.index) == ["blend", "late"] and t.loc["blend", "n"] == 6 and t.loc["late", "n"] == 4
    assert t.loc["blend", "brier"] == pytest.approx(np.mean([0.01, 0.01, 0.04, 0.04, 0.09, 0.09]))
    assert t.loc["late", "brier"] == pytest.approx(0.25)
    assert {"reliability", "resolution", "uncertainty", "ece"} <= set(t.columns)
    assert t.loc["blend", "ece"] >= 0


def test_rain_reliability_table_rejects_the_holdout():
    idx = pd.date_range("2025-01-01", periods=3, freq="D", tz="UTC")
    preds = pd.DataFrame({"obs_rain": [0, 1, 0], "blend_rain": [0.1, 0.9, 0.2]}, index=idx)
    with pytest.raises(ValueError, match="holdout_start"):
        rain_reliability_table(preds, ["blend"], holdout_start="2025-01-01")
