# Add a forecast source to the benchmark

!!! note
    The benchmark modules (`meteo.nwp_archive`, `meteo.foundation`, `meteo.blend`) arrive with
    [pull request #40](https://github.com/Yii-de/meteo-ml/pull/40). This page describes how to add a source once it
    is merged.

Any forecast can join the leaderboard: an NWP or AI model served by Open-Meteo, a model you run yourself, or a
statistical method. It only has to honour one contract.

## The source contract

A `pandas.DataFrame` with:

- **index**: daily UTC dates named `time`, one row per **target** day `D`;
- **columns** `temp_d{N}` (daily mean 2 m temperature, °C) and `precip_d{N}` (daily precipitation, mm) for every lead
  `N` in 1-5, `NaN` where there is no forecast;
- **causality**: row `D`, column `*_d{N}` uses only information available at the end of day `D - N`;
- a day is complete or `NaN`, never a partial mean or sum.

## Steps

1. **Open-Meteo model**: add one entry to `NWP_MODELS` in `meteo/nwp_archive.py` (key, Open-Meteo id, display name,
   `physics` or `ai`). **Model you run**: add a predictor to `FOUNDATION_MODELS` in `meteo/foundation.py`; heavy
   libraries go in an optional extra.
2. **Tests, offline**: a lead-time tamper test (change every observation from day `c` on; forecasts issued before
   `c` must not change) and one hand-checked alignment value. Mock the API or pass a fake predictor.
3. **Licence**: add the data or weights licence to [Licences](../reference/licenses.md).
4. **Score it on the Design period**:

    ```bash
    python -m meteo.nwp_archive --city hanoi --model <key>
    python -m meteo.blend --all            # writes results/blend_leaderboard_design.csv
    ```

5. Open a pull request with the leaderboard rows, the source's coverage (first day, number of days) and the number
   of configurations tried, following [Contributing](contribute.md).

## How sources are scored

For each city and lead time, every source is scored against ERA5 on the days it has a forecast:

| Column | Meaning |
|---|---|
| `crps_skill` | `1 - CRPS / CRPS(nwp_mean)` on the same days (temperature; CRPS equals the absolute error for a single value) |
| `bss` | `1 - Brier / Brier(nwp_mean)` on the same days (rain) |
| `mae`, `rmse`, `bias` | temperature errors in °C |
| `cover80` | share of days inside the blend's 80% interval (about 0.80 when calibrated) |
| `bss_vs_clim` | Brier skill against Climatology |
| `n` | number of days scored |
