---
name: add-forecast-source
description: Add a new forecast source (NWP model, AI weather model or time-series foundation model) to the meteo-ml benchmark and blend, with the lead-time causality test. Use when adding or changing anything in src/meteo/nwp_archive.py, foundation.py or the sources of blend.py, e.g. "thêm mô hình TimesFM", "add the ICON-EPS model", "đưa model X vào leaderboard".
---

# Add a forecast source to the benchmark

Every source forecasts the **ERA5 daily value of target day `D`**, issued `N` days before (`N` = lead, 1-5).
The blend (`meteo.blend`) treats all sources the same way, so a new source only has to honour this contract.

## Source contract

A `pd.DataFrame` with:
- **Index**: daily `DatetimeIndex` named `"time"`, UTC, sorted; one row per **target** day.
- **Columns**: `temp_d{N}` (daily mean 2m temperature, deg C) and `precip_d{N}` (daily precipitation sum, mm)
  for every lead in `meteo.nwp_archive.LEAD_DAYS`; `NaN` where the source has no forecast.
- **Causality**: the value in row `D`, column `*_d{N}` may only use information available at the end of day `D - N`.
  For archived NWP that is the run made `N` days before (`*_previous_dayN`); for a model run here, the context
  must end on the issue day `D - N`.
- A day is either complete or `NaN` (never a partial daily mean or sum).

## Steps

1. **Pick the family and write the loader**
   - Open-Meteo model: add one `NwpModel(key, openmeteo_id, name, kind)` to `NWP_MODELS` in `nwp_archive.py`
     (`kind` is `"physics"` or `"ai"`). Check first that the Previous Runs API has it and since when:
     `curl "https://previous-runs-api.open-meteo.com/v1/forecast?latitude=21.03&longitude=105.85&start_date=2024-06-01&end_date=2024-06-02&hourly=temperature_2m_previous_day1&models=<id>"`.
   - Model run locally (foundation / statistical): add a `Predictor` (list of 1-D contexts -> `(batch, length)`
     median forecasts) to `foundation.py` and register it in `FOUNDATION_MODELS`. Import heavy libraries
     (torch, jax) **inside** the predictor so the core package and CI do not need them; put them in an optional
     extra in `pyproject.toml` (shared file: say so in the PR).
2. **Keep the raw-NWP reference honest**: `nwp_mean` (the headline reference) averages only NWP/AI models
   (`ensemble=` in `walk_forward_blend`). A locally run model is a blend input, not part of `nwp_mean`.
3. **Tests in `tests/`** (offline: no network, no model weights)
   - **Lead-time guard**: tamper every observation from day `c` on and assert that rows whose issue day
     `D - N < c` are unchanged (see `test_forecasts_do_not_use_data_after_the_issue_day`).
   - **Alignment**: one hand-checked value, e.g. row `D`, `temp_d3` comes from the issue day `D - 3`.
   - Mock the API (`monkeypatch.setattr(nwp_archive, "_get_json_with_retry", fake)`) or pass a fake predictor.
4. **Licence**: add the source's data/weights licence to the licence table (issue #38). Non-commercial weights
   (e.g. CC BY-NC) must be flagged before they can appear in a public demo.
5. **Measure on the Design period only** and log it with the `log-experiment` skill:
   ```bash
   python -m meteo.nwp_archive --city hanoi --model <key>      # downloads into data/ (not committed)
   python -m meteo.blend --all [--foundation]                  # writes results/blend_leaderboard_design.csv
   ```
   Report the coverage (first day, share of days) next to the scores: a source with 10 months of data is not
   comparable with one that has 4 years.
6. Run the `check-before-push` skill.
