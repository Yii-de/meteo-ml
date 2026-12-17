---
name: add-causal-feature
description: Add a new ERA5 weather feature (inputs of the ML models and of the blend) to meteo-ml without look-ahead leakage, with the required causality test. Use when adding or changing anything in src/meteo/features.py or labels.py, e.g. "thêm feature độ ẩm", "add a pressure feature". For a whole new forecast model use add-forecast-source instead.
---

# Add a causal feature

Golden rule (`docs/CONTRACTS.md`): the feature value at time `t` may only use observations at `<= t`.
The same rule holds for blend predictors built from ERA5 in `meteo.blend._features` (e.g. Persistence, the
Climatology curve): they may only use ERA5 days up to the issue day `D - lead`.

## Allowed vs forbidden

| Allowed | Forbidden |
|---|---|
| `s.shift(k)` with `k >= 0`, `s.diff()` | `s.shift(-k)` (that is the label's job, in `labels.py`) |
| `s.rolling(w, min_periods=...)` (backward window) | `rolling(..., center=True)` |
| `ffill`, `reindex(..., method="ffill")` | `bfill`, `interpolate`, `reindex(method="nearest")` |
| expanding stats (`s.expanding().mean()`) | whole-series `s.mean()`, `s.std()`, min-max scaling on the full series |
| calendar from the index (`day_of_year`, `hour`) | anything fitted on the full dataset (PCA, scalers) inside `build_features` |

## Steps

1. Add the feature inside `build_features` in the matching group (temperature, moisture, pressure, precipitation,
   wind, radiation, time), reusing `_roll`, `_safe_ratio` and the timeframe windows from `feature_windows(tf)`.
   Keep `temp_lag0` and `precip_lag0` unchanged (the Persistence baselines read them).
2. Make it finite: no `inf` (use `_safe_ratio`), and no column that is all `NaN` on short synthetic series.
3. Add tests in `tests/test_features.py`:
   - **Look-ahead guard**: build features, corrupt every row after `t` with `_tamper_after(df, t)`, rebuild, and
     assert rows `<= t` are identical. The existing parametrized tests over `1d` and `1h` already cover new
     columns, so make sure the new column is produced by `build_features` with default arguments.
   - **Semantics**: one small hand-computed example (e.g. the expected value after a known sequence).
4. If it is an opt-in feature (new keyword argument), give it a default that keeps the current schema and update
   the `build_features` entry in `docs/CONTRACTS.md` (the Tech Lead reviews contract changes).
5. Measure it on the Design period only and log it with the `log-experiment` skill; report negative results too.
   If it feeds the blend, report its effect on skill against `nwp_mean`, not only against the baselines.
6. Run the `check-before-push` skill.
