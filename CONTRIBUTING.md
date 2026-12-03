# Contributing to meteo-ml

Welcome! This project is built by a 5-person team following strict engineering and ML methodology discipline.

## Team module ownership

| Role | Owned files |
|---|---|
| 1. Tech Lead — Data & Pipeline | `src/meteo/data.py`, `src/meteo/pipeline.py`, `config.yaml`, CI/CD |
| 2. Features & EDA | `src/meteo/features.py`, `src/meteo/labels.py`, `notebooks/eda.ipynb`, `tests/test_features.py` |
| 3. Modeling & Baselines | `src/meteo/models.py`, `tests/test_models.py` |
| 4. Validation, Metrics & Decision | `src/meteo/validation.py`, `src/meteo/metrics.py`, `src/meteo/decision.py`, `tests/test_validation.py` |
| 5. Dashboard & Docs | `app.py`, `README.md`, `docs/` |

See [docs/CONTRACTS.md](docs/CONTRACTS.md) before changing any cross-module function signature or DataFrame schema.

## Development setup

```bash
git clone <your-repo-url>
cd meteo-ml
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,notebook]"
pytest
```

## Workflow

1. Create a descriptive branch from `main`: `feat/weather-features`, `feat/climatology-baseline`, `fix/openmeteo-tz`, `docs/guide`.
2. Make focused changes, add offline tests, and verify locally:
   ```bash
   ruff check . && ruff format --check .
   pytest
   ```
3. Commit with **one commit, one purpose** and imperative subject lines (<= 72 chars), e.g. `Add wind u/v features`.
4. Open a pull request against `main` using the PR template. Every PR requires CI green + at least 1 peer review.

## Code guidelines

- Python >= 3.11, formatted with `ruff format` and linted with `ruff check`.
- Code, comments, docstrings, and test names are written in English; user-facing guides in `docs/` may be in Vietnamese.
- **Tests must not access the network**: always use synthetic weather fixtures (`_synthetic_weather()`).
- Never commit raw data (`data/`), experiment outputs (`results/`), or secrets.

## Methodology rules (required for experiments)

1. **No look-ahead.** Features at time `t` may only use observations up to `t`, verified by `test_features_do_not_use_future_data`.
2. **No seasonal leakage in baselines.** `Climatology` statistics must be computed strictly inside each training fold.
3. **Select on the design period only** (before `holdout_start` in `config.yaml`). Evaluate the holdout period **once** on the frozen configuration.
4. **Always compare against Persistence and Climatology** (Skill Score > 0 matters more than raw accuracy).
5. **Report negative results too**: log how many configurations were tried on the design period.
