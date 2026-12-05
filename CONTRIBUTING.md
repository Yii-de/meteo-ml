# Contributing to meteo-ml

Welcome! This project is built by a 5-person team following strict engineering and ML methodology discipline.

## Team module ownership

| Role | Owned files |
|---|---|
| 1. Tech Lead — Data & Pipeline | `src/meteo/data.py`, `src/meteo/pipeline.py`, `config.yaml`, `docs/CONTRACTS.md`, `tests/helpers.py`, `tests/test_data.py`, `tests/test_pipeline.py`, CI/CD |
| 2. Features, EDA & Error Analysis | `src/meteo/features.py`, `src/meteo/labels.py`, `src/meteo/analysis.py`, `notebooks/eda.ipynb`, `tests/test_features.py`, `tests/test_analysis.py` |
| 3. Modeling & Baselines | `src/meteo/models.py`, `tests/test_models.py` |
| 4. Validation, Metrics & Decision | `src/meteo/validation.py`, `src/meteo/metrics.py`, `src/meteo/decision.py`, `tests/test_validation.py` |
| 5. Dashboard & Docs | `app.py`, `README.md`, `docs/` (except `docs/CONTRACTS.md`) |

Shared files:

- `docs/CONTRACTS.md`: any change to a cross-module signature or schema needs approval from all 5 members; the Tech Lead merges it.
- `config.yaml`: anyone may add a key for their module in their own PR; the Tech Lead reviews it. Keys are frozen before the holdout run.
- `tests/helpers.py`: extend the synthetic generator freely, but do not change the output of existing arguments (other tests depend on it).
- Splitting the tail of a training fold (calibration, threshold selection) uses the single helper in `validation.py`; do not write a separate split.
- The one-time holdout run (`python -m meteo.pipeline --all --include-holdout`) and the release tag are done by the Tech Lead after all 5 members agree.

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
4. Open a pull request against `main` using the PR template. Every PR requires CI green + an approving review.
5. **The Tech Lead is the primary reviewer** of every PR (auto-requested via `.github/CODEOWNERS`): they check
   module contracts, look-ahead/holdout rules and cross-module impact, then merge. PRs opened by the Tech Lead
   are reviewed by at least one other member (GitHub does not let authors approve their own PRs).

## Code guidelines

- Python >= 3.11, formatted with `ruff format` and linted with `ruff check`.
- Code, comments, docstrings, and test names are written in English; user-facing guides in `docs/` may be in Vietnamese.
- **Tests must not access the network**: always use synthetic weather fixtures (`_synthetic_weather()`).
- Never commit raw data (`data/`), experiment outputs (`results/`), or secrets.

## CI gates (every pull request)

| Job | Fails when |
|---|---|
| Lint | `ruff check .` or `ruff format --check .` fails |
| Test (Python 3.11 / 3.12 / 3.13) | a test fails, a test touches the network (`pytest-socket`), or total coverage drops below `fail_under` in `pyproject.toml` |
| Tests cover changed lines | less than **90%** of the lines your PR adds or changes under `src/` are executed by tests (`diff-cover`) |
| Source changes come with tests | `src/meteo/` changed but nothing under `tests/` did (the Tech Lead may add the `no-tests-needed` label for pure refactors) |
| Repo hygiene | `data/`, `results/`, `*.parquet`, `.env`, coverage files or files > 2 MB are committed; a commit subject is > 72 characters; a commit has an AI co-author trailer |

Run the same checks locally before pushing:

```bash
ruff check . && ruff format --check .
pytest --cov --cov-report=xml
diff-cover coverage.xml --compare-branch=origin/main --fail-under=90
```

## Methodology rules (required for experiments)

1. **No look-ahead.** Features at time `t` may only use observations up to `t`, verified by `test_features_do_not_use_future_data`.
2. **No seasonal leakage in baselines.** `Climatology` statistics must be computed strictly inside each training fold.
3. **Select on the design period only** (before `holdout_start` in `config.yaml`). Evaluate the holdout period **once** on the frozen configuration.
4. **Always compare against Persistence and Climatology** (Skill Score > 0 matters more than raw accuracy).
5. **Report negative results too**: log how many configurations were tried on the design period.
