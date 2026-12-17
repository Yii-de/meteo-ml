---
name: check-before-push
description: Run every meteo-ml quality gate before pushing or marking a PR ready - ruff, pytest, offline tests, causality of features and forecast sources, no holdout leakage, commit hygiene. Use before git push, before "Ready for review", or when asked "check xem code ok chưa".
---

# Check before push

Run all steps; stop and fix on the first failure. Report each step as pass/fail.

1. **Lint and format** (CI pins `ruff==0.17.6`)
   ```bash
   ruff check . && ruff format --check .
   ```
   Fix with `ruff format .` and `ruff check --fix .`, then re-run.

2. **Tests, offline**
   ```bash
   pytest -q
   ```
   `pytest-socket` blocks the network. New tests use `tests/helpers.py::synthetic_weather`, monkeypatch
   `meteo.data._get_json_with_retry` / `meteo.nwp_archive._get_json_with_retry`, or pass a fake `Predictor` to
   `meteo.foundation`. Tests never download model weights. Grep new tests for `requests.get(`, real URLs,
   `from_pretrained`. CI also requires 90% coverage of changed lines under `src/`.

3. **Methodology** (for any change under `src/meteo/`)
   - **ERA5 features** (`features.py`, `labels.py`, QC): no `shift(-`, `center=True`, `bfill`, `interpolate` or
     whole-series statistics; each new feature family has a tamper-the-future test (`add-causal-feature`).
   - **Forecast sources** (`nwp_archive.py`, `foundation.py`): row `D`, column `*_d{N}` uses only data up to the
     issue day `D - N`; there is a lead-time tamper test (`add-forecast-source`).
   - **Blend** (`blend.py`): `gap >= horizon` in every split; Climatology and EMOS/logistic fits use only days
     before the test fold; `nwp_mean` averages only NWP/AI models.
   - **Holdout**: nothing reads data at or after `holdout_start` except code behind `--include-holdout`, which is
     run once in Phase 4 (#12). The split for the blend is decided in #29: do not move it in a PR.

4. **What gets committed**
   ```bash
   git status --short
   git log --oneline origin/main..HEAD
   ```
   - No files under `data/`, `results/`, `.venv/`, no model weights, secrets or large binaries.
   - One purpose per commit; imperative subject <= 72 characters; no "and" joining two changes.
     If a commit mixes concerns, split it (`git reset --soft`, then stage files per purpose).
   - No AI co-author trailers in commit messages.

5. **PR body**: uses the template, contains `Closes #<N>`, the checklist reflects reality, and any edit to a shared
   file (`pyproject.toml`, `config.yaml`, `docs/CONTRACTS.md`, `tests/helpers.py`) is explained. Vietnamese text
   uses "tôi" / "bạn" (the team is the same age).

6. **Smoke test on the Design period** if data, sources, features, models, validation or the blend changed:
   ```bash
   python -m meteo.blend --city hanoi --horizon 1            # blend + leaderboard row for one city
   python -m meteo.pipeline --city hanoi --tf 1d --task rain # ERA5-only ML pipeline
   ```
   Paste the changed table into the PR. Never run `--include-holdout` here.
