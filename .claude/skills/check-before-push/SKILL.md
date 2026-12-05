---
name: check-before-push
description: Run every meteo-ml quality gate before pushing or marking a PR ready - ruff, pytest, offline tests, commit hygiene, no data or holdout leakage. Use before git push, before "Ready for review", or when asked "check xem code ok chưa".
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
   Tests must not reach the network: new tests use `tests/helpers.py::synthetic_weather` or monkeypatch
   `meteo.data.requests.get` / `meteo.data.fetch_weather`. Grep new tests for `requests.get(` or real URLs.

3. **Methodology** (for any change under `src/meteo/`)
   - No `shift(-`, `center=True`, `bfill`, `interpolate`, or whole-series statistics in features or QC.
   - Each new feature family has a tamper-the-future test (see the `add-causal-feature` skill).
   - Nothing reads data at or after `holdout_start` except code behind `--include-holdout`.

4. **What gets committed**
   ```bash
   git status --short
   git log --oneline origin/main..HEAD
   ```
   - No files under `data/`, `results/`, `.venv/`, no secrets, no large binaries.
   - One purpose per commit; imperative subject <= 72 characters; no "and" joining two changes.
     If a commit mixes concerns, split it (`git reset --soft`, then stage files per purpose).
   - No AI co-author trailers in commit messages.

5. **PR body**: uses the template, contains `Closes #<N>`, and the checklist reflects reality.

6. **Smoke test** if data, features, models, validation or pipeline changed:
   ```bash
   python -m meteo.pipeline --city hanoi --tf 1d --task rain
   ```
   Paste the design-period table into the PR if numbers changed.
