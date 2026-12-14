# meteo-ml

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](https://github.com/astral-sh/ruff)

Forecast **temperature** (regression) and **rain probability** (classification) across Vietnamese cities with causal
feature engineering, classical ML, walk-forward validation, and meteorological baselines (**Persistence** &
**Climatology**).

> An educational project inspired by the engineering workflow of `crypto-quant`.
> Phase 1 skeleton: module interfaces and data contracts are ready for parallel team development.
> See **[docs/CONTRACTS.md](docs/CONTRACTS.md)** for the 5-person division and module contracts, and
> **[docs/GIAI-THICH.md](docs/GIAI-THICH.md)** for a beginner-friendly Vietnamese explainer.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev,notebook]"

pytest                                                 # offline unit tests (no network calls)
python -m meteo.pipeline --city hanoi --tf 1d --task rain
uvicorn meteo.api:app --reload                         # web app at http://127.0.0.1:8000
streamlit run app.py                                   # Streamlit version at http://localhost:8501
```

The web app (FastAPI + HTML/JS, `web/`; JSON API documented at `/api/docs`) and the Streamlit app have the same
two pages, which share the selected place (any place can be searched):

- **Dự báo thời tiết** (forecast): like a weather website, for any place. Current conditions (feels-like, wind,
  UV, pressure, sunrise/sunset, air quality), the next 24 hours and the 7-day outlook come from Open-Meteo's NWP in
  local time. A separate section shows this project's ML forecast for the next 3 days (daily mean temperature, chance
  of rain > 1 mm) with its error at each horizon and how much it beats Climatology and Persistence at that place.
  ERA5 lags ~5 days, so the latest days come from the Open-Meteo forecast API, corrected by their offset to ERA5
  (experiment #23). Searched places use daily data; their history is downloaded once and cached in `data/`.
- **Kiểm chứng mô hình** (model verification): walk-forward results of every model on the Design period, KPI cards,
  per-fold metrics and feature importance.

The forecast models are retrained on all published ERA5 bars (holdout included) **only to issue a live forecast**;
every evaluation shown in the app uses the Design period. Open-Meteo's free API is for non-commercial use.

The first run downloads historical weather data from the **Open-Meteo Archive API** (ERA5 reanalysis, no API key
required) and caches it in `data/` (not committed).

## Method overview

| Step | Module | Approach |
|---|---|---|
| Data | `meteo.data` | Open-Meteo historical hourly/daily weather cached as Parquet; incomplete periods dropped |
| Features | `meteo.features` | Causal weather features (lags, rolling stats, pressure tendency, dew-point spread, u/v wind, cyclical time) |
| Labels | `meteo.labels` | Multi-horizon targets: `temp` (`T_{t+h}`) and `rain` (`precip_{t+h} > threshold`) |
| Models | `meteo.models` | Baselines (**Persistence**, **Climatology**) · Ridge / LogReg · LightGBM (Reg / Clf) |
| Validation | `meteo.validation` | Expanding-window walk-forward with embargo `gap >= horizon`; Design (`< 2025-01-01`) vs Holdout |
| Evaluation | `meteo.metrics`, `meteo.decision` | MAE, RMSE, Skill Score vs Climatology · Brier, PR-AUC, CSI · Cost-Loss decision value |

## Project layout

```text
src/meteo/     data · features · labels · models · validation · metrics · decision · pipeline ·
               forecast (live ML forecast) · nwp (Open-Meteo NWP, air quality) · locations · ui
web/           web app front end (HTML/CSS/JS, Plotly.js) served by meteo.api (FastAPI) · Dockerfile to run it
app.py         Streamlit app entry point (navigation)
pages/         forecast.py (end-user forecast) · model_check.py (model verification dashboard)
notebooks/     EDA and error analysis
docs/          CONTRACTS.md (team interface contract) · GIAI-THICH.md (Vietnamese guide)
tests/         pytest suite (synthetic offline data)
.github/       CI workflow, PR & experiment templates
config.yaml    cities, timeframes, horizons, rain threshold, holdout, walk-forward windows
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the team workflow (branch → PR → review), commit guidelines, and
meteorological methodology rules.
