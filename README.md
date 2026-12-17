# meteo-ml

**English** · [Tiếng Việt](README.vi.md)

[![CI](https://github.com/Yii-de/meteo-ml/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Yii-de/meteo-ml/actions/workflows/ci.yml)
[![Docs](https://github.com/Yii-de/meteo-ml/actions/workflows/docs.yml/badge.svg?branch=main)](https://yii-de.github.io/meteo-ml/)
[![CodeQL](https://github.com/Yii-de/meteo-ml/actions/workflows/codeql.yml/badge.svg?branch=main)](https://github.com/Yii-de/meteo-ml/actions/workflows/codeql.yml)
[![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%E2%80%933.13-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![Contributor Covenant](https://img.shields.io/badge/Contributor%20Covenant-2.1-4baaaa.svg)](CODE_OF_CONDUCT.md)

**Which weather forecast can you trust in Vietnam, and can combining them do better?**

meteo-ml forecasts daily **temperature** and the **chance of rain** for Hanoi, Da Nang, Ho Chi Minh City and Da Lat,
and measures honestly how good each forecast is:

- **Machine-learning models** trained on ERA5 reanalysis with causal features and walk-forward validation.
- **An open benchmark** (in progress, [#39](https://github.com/Yii-de/meteo-ml/issues/39)): physics-based NWP
  (ECMWF IFS, GFS, ICON, JMA, UK Met Office, GEM), AI weather models (ECMWF AIFS, GraphCast) and a time-series
  foundation model (Chronos-Bolt), scored against ERA5 on the same days for leads of 1–5 days.
- **A probabilistic blend** of those sources (rolling-window EMOS for temperature, logistic regression for rain).
  It is judged against the raw mean of the NWP models, the forecast anyone already gets for free.

📖 **Documentation:** <https://yii-de.github.io/meteo-ml/> · 🇻🇳 [README tiếng Việt](README.vi.md) ·
[Giải thích cho người mới](docs/explanation/concepts.vi.md)

## Principles

- **No look-ahead.** A forecast for day `D` issued `N` days ahead only uses data available at the end of `D - N`.
  Every feature and forecast source has a test that corrupts the future and checks that nothing changes.
- **One holdout, used once.** Every choice is made on the Design period; the holdout is scored once, on a frozen
  configuration, after the whole team agrees.
- **Honest references.** Every model is compared with Persistence and Climatology; the blend also with the raw NWP
  mean. Negative results and the number of configurations tried are recorded.

## Results so far

Design period up to 2024, four cities, leads 1–5 days ([PR #40](https://github.com/Yii-de/meteo-ml/pull/40)):

| | Temperature (CRPS skill vs raw NWP mean) | Rain (Brier skill vs raw NWP mean) |
|---|---|---|
| Blend | **+0.25 to +0.63** | **+0.10 to +0.57** |
| ECMWF IFS, best single NWP model on average (2024 only) | −0.06 to +0.36 | −0.71 to +0.02 |
| Chronos-Bolt (zero-shot) | −1.07 to +0.35 | −0.67 to +0.31 |

The blend ranks first in all 20 city × lead cells, and its 80% interval holds 77–83% of days (calibrated). Results
are preliminary: archived forecasts by lead time start in 2021–2025, so the multi-model Design period is short until
the holdout decision in [#29](https://github.com/Yii-de/meteo-ml/issues/29).

## Quick start

```bash
git clone https://github.com/Yii-de/meteo-ml.git && cd meteo-ml
python -m venv .venv && source .venv/bin/activate     # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"

pytest                                                 # offline unit tests (no network calls)
python -m meteo.pipeline --city hanoi --tf 1d --task rain
streamlit run app.py                                   # forecast page and dashboard at http://localhost:8501
```

The first run downloads weather data from the free **Open-Meteo** APIs (no API key) and caches it in `data/`
(not committed). Optional extras: `notebook` (EDA), `docs` (this documentation: `mkdocs serve`).

## How it works

| Step | Module | Approach |
|---|---|---|
| Data | `meteo.data` | Open-Meteo ERA5 (pinned `era5_seamless`), daily and hourly, cached as Parquet, causal QC |
| Features | `meteo.features` | Causal lags, rolling statistics, pressure tendency, dew-point spread, u/v wind, cyclical time |
| Labels | `meteo.labels` | `temp` (`T_{t+h}`) and `rain` (`precip_{t+h} > 1 mm`) for each horizon |
| Models | `meteo.models` | Persistence, Climatology · Ridge / logistic regression · LightGBM |
| Validation | `meteo.validation` | Walk-forward with embargo `gap >= horizon`; Design (`< 2025-01-01`) vs Holdout |
| Evaluation | `meteo.metrics`, `meteo.decision` | MAE, RMSE, skill scores · Brier, PR-AUC, CSI · cost-loss economic value |
| Live forecast | `meteo.forecast` | models retrained on all published ERA5 days plus the latest days from the Open-Meteo forecast API |

## Project layout

```text
src/meteo/     data · features · labels · models · validation · metrics · decision · pipeline · forecast · analysis
app.py, pages/ Streamlit forecast page and model verification dashboard
notebooks/     EDA and error analysis
docs/          documentation site (MkDocs): methodology, contracts, licences, Vietnamese explainer
tests/         pytest suite (offline, synthetic data)
config.yaml    cities, horizons, rain threshold, holdout, walk-forward windows
.github/       CI, docs, CodeQL and release workflows; issue and PR templates
```

## Contributing

Contributions are welcome: a new forecast source, a fix, a test, documentation or an experiment. Start with an issue
labelled [good first issue](https://github.com/Yii-de/meteo-ml/labels/good%20first%20issue) or
[help wanted](https://github.com/Yii-de/meteo-ml/labels/help%20wanted), then read [CONTRIBUTING.md](CONTRIBUTING.md)
(workflow, CI gates, methodology rules, releases). Please follow the [Code of Conduct](CODE_OF_CONDUCT.md) and
report security problems privately ([SECURITY.md](SECURITY.md)). Changes are listed in [CHANGELOG.md](CHANGELOG.md).

## Citation

If you use meteo-ml or its benchmark results, please cite it with the metadata in [CITATION.cff](CITATION.cff)
(GitHub shows a "Cite this repository" button).

## License and data attribution

The code is released under the [MIT License](LICENSE). Weather data by [Open-Meteo.com](https://open-meteo.com/)
(CC BY 4.0; the free API is for non-commercial use), including ERA5 reanalysis from the Copernicus Climate Change
Service. Licences of every dependency, data source and model are listed in [docs/reference/licenses.md](docs/reference/licenses.md).
