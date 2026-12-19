# meteo-ml

**English** · [Tiếng Việt](README.vi.md)

[![CI](https://github.com/Yii-de/meteo-ml/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Yii-de/meteo-ml/actions/workflows/ci.yml)
[![Docs](https://github.com/Yii-de/meteo-ml/actions/workflows/docs.yml/badge.svg?branch=main)](https://yii-de.github.io/meteo-ml/)
[![CodeQL](https://github.com/Yii-de/meteo-ml/actions/workflows/codeql.yml/badge.svg?branch=main)](https://github.com/Yii-de/meteo-ml/actions/workflows/codeql.yml)
[![Python 3.11–3.13](https://img.shields.io/badge/python-3.11%E2%80%933.13-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![Contributor Covenant](https://img.shields.io/badge/Contributor%20Covenant-2.1-4baaaa.svg)](CODE_OF_CONDUCT.md)

> **Which weather forecast can you trust in Vietnam, and can combining them do better?**

meteo-ml forecasts the daily **temperature** and the **chance of rain** for Hanoi, Da Nang, Ho Chi Minh City and
Da Lat, 1 to 5 days ahead, and measures honestly how good each forecast is. It scores physics-based weather models,
AI weather models and machine-learning models on the same days, and blends them into one calibrated, probabilistic
forecast.

📖 **Documentation:** <https://yii-de.github.io/meteo-ml/> (English and Tiếng Việt)

## Contents

- [Features](#features)
- [Results so far](#results-so-far)
- [Installation](#installation)
- [Usage](#usage)
- [How it works](#how-it-works)
- [Project structure](#project-structure)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [Team](#team)
- [Acknowledgements](#acknowledgements)
- [Citation](#citation)
- [License](#license)

## Features

- **Open forecast benchmark**: physics-based NWP (ECMWF IFS, GFS, ICON, JMA, UK Met Office, GEM), AI weather models
  (ECMWF AIFS, GraphCast) and zero-shot time-series foundation models (Chronos-Bolt, TimesFM 2.5), scored against ERA5
  for leads of 1–5 days.
- **Probabilistic blend**: rolling-window EMOS for temperature (a forecast distribution with a calibrated 80%
  interval) and logistic regression for rain, judged against the raw mean of the NWP models, with a Murphy
  decomposition of the rain Brier score to check that the probability is reliable.
- **Ground truth checked**: ERA5 is compared with NOAA GHCN-Daily weather stations in three cities.
- **Machine-learning track** on ERA5 reanalysis: causal features, Ridge / logistic regression and LightGBM.
- **No look-ahead by construction**: every feature and forecast source has a test that corrupts the future and checks
  that nothing changes.
- **Honest evaluation**: walk-forward validation with an embargo, one holdout scored once, and every model compared
  with Persistence and Climatology.
- **Web app** (FastAPI + HTML/JS, JSON API documented at `/api/docs`): the one place to see the results, for the
  four cities.
  - **Forecast**: today's run of every NWP / AI model, their raw mean, the blend with its 80% interval and the ERA5
    machine-learning forecast for the next 5 days;
  - **Benchmark**: the Design-period leaderboard of every source by city and lead time;
  - **Model check**: walk-forward results of the ERA5 models, with errors by season, the reliability of the rain
    probability and its cost-loss economic value.

## Results so far

Design period up to 2024, four cities, leads 1–5 days ([PR #40](https://github.com/Yii-de/meteo-ml/pull/40)).
Skill is measured against the raw mean of the NWP models on the same days (positive is better):

| Source | Temperature (CRPS skill) | Rain (Brier skill) |
|---|---|---|
| **Blend** | **+0.25 to +0.63** | **+0.10 to +0.57** |
| ECMWF IFS, best single NWP model on average (2024 only) | −0.06 to +0.36 | −0.71 to +0.02 |
| Chronos-Bolt (zero-shot) | −1.07 to +0.35 | −0.67 to +0.31 |

The blend ranks first in all 20 city × lead cells, and its 80% interval holds 77–83% of days. Results are
preliminary: archived forecasts by lead time start in 2021–2025, so the multi-model Design period is short; it
extends to the end of 2025 after the one-time ERA5 holdout run (#12, decided in
[#29](https://github.com/Yii-de/meteo-ml/issues/29)).

TimesFM 2.5 (zero-shot, [#52](https://github.com/Yii-de/meteo-ml/issues/52)) averages −0.38 CRPS skill and −0.28
Brier skill, close to Chronos-Bolt (−0.40 / −0.25): slightly better for temperature, not for rain. The blend's rain
probability is already reliable (Murphy reliability 0.003, against 0.049 for the raw NWP mean), and isotonic or Platt
calibration did not lower its Brier score ([#54](https://github.com/Yii-de/meteo-ml/issues/54)).

**ERA5 vs GHCN-Daily station check (Design `2016-01-01`–`2024-12-31`, `TAVG`):** Hanoi Noi Bai (`VMM00048820`, n=3,274): MAE 1.17 °C,
bias −0.83 °C, $r=0.98$; Da Nang (`VMM00048855`, n=3,275): MAE 0.92 °C, bias −0.64 °C, $r=0.96$; Ho Chi Minh City
Tan Son Hoa (`VM000048900`, n=3,274): MAE 1.16 °C, bias −1.13 °C, $r=0.87$ (see
[methodology](https://yii-de.github.io/meteo-ml/explanation/methodology/)).

### Holdout & Error Analysis

The one-time ERA5 Holdout evaluation (`>= 2025-01-01`) is gated by `holdout_released: false` in `config.yaml` and
reserved for the final Phase 4 run (`python -m meteo.pipeline --all --include-holdout`). You can inspect Design vs
Holdout tables, Reliability Diagrams, Cost-Loss Economic Value curves, and monthly/seasonal error breakdowns
interactively via `streamlit run app.py` (see [docs/GIAI-THICH.md](docs/GIAI-THICH.md) for the Vietnamese guide).

Typical error patterns observed during Design-period seasonal analysis:
- **Seasonal transitions & convective rain:** Rain Brier scores and temperature MAE peak during monsoon transitions
  (April–May and September–November) when localized convective storms are poorly captured by daily-scale features.
- **Regional monsoon shift:** Central Vietnam (`danang`) exhibits its highest rain errors in autumn-winter (Sep–Dec),
  whereas Northern (`hanoi`) and Southern (`hcmc`, `dalat`) cities peak during the summer monsoon (May–Oct/Nov).

## Installation

Requirements: Python 3.11–3.13 and Git. No API key is needed; data comes from the free Open-Meteo APIs.

```bash
git clone https://github.com/Yii-de/meteo-ml.git
cd meteo-ml
python -m venv .venv && source .venv/bin/activate     # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest                                                 # offline tests, no network access
```

| Extra | Adds | For |
|---|---|---|
| `dev` | pytest, ruff, diff-cover | tests and linting |
| `notebook` | Jupyter, matplotlib | `notebooks/eda.ipynb` |
| `docs` | MkDocs Material, mkdocstrings, i18n | the documentation site: `mkdocs serve` |
| `foundation` | PyTorch, chronos-forecasting, timesfm | the Chronos-Bolt and TimesFM 2.5 sources (CPU is enough) |

## Usage

```bash
# Machine-learning track on ERA5 (Design period only)
python -m meteo.data --all                              # download and cache ERA5 in data/
python -m meteo.pipeline --city hanoi --tf 1d --task rain
python -m meteo.pipeline --all

# Apps
uvicorn meteo.api:app --reload                          # web app at http://127.0.0.1:8000
streamlit run app.py                                    # interactive Streamlit dashboard
docker build -t meteo-ml . && docker run -p 8000:8000 -v meteo-data:/app/data meteo-ml

# Benchmark and blend
python -m meteo.nwp_archive --all                       # archived NWP / AI forecasts by lead time
python -m meteo.blend --all --foundation                # leaderboard -> results/blend_leaderboard_design.csv
python -m meteo.stations --with-blend                   # ERA5 vs GHCN-Daily stations, re-scored leaderboard
```

Every option is listed in the [command line reference](https://yii-de.github.io/meteo-ml/reference/cli/). Settings
that change results (cities, horizons, rain threshold, holdout, walk-forward windows) live in `config.yaml`.

## How it works

| Step | Module | Approach |
|---|---|---|
| Data | `meteo.data` | Open-Meteo ERA5 (pinned `era5_seamless`), daily and hourly, cached as Parquet, causal QC |
| Features | `meteo.features` | Causal lags, rolling statistics, pressure tendency, dew-point spread, u/v wind, cyclical time |
| Labels | `meteo.labels` | `temp` (`T_{t+h}`) and `rain` (`precip_{t+h} > 1 mm`) for each horizon |
| Models | `meteo.models` | Persistence, Climatology · Ridge / logistic regression · LightGBM |
| Validation | `meteo.validation` | Walk-forward with embargo `gap >= horizon`; Design (`< 2025-01-01`) vs Holdout |
| Evaluation | `meteo.metrics`, `meteo.decision` | MAE, RMSE, skill scores · Brier, PR-AUC, CSI · cost-loss economic value |
| Live forecast | `meteo.forecast` | models retrained on all published ERA5 days; ERA5 lags ~5 days, so the latest days come from the Open-Meteo forecast API, corrected by their offset to ERA5 (#23) |
| Benchmark and blend | `meteo.nwp_archive`, `meteo.foundation`, `meteo.blend` | archived forecasts by lead, zero-shot Chronos-Bolt and TimesFM 2.5, EMOS blend, live blend of today's runs |
| Ground truth check | `meteo.stations` | ERA5 against NOAA GHCN-Daily stations (Noi Bai, Da Nang, Tan Son Hoa) |
| Web app | `meteo.api`, `meteo.dashboard`, `web/` | FastAPI endpoints and the three result pages |

Read the [methodology](https://yii-de.github.io/meteo-ml/explanation/methodology/) for the evaluation rules, and
[concepts for newcomers](https://yii-de.github.io/meteo-ml/explanation/concepts/) for a plain-language introduction.

## Project structure

```text
src/meteo/     data · features · labels · models · validation · metrics · decision · pipeline · forecast · analysis ·
               nwp_archive · foundation · blend · stations · api · dashboard
scripts/       reproducible experiment and figure scripts (rain calibration, reliability diagram)
web/           web app front end (HTML/CSS/JS, Plotly.js) served by meteo.api (FastAPI); Dockerfile to run it
notebooks/     EDA and error analysis
docs/          documentation site (MkDocs, English and Vietnamese): how-to guides, explanation, reference
tests/         pytest suite (offline, synthetic data)
config.yaml    cities, horizons, rain threshold, holdout, walk-forward windows
.github/       CI, docs, CodeQL and release workflows; issue and PR templates
```

## Roadmap

The plan is tracked in [#39](https://github.com/Yii-de/meteo-ml/issues/39). Done: the blend holdout decision (#29),
station checks of ERA5 (#30), a second foundation model (#31), rain calibration (#32), the leaderboard page (#33) and
the public demo workflow (#34). Still to do: the one-time holdout run (#12) and the `v1.0.0` release (#36). Changes
are listed in [CHANGELOG.md](CHANGELOG.md).

## Contributing

Contributions are welcome: a new forecast source, a fix, a test, documentation or an experiment. Start with an issue
labelled [good first issue](https://github.com/Yii-de/meteo-ml/labels/good%20first%20issue) or
[help wanted](https://github.com/Yii-de/meteo-ml/labels/help%20wanted), then read [CONTRIBUTING.md](CONTRIBUTING.md)
(workflow, CI gates, methodology rules, releases). Please follow the [Code of Conduct](CODE_OF_CONDUCT.md) and report
security problems privately ([SECURITY.md](SECURITY.md)).

## Team

meteo-ml is built by a five-person student team:
[@the-daonm](https://github.com/the-daonm), [@Yii-de](https://github.com/Yii-de),
[@trungdatrung](https://github.com/trungdatrung) and [@hoangdai29](https://github.com/hoangdai29), with every
other contributor listed on the [contributors page](https://github.com/Yii-de/meteo-ml/graphs/contributors).

## Acknowledgements

- [Open-Meteo](https://open-meteo.com/) for free weather, reanalysis and archived forecast APIs.
- The Copernicus Climate Change Service and ECMWF for ERA5, and the weather services and research groups behind the
  NWP and AI models (ECMWF, NOAA, DWD, JMA, UK Met Office, Environment and Climate Change Canada, Google DeepMind).
- Amazon Science for Chronos-Bolt, Google Research for TimesFM, and Gneiting et al. (2005) for EMOS.
- NOAA NCEI for the GHCN-Daily station observations.

## Citation

If you use meteo-ml or its benchmark results, please cite it with the metadata in [CITATION.cff](CITATION.cff)
(GitHub shows a "Cite this repository" button).

## License

The code is released under the [MIT License](LICENSE). Weather data by [Open-Meteo.com](https://open-meteo.com/)
(CC BY 4.0; the free API is for non-commercial use), including ERA5 reanalysis from the Copernicus Climate Change
Service. Licences of every dependency, data source and model are listed in
[docs/reference/licenses.md](docs/reference/licenses.md).
