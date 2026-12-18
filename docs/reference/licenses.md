# Licences of code, data and models

The **code** of meteo-ml is released under the [MIT License](https://github.com/Yii-de/meteo-ml/blob/main/LICENSE). Everything below is used by the project
but keeps its own licence. Rows marked *to verify* must be checked against the upstream terms before the item is
shown on a public demo or redistributed.

## Python dependencies

Checked with `pip-licenses` (versions as installed when this table was written). CI lists every installed package
and fails on a GPL / AGPL / LGPL licence (see `.github/workflows/ci.yml`, job *Licences*).

| Package | Licence | Used for |
|---|---|---|
| pandas, numpy, scikit-learn, scipy | BSD-3-Clause (numpy also bundles 0BSD, MIT, Zlib, CC0 parts) | data handling, models, metrics |
| LightGBM | MIT | gradient boosting models |
| requests | Apache-2.0 | Open-Meteo / NOAA downloads |
| PyArrow | Apache-2.0 | Parquet cache |
| PyYAML | MIT | `config.yaml` |
| FastAPI | MIT | web API |
| Uvicorn | BSD-3-Clause | web server |
| threadpoolctl | BSD-3-Clause | one BLAS thread for the live blend |
| certifi, tqdm (transitive) | MPL-2.0 (tqdm: MPL-2.0 AND MIT) | TLS certificates, progress bars |
| pytest, pytest-cov, pytest-socket, ruff | MIT | development only |
| diff-cover | Apache-2.0 | development only |
| PyTorch, chronos-forecasting | Apache-2.0 (PyTorch bundles BSD and LLVM-exception parts) | optional extra `[foundation]` |
| timesfm | Apache-2.0 (PyPI metadata and repository `pyproject.toml`, 3.0.2) | optional extra `[foundation]`: runs TimesFM 2.5 |

**Compatibility with MIT:** all of these are permissive (MIT, BSD, Apache-2.0) or file-level copyleft (MPL-2.0,
unmodified and only used as a library), so they can be used by an MIT project and shipped in its Docker image.
Apache-2.0 components keep their `NOTICE` files when redistributed. No dependency is GPL, AGPL or LGPL.

## Front-end assets

| Asset | Licence | How it is used |
|---|---|---|
| Plotly.js | MIT | loaded from the Plotly CDN by the web app pages, not stored in the repository |

## Data

| Data | Licence / terms | Notes |
|---|---|---|
| Open-Meteo APIs (archive, forecast, previous runs) | Data: **CC BY 4.0**; the free API is for **non-commercial** use only | Attribution "Weather data by Open-Meteo.com" with a link is required on every page that shows the data. A commercial deployment needs an Open-Meteo API subscription. |
| ERA5 / ERA5-Land reanalysis (through Open-Meteo) | Copernicus Climate Change Service licence | Attribution to Copernicus / ECMWF required (*to verify* the exact wording) |
| NWP models through Open-Meteo: ECMWF IFS and AIFS, NOAA GFS and GraphCast-GFS, DWD ICON, JMA GSM, UK Met Office, Canada GEM | Served by Open-Meteo under CC BY 4.0; each national weather service has its own open-data terms | *to verify* per provider before naming a model's output on a public page |
| NOAA GHCN-Daily station data (#30) | U.S. Government data; some non-U.S. stations carry WMO Resolution 40 restrictions | *to verify* in the GHCN-Daily readme before redistributing station files |

Raw data is never committed (`data/` is git-ignored); only derived scores are published.

## Model weights

| Model | Weights licence | How it is used |
|---|---|---|
| Chronos-Bolt (`amazon/chronos-bolt-small`) | Apache-2.0 (Hugging Face model card) | downloaded at run time for zero-shot forecasts (`meteo.foundation`) |
| TimesFM 2.5 (`google/timesfm-2.5-200m-pytorch`) | Apache-2.0 (Hugging Face model card, read 2026-12-18; issue #38) | downloaded at run time for zero-shot forecasts (`meteo.foundation`); pretrained on GiftEvalPretrain, Wikimedia Pageviews, Google Trends and synthetic data |
| GraphCast | weights are CC BY-NC-SA 4.0 (*to verify*) | **not run here**: the project only reads NOAA's GraphCast-GFS forecasts through Open-Meteo |
| ECMWF AIFS | ECMWF open data (*to verify*) | **not run here**: forecasts are read through Open-Meteo |

A new data source or model must add a row here in the same pull request (see the `add-forecast-source` skill).
