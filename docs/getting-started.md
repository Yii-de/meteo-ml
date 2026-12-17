# Getting started

Python 3.11 or newer. No API key is needed: data comes from the free Open-Meteo APIs and is cached in `data/`.

```bash
git clone https://github.com/Yii-de/meteo-ml.git
cd meteo-ml
python -m venv .venv && source .venv/bin/activate     # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest                                                 # offline unit tests, no network
```

## Run the ERA5 pipeline

```bash
python -m meteo.data --all                             # download and cache ERA5 for every city in config.yaml
python -m meteo.pipeline --city hanoi --tf 1d --task rain
python -m meteo.pipeline --all                         # every city x timeframe x task
```

Each run prints the Design-period table (every model with its skill against Persistence and Climatology) and writes
predictions and a `*_meta.json` file (config, folds, git commit) to `results/`. The holdout period is cut off unless
`--include-holdout` is given, which only the one-time Phase 4 run does.

## Run the benchmark and the blend

Available once [pull request #40](https://github.com/Yii-de/meteo-ml/pull/40) is merged:

```bash
python -m meteo.nwp_archive --all                      # archived NWP / AI forecasts by lead, cached in data/
pip install -e ".[foundation]"                         # optional: PyTorch + Chronos-Bolt, CPU is enough
python -m meteo.blend --city hanoi --horizon 1         # one city and lead
python -m meteo.blend --all --foundation               # leaderboard -> results/blend_leaderboard_design.csv
```

## Run the apps

```bash
uvicorn meteo.api:app --reload                         # web app at http://127.0.0.1:8000 (API docs at /api/docs)
streamlit run app.py                                   # Streamlit version at http://localhost:8501
docker build -t meteo-ml . && docker run -p 8000:8000 -v "$PWD/data:/app/data" meteo-ml
```

## Optional extras

| Extra | Installs | For |
|---|---|---|
| `dev` | pytest, ruff, diff-cover | tests and linting |
| `notebook` | Jupyter, matplotlib | `notebooks/eda.ipynb` |
| `docs` | MkDocs Material, mkdocstrings | this site: `mkdocs serve` |

## Configuration

Everything that changes results lives in `config.yaml`: cities, timeframes, horizons, the rain threshold, the holdout
start and the walk-forward windows. Keys are frozen before the holdout run.
