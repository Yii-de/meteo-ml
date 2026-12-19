# Command line

Every command runs from the repository root after `pip install -e .`. Settings come from `config.yaml`; the options
below only choose what to run.

## `python -m meteo.data`

Download ERA5 from Open-Meteo and cache it as Parquet in `data/`.

| Option | Meaning |
|---|---|
| `--all` | every city and timeframe in `config.yaml` |
| `--city CITY [CITY ...]` | cities to download |
| `--tf TF [TF ...]` | timeframes to download (`1d`, `1h`) |
| `--refresh` | download again even when a cache file exists |
| `--update` | download only the days newer than the cache end |

## `python -m meteo.pipeline`

Walk-forward run of every model on the Design period; prints the summary table and writes `results/`.

| Option | Meaning |
|---|---|
| `--city CITY` | city key in `config.yaml` (default: the first one) |
| `--tf {1d,1h}` | timeframe |
| `--task {temp,rain}` | temperature regression or rain classification |
| `--horizon H` | lead in bars (default: `horizons` in `config.yaml`) |
| `--models M [M ...]` | subset of models (`persistence`, `climatology`, `linear`, `lightgbm`) |
| `--refresh` | download the weather data again |
| `--include-holdout` | **Phase 4 only**: also score the holdout, once, on the frozen configuration |
| `--all` | every city × timeframe × task with the default horizons |

## Benchmark commands

### `python -m meteo.nwp_archive`

| Option | Meaning |
|---|---|
| `--all` | every city × model |
| `--city CITY` | city key (repeatable) |
| `--model KEY` | model key in `NWP_MODELS` (repeatable) |
| `--refresh` | download again even when cached |

### `python -m meteo.blend`

| Option | Meaning |
|---|---|
| `--city CITY`, `--horizon N` | one city and lead (repeatable; default `hanoi`, `1`) |
| `--all` | every city and lead 1–5; writes `results/blend_leaderboard_design.csv` and its `.json` metadata |
| `--foundation` | also blend every foundation model: Chronos-Bolt and TimesFM 2.5 (needs the `[foundation]` extra) |
| `--foundation-model NAME` | blend only this foundation model, `chronos` or `timesfm` (repeatable); implies `--foundation` |
| `--train-min DAYS`, `--window DAYS` | override `blend.train_min` and `blend.window` from `config.yaml` |
| `--rain-calibration {isotonic,platt}`, `--rain-feature {wet5,season}` | calibrate the rain probability on the tail of each training window, add a rain feature (repeatable); off by default (#54) |
| `--include-holdout` | **one-off holdout run only** |

### `python -m meteo.stations`

Compares ERA5 daily mean temperature with the NOAA GHCN-Daily stations of Hanoi (Noi Bai), Da Nang and Ho Chi Minh City
(Tan Son Hoa) on the Design period, overall and by season. Station files are cached in `data/ghcn_{station}.parquet`.

| Option | Meaning |
|---|---|
| `--with-blend` | also re-score the `h = 1` temperature leaderboard with the station as the truth and compare the ranks |
