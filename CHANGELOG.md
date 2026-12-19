# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html) (see "Releases" in `CONTRIBUTING.md`).

## [Unreleased]

The first tagged release, `v1.0.0`, is cut after the one-time holdout run (#12).

### Added

- ERA5 checked against NOAA GHCN-Daily weather stations in Hanoi, Da Nang and Ho Chi Minh City, overall and by
  season, with the blend's temperature leaderboard re-scored against the stations (`meteo.stations`) (#30).
- Rain reliability diagnostics for the blend (Murphy Brier decomposition per source, `meteo.analysis`) and optional
  rain calibration (isotonic / Platt on the tail of each training window) and rain features (`wet5`, `season`),
  off by default because they did not lower the Brier score (#32, experiment #54).
- TimesFM 2.5 (`google/timesfm-2.5-200m-pytorch`) as a second zero-shot foundation model next to Chronos-Bolt;
  `meteo.blend --foundation` now blends every registered foundation model and `--foundation-model NAME` picks
  them one by one (#31, experiment #52).
- Open forecast benchmark and blend: archived NWP and AI-model forecasts by lead time (`meteo.nwp_archive`), zero-shot
  Chronos-Bolt (`meteo.foundation`, optional extra `[foundation]`) and a rolling-window EMOS blend with calibrated
  spread and a logistic rain blend, scored against the raw NWP mean (`meteo.blend`, leaderboard CLI) (#40,
  experiment #45).
- The blend's own holdout (`blend.holdout_start`) behind `holdout_released`, and the forecast source and blend
  contracts in `docs/CONTRACTS.md` (#40, decided in #29).
- Web app (FastAPI + HTML/JS) with the forecast and model verification pages, a JSON API and a Dockerfile (#26).
- Forecast for any place (search), a forecast page laid out like a weather website with Open-Meteo NWP and air
  quality, and the model's skill at each place and horizon (#24).
- Live forecast inputs from the Open-Meteo forecast API corrected by their 30-day offset to ERA5 (#24, experiment #23).
- Bilingual documentation (English and Vietnamese) organised by Diátaxis, a command line reference, Vietnamese READMEs
  and contributor guides (#43).
- Weather forecast page for end users: current conditions, hourly and 7-day outlook and the project's ML forecast
  with its local skill (#21).
- Seasonal error analysis, reliability diagram, cost-loss curve and a Vietnamese explainer (`docs/GIAI-THICH.md`)
  in the dashboard (#19).
- Persistence baseline in the pipeline next to Climatology, and `prob_threshold: auto` tuned per fold on the
  train tail (#18).
- Auto threshold, sliding walk-forward windows, skill scores against both baselines and the cost-loss
  curve (#16).
- Seasonal error analysis and reliability bins in `meteo.analysis` (#15).
- Causal weather features, cross-city features and the EDA notebook (#8), re-run on ERA5 seamless (#17).
- Chunked Open-Meteo loader with retries, Design/Holdout split and the batch pipeline (#9).
- Rain probability calibration (Platt / isotonic), off by default (#27).
- Claude Code skills for contributing and for the ai_proof review gate (#13).

### Changed

- The web app is the single UI and shows the results: a Benchmark page (leaderboard by city and lead), a Forecast page
  (today's run of every model, the live blend with its 80% interval and the ML forecast) and a Model check page with
  errors by season, the rain reliability diagram and the cost-loss value (#47).
- Climatology baseline averages a ±15 day circular window; LightGBM for rain uses shallower trees (#27).
- Module ownership and shared-file rules in `CONTRIBUTING.md` (#11).

### Removed

- The Streamlit app, the weather-website extras (current conditions, hourly strip, air quality, UV, sunrise), the
  search for any place and the per-place trust panel; the web app covers the four configured cities (#47).

### Fixed

- Rain CSI and accuracy use each fold's own threshold instead of one global threshold (#18).

### Infrastructure

- Public demo on Hugging Face Spaces: a workflow rebuilds the Design-period results weekly and deploys the web app
  on every push to `main` (#34).
- Open-source standards: code of conduct, security policy, issue templates, changelog and release workflow, licence
  table with a CI licence check, MkDocs documentation site, Dependabot, pre-commit, CodeQL, citation metadata and a
  95% coverage gate (#41).
- CI with offline tests (`pytest-socket`), Python 3.11–3.13, coverage gates on all code and on changed lines,
  and repository hygiene checks (#14).

[Unreleased]: https://github.com/Yii-de/meteo-ml/commits/main
