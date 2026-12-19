# meteo-ml

Forecast **daily temperature** and the **chance of rain** for Vietnamese cities, and measure honestly how good a
forecast is.

- **Causal by construction.** A forecast for day `D` issued `N` days ahead only uses data available at the end of
  day `D - N`. Every feature and forecast source has a test that tampers with the future and checks nothing changes.
- **Walk-forward validation** with an embargo, and a holdout period that is evaluated exactly once.
- **Honest references.** Every model is compared with Persistence and Climatology, and the multi-model blend with
  the raw mean of public NWP models, the forecast anyone can already get for free.
- **Open benchmark** (in progress, roadmap [#39](https://github.com/Yii-de/meteo-ml/issues/39)): physics-based NWP
  (ECMWF IFS, GFS, ICON, ...), AI weather models (ECMWF AIFS, GraphCast) and time-series foundation models
  (Chronos-Bolt, TimesFM 2.5) scored on the same days, and blended into one probabilistic forecast.

| Where to go | |
|---|---|
| Install and run | [Getting started](getting-started.md) |
| How the evaluation works | [Methodology](explanation/methodology.md) |
| Put your model on the leaderboard | [Add a forecast source](how-to/add-forecast-source.md) |
| Contribute code, docs or experiments | [Contributing](how-to/contribute.md) |
| Interfaces between modules | [Module contracts](CONTRACTS.md) |
| Licences of code, data and models | [Licences](reference/licenses.md) |
| Người mới, đọc bằng tiếng Việt | [Giải thích](explanation/concepts.md) · [README tiếng Việt](https://github.com/Yii-de/meteo-ml/blob/main/README.vi.md) |

The code is released under the MIT License. Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0;
the free API is for non-commercial use), including ERA5 reanalysis from the Copernicus Climate Change Service.
