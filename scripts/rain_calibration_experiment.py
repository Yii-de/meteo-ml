"""Rain-calibration experiment of the blend on the Design period (issue #32; written to a scratch folder, not results/).

For every city and lead 1-5 it runs the blend's walk-forward with each rain configuration (calibration x extra
features) on the same table and saves, per configuration, the rain scores and the Murphy decomposition of every
source, plus the rain probabilities for the reliability diagram. Design period only: the data stops at
`blend_design_end`, and `--include-holdout` does not exist here.

    python scripts/rain_calibration_experiment.py --out <scratch dir> [--city hanoi] [--horizon 1]
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from meteo import blend as bl
from meteo.analysis import rain_reliability_table
from meteo.data import load_weather
from meteo.nwp_archive import NWP_MODELS, load_nwp_runs
from meteo.pipeline import load_config

# Round 1 crossed {none, isotonic, platt} with {none, wet5, season, wet5+season}, but with a 45-day calibration tail
# (25% of the 180-day window) and `MIN_CALIBRATION_DAYS = 60` the calibration never ran. Round 2 (this list) lowers that
# minimum to 30 days and also tries a 40% tail.
CONFIGS = [(None, 0.25, ()), (None, 0.25, ("wet5",))]
CONFIGS += list(itertools.product(("isotonic", "platt"), (0.25, 0.4), ((), ("wet5",))))  # 10 rain configurations


def label(calibration: str | None, share: float, features: tuple[str, ...]) -> str:
    return "+".join([f"{calibration}@{share:g}" if calibration else "base", *features])


def run_city(city: str, horizons: list[int], out: str) -> str:
    cfg = load_config()
    train_min, window = bl.blend_settings(cfg)
    end, _ = bl.blend_design_end(cfg)
    weather = load_weather(city, cfg, "1d")
    weather = weather[weather.index < end]
    models = list(NWP_MODELS)
    sources = {m: load_nwp_runs(city, m, cfg) for m in models}
    folder = Path(out)
    scores, parts = [], []
    for h in horizons:
        table = bl.source_table(weather, sources, h)
        for calibration, share, features in CONFIGS:
            name = label(calibration, share, features)
            preds = bl.walk_forward_blend(
                table,
                weather,
                models,
                h,
                rain_threshold_mm=float(cfg["rain_threshold_mm"]),
                train_min=train_min,
                ensemble=models,
                window=window,
                rain_calibration=calibration,
                rain_features=features,
                rain_calibration_share=share,
            )
            if preds.empty:
                continue
            names = ["blend", "nwp_mean", *models, *bl.BASELINES]
            s = bl.score(preds, names)[["n", "bss", "brier", "bss_vs_clim"]]
            d = rain_reliability_table(preds, names)[["reliability", "resolution", "uncertainty", "ece"]]
            both = s.join(d).reset_index()
            both.insert(0, "config", name)
            both.insert(0, "horizon", h)
            both.insert(0, "city", city)
            scores.append(both)
            keep = preds[["obs_rain", "blend_rain", "nwp_mean_rain"]].copy()
            keep["city"], keep["horizon"], keep["config"] = city, h, name
            parts.append(keep)
        print(f"{city} +{h} done", flush=True)
    pd.concat(scores).to_csv(folder / f"scores_{city}.csv", index=False)
    pd.concat(parts).to_parquet(folder / f"probs_{city}.parquet")
    return city


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="scratch folder for the outputs (not results/)")
    parser.add_argument("--city", action="append", help="default: every city in config.yaml")
    parser.add_argument("--horizon", type=int, action="append", help="default: 1-5")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    cities = args.city or list(cfg["cities"])
    horizons = args.horizon or [1, 2, 3, 4, 5]
    start = time.time()
    with ProcessPoolExecutor(max_workers=len(cities)) as pool:
        for city in pool.map(run_city, cities, [horizons] * len(cities), [str(out)] * len(cities)):
            print(f"finished {city} after {time.time() - start:.0f}s", flush=True)
    end, reason = bl.blend_design_end(cfg)
    meta = {
        "configs": [label(*c) for c in CONFIGS],
        "n_configs": len(CONFIGS),
        "period": f"Design < {end:%Y-%m-%d} ({reason})",
        "cities": cities,
        "horizons": horizons,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
