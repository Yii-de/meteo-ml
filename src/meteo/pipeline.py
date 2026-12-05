"""End-to-end weather pipeline: data -> features -> walk-forward -> metrics (owned by Member 1).

Usage:
    python -m meteo.pipeline --city hanoi --tf 1d --task rain
    python -m meteo.pipeline --city hanoi --tf 1d --task rain --include-holdout   # Phase 4 only
    python -m meteo.pipeline --all                                                  # every city x tf x task

By default the data is cut at `holdout_start` (config.yaml) before features and labels are built, so
nothing from the holdout period can influence model, feature or threshold selection.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from meteo.contracts import TASKS, TIMEFRAMES
from meteo.data import load_weather
from meteo.features import build_features
from meteo.labels import make_dataset
from meteo.metrics import classification_metrics, regression_metrics
from meteo.models import MODEL_NAMES
from meteo.validation import WalkForwardResult, run_walk_forward

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"


def load_config(path: Path = ROOT / "config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def holdout_start(cfg: dict) -> pd.Timestamp:
    return _utc(cfg["holdout_start"])


def _utc(ts) -> pd.Timestamp:
    ts = pd.Timestamp(ts)
    return ts.tz_localize("UTC") if ts.tz is None else ts.tz_convert("UTC")


def slice_period(df: pd.DataFrame | pd.Series, start=None, end=None):
    """Rows with start <= index < end (either bound may be None; naive bounds are read as UTC)."""
    mask = np.ones(len(df), dtype=bool)
    if start is not None:
        mask &= df.index >= _utc(start)
    if end is not None:
        mask &= df.index < _utc(end)
    return df[mask]


def compute_metrics(
    predictions: pd.DataFrame,
    task: str,
    prob_threshold: float = 0.5,
    baseline_preds: pd.Series | None = None,
) -> dict[str, float]:
    """Metrics for walk-forward predictions, with skill against `baseline_preds` on the shared index."""
    p = predictions
    if baseline_preds is not None:
        common = p.index.intersection(baseline_preds.index)
        p, baseline_preds = p.loc[common], baseline_preds.loc[common]
    if task == "rain":
        return classification_metrics(p["y_true"], p["proba"], threshold=prob_threshold, baseline_proba=baseline_preds)
    return regression_metrics(p["y_true"], p["y_pred"], baseline_pred=baseline_preds)


@dataclass
class Experiment:
    model: str
    task: str
    wf: WalkForwardResult
    metrics: dict[str, float]


def run_experiment(
    weather: pd.DataFrame,
    timeframe: str,
    task: str,
    model: str,
    cfg: dict,
    horizon: int | None = None,
    baseline_preds: pd.Series | None = None,
) -> Experiment:
    horizon = cfg["horizons"][timeframe] if horizon is None else horizon
    rain_thr = float(cfg.get("rain_threshold_mm", 1.0))
    prob_thr = float(cfg.get("prob_threshold", 0.5))
    wf_cfg = cfg["walk_forward"]

    features = build_features(weather, rain_threshold_mm=rain_thr, timeframe=timeframe)
    X, y, _ = make_dataset(features, weather, task=task, horizon=horizon, rain_threshold_mm=rain_thr)
    wf = run_walk_forward(
        model_name=model,
        task=task,
        X=X,
        y=y,
        train_min=wf_cfg["train_min"][timeframe],
        test_size=wf_cfg["test_size"][timeframe],
        gap=max(wf_cfg["gap"], horizon),
        prob_threshold=prob_thr,
        rain_threshold_mm=rain_thr,
    )
    metrics = compute_metrics(wf.predictions, task, prob_threshold=prob_thr, baseline_preds=baseline_preds)
    return Experiment(model=model, task=task, wf=wf, metrics={"model": model, **metrics})


def _baseline_series(exps: dict[str, Experiment], task: str) -> pd.Series | None:
    if "climatology" not in exps:
        return None
    return exps["climatology"].wf.predictions["proba" if task == "rain" else "y_pred"]


def period_summary(
    exps: dict[str, Experiment],
    task: str,
    cfg: dict,
    start=None,
    end=None,
) -> pd.DataFrame:
    """Re-score every experiment on predictions with start <= time < end (skill vs climatology)."""
    prob_thr = float(cfg.get("prob_threshold", 0.5))
    base = _baseline_series(exps, task)
    base = None if base is None else slice_period(base, start, end)
    rows = []
    for name, exp in exps.items():
        preds = slice_period(exp.wf.predictions, start, end)
        if preds.empty:
            continue
        b = None if name == "climatology" else base
        rows.append({"model": name, "n": len(preds), **compute_metrics(preds, task, prob_thr, b)})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).set_index("model")


def run_all(
    city: str,
    timeframe: str,
    task: str,
    cfg: dict,
    horizon: int | None = None,
    models: tuple[str, ...] | None = None,
    refresh: bool = False,
    include_holdout: bool = False,
) -> tuple[pd.DataFrame, dict[str, Experiment]]:
    """Run every model; the returned summary always covers the Design period only.

    With `include_holdout=False` (default) the weather series is truncated at `holdout_start` first,
    so holdout observations never enter features, labels or training. Use `period_summary` on the
    returned experiments to score the holdout period when `include_holdout=True`.
    """
    weather = load_weather(city, cfg, timeframe=timeframe, refresh=refresh)
    if not include_holdout:
        weather = slice_period(weather, end=holdout_start(cfg))
    chosen_models = models if models is not None else MODEL_NAMES[task]

    # Run climatology first so all other models get Skill Score relative to climatology.
    exps: dict[str, Experiment] = {}
    clim_series: pd.Series | None = None
    if "climatology" in chosen_models:
        clim_exp = run_experiment(weather, timeframe, task, "climatology", cfg, horizon=horizon)
        exps["climatology"] = clim_exp
        clim_series = clim_exp.wf.predictions["proba"] if task == "rain" else clim_exp.wf.predictions["y_pred"]

    for m in chosen_models:
        if m == "climatology":
            continue
        exps[m] = run_experiment(weather, timeframe, task, m, cfg, horizon=horizon, baseline_preds=clim_series)

    exps = {m: exps[m] for m in chosen_models}
    return period_summary(exps, task, cfg, end=holdout_start(cfg)), exps


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def run_metadata(
    city: str,
    timeframe: str,
    task: str,
    cfg: dict,
    horizon: int | None,
    exps: dict[str, Experiment],
    include_holdout: bool,
) -> dict:
    """Configuration and fold counts needed to reproduce or audit one pipeline run."""
    wf_cfg = cfg["walk_forward"]
    h = cfg["horizons"][timeframe] if horizon is None else horizon
    return {
        "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "git_commit": _git_commit(),
        "city": city,
        "timeframe": timeframe,
        "task": task,
        "horizon": h,
        "include_holdout": include_holdout,
        "holdout_start": str(cfg["holdout_start"]),
        "since": str(cfg["since"]),
        "rain_threshold_mm": float(cfg.get("rain_threshold_mm", 1.0)),
        "prob_threshold": float(cfg.get("prob_threshold", 0.5)),
        "walk_forward": {
            "train_min": wf_cfg["train_min"][timeframe],
            "test_size": wf_cfg["test_size"][timeframe],
            "gap": max(wf_cfg["gap"], h),
        },
        "models": {
            name: {
                "n_folds": len(exp.wf.folds),
                "n_predictions": len(exp.wf.predictions),
                "first_prediction": exp.wf.predictions.index.min().isoformat(),
                "last_prediction": exp.wf.predictions.index.max().isoformat(),
            }
            for name, exp in exps.items()
        },
    }


def run_and_save(
    city: str,
    timeframe: str,
    task: str,
    cfg: dict,
    horizon: int | None = None,
    models: tuple[str, ...] | None = None,
    refresh: bool = False,
    include_holdout: bool = False,
    results_dir: Path = RESULTS_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Run one city/timeframe/task, print the tables, and write CSVs + metadata JSON to `results_dir`."""
    summary, exps = run_all(
        city, timeframe, task, cfg, horizon=horizon, models=models, refresh=refresh, include_holdout=include_holdout
    )
    print(f"\n{city} · {timeframe} · task={task}")
    print(f"\n[Design < {cfg['holdout_start']}]\n")
    print(summary.round(4))
    holdout = None
    if include_holdout:
        holdout = period_summary(exps, task, cfg, start=holdout_start(cfg))
        print(f"\n[HOLDOUT >= {cfg['holdout_start']}]  (do not use for selection)\n")
        print(holdout.round(4))

    results_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{city}_{timeframe}_{task}"
    summary.to_csv(results_dir / f"{tag}_summary.csv")
    if holdout is not None:
        holdout.to_csv(results_dir / f"{tag}_holdout_summary.csv")
    for name, exp in exps.items():
        exp.wf.predictions.to_csv(results_dir / f"{tag}_{name}_predictions.csv")
    meta = run_metadata(city, timeframe, task, cfg, horizon, exps, include_holdout)
    (results_dir / f"{tag}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSaved results to {results_dir}/{tag}_*")
    return summary, holdout


def run_batch(
    cfg: dict,
    cities: list[str] | None = None,
    timeframes: list[str] | None = None,
    tasks: list[str] | None = None,
    models: tuple[str, ...] | None = None,
    refresh: bool = False,
    include_holdout: bool = False,
    results_dir: Path = RESULTS_DIR,
) -> pd.DataFrame:
    """Run every city x timeframe x task with default horizons; returns and saves one long table."""
    frames = []
    for city in cities or list(cfg["cities"]):
        for tf in timeframes or list(cfg["timeframes"]):
            for task in tasks or list(cfg["tasks"]):
                chosen = None if models is None else tuple(m for m in models if m in MODEL_NAMES[task])
                if chosen == ():
                    continue
                design, holdout = run_and_save(
                    city,
                    tf,
                    task,
                    cfg,
                    models=chosen,
                    refresh=refresh,
                    include_holdout=include_holdout,
                    results_dir=results_dir,
                )
                for period, table in (("design", design), ("holdout", holdout)):
                    if table is not None and not table.empty:
                        frames.append(table.reset_index().assign(city=city, timeframe=tf, task=task, period=period))

    keys = ["city", "timeframe", "task", "period", "model"]
    if not frames:
        raise ValueError(f"No experiments ran: none of models={models} is available for the selected tasks.")
    combined = pd.concat(frames, ignore_index=True)
    combined = combined[keys + [c for c in combined.columns if c not in keys]]
    results_dir.mkdir(parents=True, exist_ok=True)
    combined.to_csv(results_dir / "all_summary.csv", index=False)
    print(f"\nSaved combined table ({len(combined)} rows) to {results_dir}/all_summary.csv")
    return combined


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--city", default=next(iter(cfg["cities"])), choices=list(cfg["cities"]))
    ap.add_argument("--tf", default=cfg["timeframes"][0], choices=list(TIMEFRAMES))
    ap.add_argument("--task", default=cfg["tasks"][0], choices=list(TASKS))
    ap.add_argument("--horizon", type=int, default=None)
    ap.add_argument("--models", nargs="+", default=None, help="Subset of models to run")
    ap.add_argument("--refresh", action="store_true", help="Re-download weather data, ignoring Parquet cache")
    ap.add_argument(
        "--include-holdout",
        action="store_true",
        help=f"Also evaluate the holdout period (>= {cfg['holdout_start']}). Phase 4 only: run once, frozen config.",
    )
    ap.add_argument("--all", action="store_true", help="Run every city x timeframe x task with default horizons")
    args = ap.parse_args()
    models = tuple(args.models) if args.models else None

    if args.all:
        if args.horizon is not None:
            ap.error("--horizon cannot be combined with --all (default horizons per timeframe are used)")
        run_batch(cfg, models=models, refresh=args.refresh, include_holdout=args.include_holdout)
        return

    run_and_save(
        args.city,
        args.tf,
        args.task,
        cfg,
        horizon=args.horizon,
        models=models,
        refresh=args.refresh,
        include_holdout=args.include_holdout,
    )


if __name__ == "__main__":
    main()
