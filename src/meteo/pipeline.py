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


BASELINES = ("climatology", "persistence")


def prob_threshold(cfg: dict) -> float | str:
    """`prob_threshold` from the config: a float in (0, 1), or `"auto"` (tuned per fold on the train tail)."""
    value = cfg.get("prob_threshold", 0.5)
    if isinstance(value, str):
        if value != "auto":
            raise ValueError(f"prob_threshold must be a float in (0, 1) or 'auto', got {value!r}.")
        return value
    return float(value)


def compute_metrics(
    predictions: pd.DataFrame,
    task: str,
    clim_preds: pd.Series | None = None,
    pers_preds: pd.Series | None = None,
) -> dict[str, float]:
    """Metrics for walk-forward predictions, with skill against Climatology and Persistence.

    Every series is aligned on the index shared by the predictions and the baselines given, so a
    skill score always compares the same timestamps. For rain, CSI and accuracy use the `y_pred`
    column, i.e. the threshold each fold actually applied (fixed or tuned with `prob_threshold: auto`).
    """
    p = predictions
    common = p.index
    for base in (clim_preds, pers_preds):
        if base is not None:
            common = common.intersection(base.index)
    p = p.loc[common]
    clim = None if clim_preds is None else clim_preds.loc[common]
    pers = None if pers_preds is None else pers_preds.loc[common]
    if task == "rain":
        return classification_metrics(p["y_true"], p["proba"], y_pred=p["y_pred"], baseline_proba=clim, pers_proba=pers)
    return regression_metrics(p["y_true"], p["y_pred"], baseline_pred=clim, pers_pred=pers)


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
    clim_preds: pd.Series | None = None,
    pers_preds: pd.Series | None = None,
) -> Experiment:
    horizon = cfg["horizons"][timeframe] if horizon is None else horizon
    rain_thr = float(cfg.get("rain_threshold_mm", 1.0))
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
        prob_threshold=prob_threshold(cfg),
        rain_threshold_mm=rain_thr,
    )
    metrics = compute_metrics(wf.predictions, task, clim_preds=clim_preds, pers_preds=pers_preds)
    return Experiment(model=model, task=task, wf=wf, metrics={"model": model, **metrics})


def _baseline_series(exps: dict[str, Experiment], name: str, task: str) -> pd.Series | None:
    """Forecast series of baseline `name` (probability for rain), or None if it was not run."""
    if name not in exps:
        return None
    return exps[name].wf.predictions["proba" if task == "rain" else "y_pred"]


def period_summary(
    exps: dict[str, Experiment],
    task: str,
    cfg: dict,
    start=None,
    end=None,
) -> pd.DataFrame:
    """Re-score every experiment on predictions with start <= time < end.

    Skill is reported against Climatology (`skill_vs_clim`) and Persistence (`skill_vs_pers`) when
    those baselines were run; a baseline gets no skill score against itself.
    """
    bases = {}
    for b in BASELINES:
        series = _baseline_series(exps, b, task)
        bases[b] = None if series is None else slice_period(series, start, end)
    rows = []
    for name, exp in exps.items():
        preds = slice_period(exp.wf.predictions, start, end)
        if preds.empty:
            continue
        clim = None if name == "climatology" else bases["climatology"]
        pers = None if name == "persistence" else bases["persistence"]
        metrics = compute_metrics(preds, task, clim_preds=clim, pers_preds=pers)
        rows.append({"model": name, "n": len(preds), **metrics})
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

    # Run the baselines first so every other model gets skill scores against both of them.
    exps: dict[str, Experiment] = {}
    for b in BASELINES:
        if b in chosen_models:
            exps[b] = run_experiment(weather, timeframe, task, b, cfg, horizon=horizon)
    clim = _baseline_series(exps, "climatology", task)
    pers = _baseline_series(exps, "persistence", task)

    for m in chosen_models:
        if m in BASELINES:
            continue
        exps[m] = run_experiment(weather, timeframe, task, m, cfg, horizon=horizon, clim_preds=clim, pers_preds=pers)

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
        "prob_threshold": prob_threshold(cfg),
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
                **({"fold_thresholds": exp.wf.folds["threshold"].tolist()} if "threshold" in exp.wf.folds else {}),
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
