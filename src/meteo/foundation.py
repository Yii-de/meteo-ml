"""Zero-shot forecasts from pretrained time-series foundation models (Chronos-Bolt, TimesFM 2.5) as blend sources.

The model is never trained here. For every issue day `t` it reads the last `context` ERA5 days up to and including
`t` and forecasts the next `max(lead_days)` days, so a forecast only ever uses data `<= t`. The output has the same
shape as `meteo.nwp_archive` (`temp_d{N}`, `precip_d{N}` on target days), so `meteo.blend` treats it like a model.

Needs the optional extra: pip install -e ".[foundation]" (PyTorch, chronos-forecasting and timesfm; CPU is enough).
Weights (both Apache-2.0, see docs/reference/licenses.md) are downloaded from Hugging Face on first use; cache:
`data/tsfm_{city}_{name}.parquet`, one file per model. Models are registered by name in `FOUNDATION_MODELS` (weights)
and `PREDICTORS` (how to run them); each returns the **median** forecast so the sources are comparable.

Caveat: the model was pretrained on public series that may include weather data from the evaluation years, so
its scores are an upper bound on what it would do on truly unseen data.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from meteo.data import DATA_DIR
from meteo.nwp_archive import LEAD_DAYS

FOUNDATION_MODELS: dict[str, str] = {
    "chronos": "amazon/chronos-bolt-small",
    "timesfm": "google/timesfm-2.5-200m-pytorch",
}
CONTEXT_DAYS = 512

#: TimesFM returns quantiles as `[mean, q0.1, q0.2, ..., q0.9]` along the last axis: the median (q0.5) is column 5.
TIMESFM_QUANTILE_COLUMNS = 10
TIMESFM_MEDIAN_COLUMN = 5

#: (list of 1-D contexts, prediction length) -> array (batch, prediction length) of median forecasts
Predictor = Callable[[list[np.ndarray], int], np.ndarray]


def chronos_predictor(  # pragma: no cover - needs torch and downloaded weights
    model_id: str = FOUNDATION_MODELS["chronos"], batch_size: int = 64
) -> Predictor:
    """Median forecasts from a Chronos(-Bolt) checkpoint on CPU."""
    import torch
    from chronos import BaseChronosPipeline

    pipeline = BaseChronosPipeline.from_pretrained(model_id, device_map="cpu", dtype=torch.float32)

    def predict(contexts: list[np.ndarray], length: int) -> np.ndarray:
        out = []
        for i in range(0, len(contexts), batch_size):
            batch = [torch.tensor(c, dtype=torch.float32) for c in contexts[i : i + batch_size]]
            quantiles, _ = pipeline.predict_quantiles(batch, prediction_length=length, quantile_levels=[0.5])
            out.append(quantiles[..., 0].numpy())
        return np.concatenate(out)

    return predict


def timesfm_median(quantiles: np.ndarray) -> np.ndarray:
    """Median forecasts `(batch, length)` from TimesFM's `(batch, length, 10)` output `[mean, q0.1 ... q0.9]`."""
    q = np.asarray(quantiles)
    if q.ndim != 3 or q.shape[-1] != TIMESFM_QUANTILE_COLUMNS:
        raise ValueError(
            f"Expected TimesFM quantiles of shape (batch, length, {TIMESFM_QUANTILE_COLUMNS}), got {q.shape}."
        )
    return q[..., TIMESFM_MEDIAN_COLUMN]


def timesfm_predictor(  # pragma: no cover - needs torch, timesfm and downloaded weights
    model_id: str = FOUNDATION_MODELS["timesfm"],
    batch_size: int = 32,
    max_context: int = CONTEXT_DAYS,
    max_horizon: int = max(LEAD_DAYS),
) -> Predictor:
    """Median forecasts from the TimesFM 2.5 (200M) PyTorch checkpoint on CPU.

    `max_context` is rounded up to a multiple of 32 and `max_horizon` to a multiple of 128 by `timesfm` itself.
    The options follow the model card (input normalisation, continuous quantile head, flip invariance).
    """
    import timesfm

    if not hasattr(timesfm, "TimesFM_2p5_200M_torch"):  # timesfm silently drops that class without PyTorch
        raise ImportError('TimesFM 2.5 needs PyTorch: pip install -e ".[foundation]"')
    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(model_id, torch_compile=False)
    model.compile(
        timesfm.ForecastConfig(
            max_context=max_context,
            max_horizon=max_horizon,
            normalize_inputs=True,
            per_core_batch_size=batch_size,  # CPU has one "core": this is the decoding batch size
            use_continuous_quantile_head=True,
            force_flip_invariance=True,
            infer_is_positive=True,
            fix_quantile_crossing=True,
        )
    )

    def predict(contexts: list[np.ndarray], length: int) -> np.ndarray:
        # `forecast` pads the list it receives, so hand it a copy.
        _, quantiles = model.forecast(horizon=length, inputs=[np.asarray(c, dtype=np.float32) for c in contexts])
        return timesfm_median(quantiles)

    return predict


#: model name -> function building its `Predictor` from the Hugging Face id in `FOUNDATION_MODELS`
PREDICTORS: dict[str, Callable[[str], Predictor]] = {"chronos": chronos_predictor, "timesfm": timesfm_predictor}


def zero_shot_forecasts(
    weather: pd.DataFrame,
    targets: pd.DatetimeIndex,
    predict: Predictor,
    lead_days: tuple[int, ...] = LEAD_DAYS,
    context: int = CONTEXT_DAYS,
) -> pd.DataFrame:
    """Forecasts for every target day and lead, each issued `lead` days before from ERA5 days `<=` the issue day."""
    daily = weather[["temp", "precip"]].asfreq("D")
    longest = max(lead_days)
    first = targets.min() - pd.Timedelta(days=longest)
    last = targets.max() - pd.Timedelta(days=min(lead_days))
    issues = daily.index[(daily.index >= first) & (daily.index <= last)]
    out = pd.DataFrame(index=targets.rename("time"), dtype=float)
    for var in ("temp", "precip"):
        # Causal fill of short gaps (the series is already QC'd); a context never reads past its issue day.
        series = daily[var].ffill()
        contexts, keep = [], []
        for t in issues:
            ctx = series.loc[:t].to_numpy()[-context:]
            if len(ctx) >= 2 * longest and not np.isnan(ctx).all():
                contexts.append(ctx[~np.isnan(ctx)])
                keep.append(t)
        preds = predict(contexts, longest) if contexts else np.empty((0, longest))
        if var == "precip":
            preds = np.clip(preds, 0.0, None)
        for n in lead_days:
            values = pd.Series(preds[:, n - 1], index=pd.DatetimeIndex(keep) + pd.Timedelta(days=n))
            out[f"{var}_d{n}"] = values.reindex(out.index)
    return out[[f"{v}_d{n}" for n in lead_days for v in ("temp", "precip")]]


def cache_path(city: str, name: str):
    return DATA_DIR / f"tsfm_{city}_{name}.parquet"


def load_zero_shot(
    city: str,
    weather: pd.DataFrame,
    targets: pd.DatetimeIndex,
    name: str = "chronos",
    predict: Predictor | None = None,
    refresh: bool = False,
) -> pd.DataFrame:
    """Cached zero-shot forecasts for `targets`; recomputed when the cache does not cover them.

    `name` must be a key of `FOUNDATION_MODELS` and `PREDICTORS`; `predict` replaces the real model (tests).
    """
    if name not in FOUNDATION_MODELS or name not in PREDICTORS:
        raise ValueError(f"Unknown foundation model {name!r}. Available: {sorted(FOUNDATION_MODELS)}.")
    path = cache_path(city, name)
    if path.exists() and not refresh:
        cached = pd.read_parquet(path)
        if targets.isin(cached.index).all():
            return cached.reindex(targets).rename_axis("time")
    predict = predict or PREDICTORS[name](FOUNDATION_MODELS[name])
    df = zero_shot_forecasts(weather, targets, predict)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df
