"""Zero-shot forecasts from a pretrained time-series foundation model (Chronos-Bolt) as one more blend source.

The model is never trained here. For every issue day `t` it reads the last `context` ERA5 days up to and including
`t` and forecasts the next `max(lead_days)` days, so a forecast only ever uses data `<= t`. The output has the same
shape as `meteo.nwp_archive` (`temp_d{N}`, `precip_d{N}` on target days), so `meteo.blend` treats it like a model.

Needs the optional extra: pip install -e ".[foundation]" (PyTorch + chronos-forecasting, CPU is enough).
Weights (Apache-2.0) are downloaded from Hugging Face on first use; cache: `data/tsfm_{city}_{name}.parquet`.

Caveat: the model was pretrained on public series that may include weather data from the evaluation years, so
its scores are an upper bound on what it would do on truly unseen data.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from meteo.data import DATA_DIR
from meteo.nwp_archive import LEAD_DAYS

FOUNDATION_MODELS: dict[str, str] = {"chronos": "amazon/chronos-bolt-small"}
CONTEXT_DAYS = 512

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
    """Cached zero-shot forecasts for `targets`; recomputed when the cache does not cover them."""
    path = cache_path(city, name)
    if path.exists() and not refresh:
        cached = pd.read_parquet(path)
        if targets.isin(cached.index).all():
            return cached.reindex(targets).rename_axis("time")
    predict = predict or chronos_predictor(FOUNDATION_MODELS[name])
    df = zero_shot_forecasts(weather, targets, predict)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df
