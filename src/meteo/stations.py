"""GHCN-Daily weather-station loader and ERA5 verification helpers (owned by Member 1).

Used to check how closely the ERA5 reanalysis (`meteo.data`) matches real meteorological stations
(Noi Bai, Da Nang, Tan Son Hoa) and whether blend temperature rankings change when scored against
station observations instead of ERA5.
"""

from __future__ import annotations

import argparse
import gzip
import io
import os
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import requests

import meteo.data as data_mod
from meteo.analysis import season_labels
from meteo.blend import blend_design_end, score, source_table, walk_forward_blend
from meteo.metrics import regression_metrics
from meteo.nwp_archive import NWP_MODELS, load_nwp_runs
from meteo.pipeline import load_config

GHCN_BASE_URL = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/by_station"
DATA_DIR = data_mod.DATA_DIR

CITY_STATIONS: dict[str, dict[str, str]] = {
    "hanoi": {"id": "VMM00048820", "name": "Noi Bai (Hanoi)"},
    "danang": {"id": "VMM00048855", "name": "Da Nang"},
    "hcmc": {"id": "VM000048900", "name": "Tan Son Hoa (HCMC)"},
}

_GHCN_COLUMNS = ["station", "date", "element", "value", "mflag", "qflag", "sflag", "obs_time"]
_ELEMENTS = {"TAVG": "temp", "PRCP": "precip"}


def station_cache_path(station_id: str) -> Path:
    """Path to the local parquet cache for a GHCN-Daily station."""
    return DATA_DIR / f"ghcn_{station_id}.parquet"


def parse_ghcn_csv(raw: bytes) -> pd.DataFrame:
    """Parse raw (gzipped or plain) GHCN-Daily `by_station` CSV bytes into daily `temp` (°C) and `precip` (mm)."""
    text = gzip.decompress(raw).decode("utf-8") if raw[:2] == b"\x1f\x8b" else raw.decode("utf-8")
    empty = pd.DataFrame(columns=["temp", "precip"], index=pd.DatetimeIndex([], tz="UTC", name="time"), dtype=float)
    if not text.strip():
        return empty

    df = pd.read_csv(io.StringIO(text), header=None, names=_GHCN_COLUMNS, dtype={"date": str, "qflag": str})
    df = df[df["element"].isin(_ELEMENTS)]
    qflag = df["qflag"].fillna("").str.strip()
    df = df[qflag == ""].copy()
    if df.empty:
        return empty

    df["value"] = pd.to_numeric(df["value"], errors="coerce") / 10.0
    df["time"] = pd.to_datetime(df["date"], format="%Y%m%d", utc=True, errors="coerce")
    df = df.dropna(subset=["time", "value"])
    if df.empty:
        return empty

    df["col"] = df["element"].map(_ELEMENTS)
    wide = df.pivot_table(index="time", columns="col", values="value", aggfunc="last")
    for col in ("temp", "precip"):
        if col not in wide.columns:
            wide[col] = float("nan")
    wide = wide[["temp", "precip"]].astype(float).sort_index()
    wide.index.name = "time"
    return wide


def fetch_station(
    station_id: str,
    *,
    timeout: int = 30,
    max_retries: int = 4,
    backoff: float = 2.0,
    sleep: Callable[[float], None] | None = None,
) -> pd.DataFrame:
    """Download and parse `{station_id}.csv.gz` from NOAA GHCN-Daily with exponential backoff."""
    url = f"{GHCN_BASE_URL}/{station_id}.csv.gz"
    sleeper = sleep or time.sleep
    for attempt in range(max_retries + 1):
        try:
            resp = requests.get(url, timeout=timeout)
        except (requests.ConnectionError, requests.Timeout):
            if attempt == max_retries:
                raise
            sleeper(backoff * (2**attempt))
            continue
        if resp.status_code == 429 or resp.status_code >= 500:
            if attempt == max_retries:
                resp.raise_for_status()
            sleeper(backoff * (2**attempt))
            continue
        resp.raise_for_status()
        return parse_ghcn_csv(resp.content)
    raise RuntimeError("Unreachable")  # pragma: no cover


def load_station(station_id: str, *, force_refresh: bool = False) -> pd.DataFrame:
    """Load a GHCN-Daily station from local parquet cache, fetching from NOAA if missing or refreshed."""
    path = station_cache_path(station_id)
    if path.exists() and not force_refresh:
        return pd.read_parquet(path)
    df = fetch_station(station_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.parquet")
    df.to_parquet(tmp)
    os.replace(tmp, path)
    return df


def compare_era5_station(
    era5: pd.DataFrame,
    station: pd.DataFrame,
    *,
    city: str | None = None,
    holdout_start: str | None = None,
) -> tuple[dict[str, float | str], pd.DataFrame]:
    """Compare daily ERA5 `temp` against GHCN-Daily station `TAVG` (`bias = mean(era5 - station)`)."""
    e_temp = era5["temp"].dropna()
    s_temp = station["temp"].dropna()
    if holdout_start is not None:
        cutoff = pd.Timestamp(holdout_start, tz="UTC")
        e_temp = e_temp[e_temp.index < cutoff]
        s_temp = s_temp[s_temp.index < cutoff]

    aligned = pd.DataFrame({"era5": e_temp, "station": s_temp}).dropna()
    if aligned.empty:
        raise ValueError("No overlapping non-NaN temperature dates between ERA5 and station.")

    metrics = regression_metrics(aligned["station"], aligned["era5"])
    overall: dict[str, float | str] = {
        "n": len(aligned),
        **metrics,
        "corr": float(aligned["era5"].corr(aligned["station"])),
        "start": aligned.index.min().strftime("%Y-%m-%d"),
        "end": aligned.index.max().strftime("%Y-%m-%d"),
    }

    if city is None:
        return overall, pd.DataFrame(columns=["n", "mae", "rmse", "bias"])

    seasons = season_labels(aligned.index, city=city)
    rows = []
    for season in ("dry", "rainy"):
        sub = aligned[seasons == season]
        if sub.empty:
            continue
        m = regression_metrics(sub["station"], sub["era5"])
        rows.append({"season": season, "n": len(sub), "mae": m["mae"], "rmse": m["rmse"], "bias": m["bias"]})
    seasonal = pd.DataFrame(rows).set_index("season") if rows else pd.DataFrame(columns=["n", "mae", "rmse", "bias"])
    return overall, seasonal


def rank_temperature_scores(
    preds: pd.DataFrame,
    sources: list[str],
    *,
    reference: str = "nwp_mean",
) -> pd.DataFrame:
    """Score temperature predictions and rank sources by `crps_skill` against `reference` (1 = best)."""
    scored = score(preds, sources, reference=reference)[["n", "mae", "crps", "crps_skill"]].rename(
        columns={"n": "n_temp"}
    )
    scored = scored[scored["n_temp"] > 0].copy()
    if scored.empty:
        scored["rank"] = pd.Series(dtype=int)
        return scored
    scored["rank"] = scored["crps_skill"].rank(method="min", ascending=False).astype(int)
    return scored.sort_values(["rank", "crps"], ascending=[True, True], na_position="last")


def rescore_blend_against_station(
    preds: pd.DataFrame,
    station: pd.DataFrame,
    sources: list[str],
    *,
    reference: str = "nwp_mean",
) -> pd.DataFrame:
    """Re-score walk-forward blend temperature predictions using station `temp` as ground truth."""
    s_temp = station["temp"].dropna()
    common = preds.index.intersection(s_temp.index)
    if common.empty:
        raise ValueError("No overlapping dates between blend predictions and station observations.")

    aligned = preds.loc[common].copy()
    aligned["obs_temp"] = s_temp.loc[common].to_numpy()
    return rank_temperature_scores(aligned, sources, reference=reference)


def compare_rankings(era5_scores: pd.DataFrame, station_scores: pd.DataFrame) -> pd.DataFrame:
    """Compare temperature source rankings when scored against ERA5 vs GHCN-Daily station observations."""
    e = era5_scores[["mae", "crps", "crps_skill", "rank"]].rename(
        columns={"mae": "mae_era5", "crps": "crps_era5", "crps_skill": "crps_skill_era5", "rank": "rank_era5"}
    )
    s = station_scores[["mae", "crps", "crps_skill", "rank"]].rename(
        columns={
            "mae": "mae_station",
            "crps": "crps_station",
            "crps_skill": "crps_skill_station",
            "rank": "rank_station",
        }
    )
    joined = e.join(s, how="inner")
    joined["rank_diff"] = joined["rank_station"] - joined["rank_era5"]
    return joined.sort_values("rank_station")


def main() -> None:  # pragma: no cover - thin CLI wrapper
    parser = argparse.ArgumentParser(description="Verify ERA5 against NOAA GHCN-Daily stations.")
    parser.add_argument(
        "--with-blend", action="store_true", help="Also re-score blend temperature rankings (horizon=1)."
    )
    args = parser.parse_args()

    cfg = load_config()
    cutoff = str(cfg.get("holdout_start", "2025-01-01"))
    print(f"ERA5 vs GHCN-Daily (Design < {cutoff}):")
    for city, info in CITY_STATIONS.items():
        era5 = data_mod.load_weather(city, cfg, timeframe="1d", update=False)
        station = load_station(info["id"])
        overall, seasonal = compare_era5_station(era5, station, city=city, holdout_start=cutoff)
        print(
            f"- {city} ({info['id']}): n={overall['n']}, {overall['start']}..{overall['end']}, "
            f"MAE={overall['mae']:.3f}, RMSE={overall['rmse']:.3f}, "
            f"Bias={overall['bias']:+.3f}, r={overall['corr']:.4f}"
        )
        print(seasonal.to_string())

        if args.with_blend:
            design_end, _ = blend_design_end(cfg)
            nwp = {
                m: load_nwp_runs(city, m, cfg)
                for m in NWP_MODELS
                if data_mod.DATA_DIR.joinpath(f"nwp_{city}_{m}.parquet").exists()
            }
            if nwp:
                era5_design = era5[era5.index < design_end]
                table = source_table(era5_design, nwp, horizon=1)
                models = list(nwp)
                preds = walk_forward_blend(
                    table,
                    era5_design,
                    models,
                    horizon=1,
                    rain_threshold_mm=float(cfg.get("rain_threshold_mm", 1.0)),
                )
                sources = [*models, "nwp_mean", "blend", "persistence", "climatology"]
                common = preds.index.intersection(station["temp"].dropna().index)
                era5_sc = rank_temperature_scores(preds.loc[common], sources)
                st_sc = rescore_blend_against_station(preds, station, sources)
                print(f"  Blend ranking comparison ({city}, h=1, n={len(common)}):")
                print(compare_rankings(era5_sc, st_sc).to_string())


if __name__ == "__main__":
    main()
