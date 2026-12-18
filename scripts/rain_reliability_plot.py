"""Reliability diagram of the blend's rain probability (issue #32), from `rain_calibration_experiment.py` outputs.

    python scripts/rain_reliability_plot.py --data <experiment folder> --out docs/assets/rain_reliability.png \
        [--calibrated platt@0.25]

Pools every city and lead of the Design period. Left: observed rain frequency in each forecast bin for the raw
multi-model mean `nwp_mean`, the blend and the calibrated blend (the diagonal is a perfectly reliable forecast).
Right: how many days fall in each bin.
Needs the `[notebook]` extra (matplotlib).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from meteo.analysis import reliability_bins  # noqa: E402


def pooled(data: Path) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(p) for p in sorted(data.glob("probs_*.parquet"))])


def bins_of(frame: pd.DataFrame, column: str, n_bins: int = 10) -> pd.DataFrame:
    sub = frame[["obs_rain", column]].dropna()
    preds = pd.DataFrame({"y_true": sub["obs_rain"], "y_pred": sub[column], "proba": sub[column]})
    return reliability_bins(preds, n_bins=n_bins)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", required=True, help="folder written by rain_calibration_experiment.py")
    parser.add_argument("--out", required=True, help="PNG to write")
    parser.add_argument("--calibrated", default="platt@0.25", help="config shown as the calibrated blend")
    args = parser.parse_args()
    frame = pooled(Path(args.data))
    base = frame[frame["config"] == "base"]
    cal = frame[frame["config"] == args.calibrated]
    series = [
        ("nwp_mean (raw multi-model share)", bins_of(base, "nwp_mean_rain"), "#999999", "s"),
        ("blend (logistic regression)", bins_of(base, "blend_rain"), "#d1495b", "o"),
        (f"blend + {args.calibrated}", bins_of(cal, "blend_rain"), "#2e86ab", "D"),
    ]
    fig, (ax, hist) = plt.subplots(1, 2, figsize=(10, 4.4), gridspec_kw={"width_ratios": [1.5, 1]})
    ax.plot([0, 1], [0, 1], color="black", lw=1, ls="--", label="perfectly reliable")
    width = 0.027
    for k, (name, bins, color, marker) in enumerate(series):
        ok = bins["n"] >= 20  # skip bins with too few days to read a frequency
        ax.plot(bins.loc[ok, "mean_proba"], bins.loc[ok, "observed_freq"], marker=marker, color=color, label=name)
        hist.bar((bins["lower"] + bins["upper"]) / 2 + (k - 1) * width, bins["n"], width=width, color=color, label=name)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Forecast rain probability", ylabel="Observed rain frequency")
    ax.set_title("Reliability (Design period, 4 cities x leads 1-5)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    hist.set(xlabel="Forecast rain probability", ylabel="Days", yscale="log", xlim=(0, 1))
    hist.set_title("Days per bin")
    hist.grid(alpha=0.3)
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    n = int(np.sum(series[1][1]["n"]))
    print(f"wrote {out} ({n} blend days)")


if __name__ == "__main__":
    main()
