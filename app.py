"""Streamlit dashboard (owned by Member 5). Run: streamlit run app.py"""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from meteo.models import MODEL_NAMES
from meteo.pipeline import BASELINES, load_config, run_all

# (column, label, format, lower_is_better) for the KPI cards of each task.
KPIS = {
    "temp": [
        ("mae", "MAE (°C)", "{:.3f}", True),
        ("rmse", "RMSE (°C)", "{:.3f}", True),
        ("skill_vs_clim", "Skill vs Climatology", "{:+.3f}", False),
        ("skill_vs_pers", "Skill vs Persistence", "{:+.3f}", False),
    ],
    "rain": [
        ("brier", "Brier", "{:.4f}", True),
        ("csi", "CSI", "{:.3f}", False),
        ("skill_vs_clim", "BSS vs Climatology", "{:+.3f}", False),
        ("skill_vs_pers", "BSS vs Persistence", "{:+.3f}", False),
    ],
}


def default_model(summary, task: str) -> str:
    """Best non-baseline model by the first KPI (MAE for temp, Brier for rain); falls back to the first row."""
    col = KPIS[task][0][0]
    candidates = summary.drop(index=[b for b in BASELINES if b in summary.index])
    if candidates.empty or col not in candidates:
        return summary.index[0]
    return candidates[col].idxmin()


def kpi_cards(summary, model: str, task: str) -> None:
    """One st.metric per KPI; the delta compares `model` with the best baseline on that KPI."""
    row = summary.loc[model]
    bases = summary.loc[[b for b in BASELINES if b in summary.index and b != model]]
    for col, (key, label, fmt, lower_better) in zip(st.columns(len(KPIS[task])), KPIS[task], strict=True):
        value = row.get(key)
        if value is None or value != value:  # missing or NaN (e.g. a baseline's skill against itself)
            col.metric(label, "–")
            continue
        delta = None
        if not key.startswith("skill") and key in bases and bases[key].notna().any():
            best = bases[key].min() if lower_better else bases[key].max()
            delta = fmt.format(value - best) + " vs best baseline"
        col.metric(label, fmt.format(value), delta, delta_color="inverse" if lower_better else "normal")


@st.cache_data(show_spinner=False)
def cached_run_all(city: str, tf: str, task: str, cfg: dict, horizon: int, models: tuple[str, ...]):
    """Walk-forward results for one selection, cached so reruns (widget changes) do not refit models."""
    return run_all(city, tf, task, cfg, horizon=horizon, models=models)


st.set_page_config(page_title="Meteo ML", layout="wide")
cfg = load_config()

st.sidebar.header("Forecast Settings")
city = st.sidebar.selectbox("City", list(cfg["cities"].keys()), format_func=lambda k: cfg["cities"][k]["name"])
tf = st.sidebar.selectbox("Timeframe", cfg["timeframes"])
task = st.sidebar.selectbox("Task", cfg["tasks"])
horizon = int(st.sidebar.number_input("Horizon (bars)", min_value=1, max_value=168, value=int(cfg["horizons"][tf])))

st.title(f"Weather Forecast · {cfg['cities'][city]['name']} ({tf}, {task})")
st.caption(f"Design period only (< {cfg['holdout_start']}): the holdout is never shown here.")

# Remember which selection was run, so later widget changes (e.g. picking a model) keep the results on screen.
selection = (city, tf, task, horizon, tuple(MODEL_NAMES[task]))
if st.sidebar.button("Load & Run Walk-Forward", type="primary"):
    st.session_state["selection"] = selection

if st.session_state.get("selection") != selection:
    st.info("Pick a city, timeframe and task, then press **Load & Run Walk-Forward**.")
    st.stop()

with st.spinner("Loading Open-Meteo data & running walk-forward..."):
    summary, exps = cached_run_all(city, tf, task, cfg, horizon, selection[-1])

models = list(exps.keys())
chosen = st.selectbox("Inspect model predictions", models, index=models.index(default_model(summary, task)))
kpi_cards(summary, chosen, task)

st.subheader("Model Comparison")
st.dataframe(summary.style.format("{:.4f}", na_rep="–"), width="stretch")

preds = exps[chosen].wf.predictions
fig = go.Figure()
fig.add_trace(go.Scatter(x=preds.index, y=preds["y_true"], name="Actual"))
y_col = "proba" if task == "rain" else "y_pred"
fig.add_trace(go.Scatter(x=preds.index, y=preds[y_col], name=f"Predicted ({chosen})"))
st.plotly_chart(fig, width="stretch")
