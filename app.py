"""Streamlit dashboard (owned by Member 5). Run: streamlit run app.py"""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from meteo.models import MODEL_NAMES
from meteo.pipeline import load_config, run_all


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
selection = (city, tf, task, horizon, tuple(MODEL_NAMES[task][:3]))
if st.sidebar.button("Load & Run Walk-Forward", type="primary"):
    st.session_state["selection"] = selection

if st.session_state.get("selection") != selection:
    st.info("Pick a city, timeframe and task, then press **Load & Run Walk-Forward**.")
    st.stop()

with st.spinner("Loading Open-Meteo data & running walk-forward..."):
    summary, exps = cached_run_all(city, tf, task, cfg, horizon, selection[-1])

st.subheader("Model Comparison")
st.dataframe(summary.style.format("{:.4f}", na_rep="–"), width="stretch")

chosen = st.selectbox("Inspect model predictions", list(exps.keys()))
preds = exps[chosen].wf.predictions
fig = go.Figure()
fig.add_trace(go.Scatter(x=preds.index, y=preds["y_true"], name="Actual"))
y_col = "proba" if task == "rain" else "y_pred"
fig.add_trace(go.Scatter(x=preds.index, y=preds[y_col], name=f"Predicted ({chosen})"))
st.plotly_chart(fig, width="stretch")
