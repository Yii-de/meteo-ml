"""Streamlit dashboard skeleton (owned by Member 5). Run: streamlit run app.py"""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from meteo.data import load_weather
from meteo.models import MODEL_NAMES
from meteo.pipeline import load_config, run_all

st.set_page_config(page_title="Meteo ML", layout="wide")
cfg = load_config()

st.sidebar.header("Forecast Settings")
city = st.sidebar.selectbox("City", list(cfg["cities"].keys()), format_func=lambda k: cfg["cities"][k]["name"])
tf = st.sidebar.selectbox("Timeframe", cfg["timeframes"])
task = st.sidebar.selectbox("Task", cfg["tasks"])
horizon = st.sidebar.number_input("Horizon (bars)", min_value=1, max_value=168, value=int(cfg["horizons"][tf]))

st.title(f"Weather Forecast · {cfg['cities'][city]['name']} ({tf}, {task})")
st.caption("Phase 1 dashboard skeleton — Member 5 will add seasonal breakdown, calibration, and Design vs Holdout.")

if st.button("Load & Run Walk-Forward"):
    with st.spinner("Loading Open-Meteo data & running walk-forward..."):
        _ = load_weather(city, cfg, timeframe=tf)
        summary, exps = run_all(city, tf, task, cfg, horizon=int(horizon), models=MODEL_NAMES[task][:3])

    st.subheader("Model Comparison")
    st.dataframe(summary.style.format("{:.4f}", na_rep="–"), width="stretch")

    chosen = st.selectbox("Inspect model predictions", list(exps.keys()))
    preds = exps[chosen].wf.predictions
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=preds.index, y=preds["y_true"], name="Actual"))
    y_col = "proba" if task == "rain" else "y_pred"
    fig.add_trace(go.Scatter(x=preds.index, y=preds[y_col], name=f"Predicted ({chosen})"))
    st.plotly_chart(fig, width="stretch")
