"""Model verification page: walk-forward evaluation of every model (owned by Member 5). Opened from app.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from meteo.models import MODEL_NAMES
from meteo.pipeline import BASELINES, load_config, run_all
from meteo.ui import location_picker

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


TF_LABELS = {"1d": ("Daily", "day"), "1h": ("Hourly", "hour")}
TASK_LABELS = {"temp": "Temperature", "rain": "Rain probability"}

# Fixed colors so a model looks the same in every chart; baselines are grey and dashed.
MODEL_COLORS = {"persistence": "#9aa0a6", "climatology": "#5f6368", "linear": "#1f77b4", "lightgbm": "#ff7f0e"}
BASELINE_DASH = {"persistence": "dash", "climatology": "dot", "linear": "solid", "lightgbm": "solid"}

# Short Vietnamese explanations shown as tooltips (KPI cards, table headers) and in the glossary.
GLOSSARY = {
    "n": "Số mẫu dự báo ngoài mẫu (out-of-sample) được chấm điểm.",
    "MAE": "Sai số tuyệt đối trung bình: trung bình mỗi lần dự báo lệch bao nhiêu °C. Càng nhỏ càng tốt.",
    "RMSE": "Căn của sai số bình phương trung bình: giống MAE nhưng phạt nặng các lần lệch lớn. Càng nhỏ càng tốt.",
    "Bias": "Độ lệch hệ thống: dương là dự báo cao hơn thực tế, âm là thấp hơn. Càng gần 0 càng tốt.",
    "Brier": "Sai số bình phương của xác suất mưa (0 = hoàn hảo). Đo cả độ đúng lẫn độ tin cậy. Càng nhỏ càng tốt.",
    "Log loss": "Phạt nặng khi tự tin sai (ví dụ báo 95% mưa mà trời nắng). Càng nhỏ càng tốt.",
    "ROC-AUC": "Khả năng xếp ngày mưa có xác suất cao hơn ngày khô (0.5 = đoán mò, 1 = hoàn hảo).",
    "PR-AUC": "Giống ROC-AUC nhưng tập trung vào các ngày mưa; hữu ích khi mưa hiếm. Càng lớn càng tốt.",
    "CSI": "Chỉ số thành công: số lần báo mưa đúng / (đúng + báo nhầm + bỏ sót). Càng lớn càng tốt.",
    "Accuracy": "Tỷ lệ dự báo mưa/không mưa đúng. Dễ bị đánh lừa khi mưa hiếm.",
    "Skill vs Clim": "Mức cải thiện so với Climatology (trung bình nhiều năm cùng ngày). "
    "> 0 là tốt hơn, 1 là hoàn hảo, < 0 là tệ hơn.",
    "Skill vs Pers": 'Mức cải thiện so với Persistence ("mai giống hôm nay"). > 0 là tốt hơn, < 0 là tệ hơn.',
    "Climatology": "Baseline: dự báo bằng giá trị trung bình nhiều năm của cùng ngày (và giờ) trong năm.",
    "Persistence": "Baseline: dự báo rằng thời tiết sắp tới giống hệt hiện tại.",
    "Walk-forward": "Huấn luyện trên quá khứ rồi dự báo 3 tháng kế tiếp, lặp lại theo thời gian: mô phỏng dùng thật.",
}

# Summary columns shown in the comparison table: column -> (header, format, best is "min", "max" or "abs").
# `skill_score` / `brier_skill_score` are left out because they equal `skill_vs_clim`.
TABLE_COLUMNS = {
    "n": ("n", "{:,.0f}", None),
    "mae": ("MAE", "{:.3f}", "min"),
    "rmse": ("RMSE", "{:.3f}", "min"),
    "bias": ("Bias", "{:+.3f}", "abs"),
    "brier": ("Brier", "{:.4f}", "min"),
    "log_loss": ("Log loss", "{:.4f}", "min"),
    "roc_auc": ("ROC-AUC", "{:.3f}", "max"),
    "pr_auc": ("PR-AUC", "{:.3f}", "max"),
    "csi": ("CSI", "{:.3f}", "max"),
    "accuracy": ("Accuracy", "{:.3f}", "max"),
    "skill_vs_clim": ("Skill vs Clim", "{:+.3f}", "max"),
    "skill_vs_pers": ("Skill vs Pers", "{:+.3f}", "max"),
}


def comparison_table(summary: pd.DataFrame):
    """Readable, formatted summary with the best value of each metric in bold."""
    cols = [c for c in TABLE_COLUMNS if c in summary and summary[c].notna().any()]
    table = summary[cols].rename(columns={c: TABLE_COLUMNS[c][0] for c in cols})
    styler = table.style.format({TABLE_COLUMNS[c][0]: TABLE_COLUMNS[c][1] for c in cols}, na_rep="–")
    for c in cols:
        rule, header = TABLE_COLUMNS[c][2], TABLE_COLUMNS[c][0]
        if rule is None:
            continue
        values = table[header].abs() if rule == "abs" else table[header]
        best = values.max() if rule == "max" else values.min()
        styler = styler.apply(
            lambda col, v=values, b=best: ["font-weight: bold" if x == b else "" for x in v], subset=[header]
        )
    return styler


def default_model(summary, task: str) -> str:
    """Best non-baseline model by the first KPI (MAE for temp, Brier for rain); falls back to the first row."""
    col = KPIS[task][0][0]
    candidates = summary.drop(index=[b for b in BASELINES if b in summary.index])
    if candidates.empty or col not in candidates:
        return summary.index[0]
    return candidates[col].idxmin()


def kpi_help(key: str) -> str | None:
    return GLOSSARY.get(TABLE_COLUMNS[key][0]) if key in TABLE_COLUMNS else None


def kpi_cards(summary, model: str, task: str) -> None:
    """One st.metric per KPI; the delta compares `model` with the best baseline on that KPI."""
    row = summary.loc[model]
    bases = summary.loc[[b for b in BASELINES if b in summary.index and b != model]]
    for col, (key, label, fmt, lower_better) in zip(st.columns(len(KPIS[task])), KPIS[task], strict=True):
        value = row.get(key)
        if value is None or value != value:  # missing or NaN (e.g. a baseline's skill against itself)
            col.metric(label, "–", help=kpi_help(key))
            continue
        delta = None
        if not key.startswith("skill") and key in bases and bases[key].notna().any():
            best = bases[key].min() if lower_better else bases[key].max()
            delta = fmt.format(value - best) + " vs best baseline"
        col.metric(
            label, fmt.format(value), delta, delta_color="inverse" if lower_better else "normal", help=kpi_help(key)
        )


def fold_metrics(exps: dict, task: str) -> pd.DataFrame:
    """Per-fold error (MAE for temp, Brier for rain) and MSE/Brier skill vs Climatology for every model.

    All models share the same walk-forward splits, so fold `k` covers the same test window for each of them.
    """
    clim = exps["climatology"].wf.predictions if "climatology" in exps else None
    rows = []
    for name, exp in exps.items():
        p = exp.wf.predictions
        fc = p["proba"] if task == "rain" else p["y_pred"]
        sq = (fc - p["y_true"]) ** 2
        if clim is not None and name != "climatology":
            clim_fc = (clim["proba"] if task == "rain" else clim["y_pred"]).reindex(p.index)
            clim_sq = (clim_fc - p["y_true"]) ** 2
        else:
            clim_sq = pd.Series(np.nan, index=p.index)
        for fold, idx in p.groupby("fold").groups.items():
            err = sq.loc[idx].mean() if task == "rain" else (fc.loc[idx] - p.loc[idx, "y_true"]).abs().mean()
            base = clim_sq.loc[idx].mean()
            skill = 1.0 - sq.loc[idx].mean() / base if base > 0 else np.nan
            rows.append(
                {"model": name, "fold": int(fold), "test_start": idx.min(), "error": err, "skill_vs_clim": skill}
            )
    return pd.DataFrame(rows)


def actual_vs_predicted(preds: pd.DataFrame, task: str, model: str) -> go.Figure:
    fig = go.Figure()
    if task == "rain":
        fig.add_trace(
            go.Scatter(
                x=preds.index,
                y=preds["proba"],
                name=f"P(rain) ({model})",
                line={"width": 1, "color": MODEL_COLORS.get(model)},
            )
        )
        rainy = preds[preds["y_true"] == 1]
        fig.add_trace(go.Scatter(x=rainy.index, y=np.ones(len(rainy)), mode="markers", name="Observed rain"))
        if "threshold" in preds:
            fig.add_trace(go.Scatter(x=preds.index, y=preds["threshold"], name="Threshold", line={"dash": "dot"}))
        fig.update_yaxes(title="Probability", range=[-0.02, 1.05])
    else:
        fig.add_trace(go.Scatter(x=preds.index, y=preds["y_true"], name="Actual", line={"width": 1}))
        fig.add_trace(
            go.Scatter(
                x=preds.index,
                y=preds["y_pred"],
                name=f"Predicted ({model})",
                line={"width": 1, "color": MODEL_COLORS.get(model)},
            )
        )
        fig.update_yaxes(title="Temperature (°C)")
    # Open on the last ~year of daily bars (~2 months of hourly bars); the range slider reaches the rest.
    span = pd.Timedelta(days=365) if len(preds) < 5000 else pd.Timedelta(days=60)
    end = preds.index.max()
    fig.update_xaxes(range=[max(preds.index.min(), end - span), end], rangeslider={"visible": True, "thickness": 0.08})
    fig.update_layout(height=460, margin={"t": 30}, legend={"orientation": "h"})
    return fig


def per_model_line(df: pd.DataFrame, y: str, y_title: str) -> go.Figure:
    fig = px.line(
        df,
        x="test_start",
        y=y,
        color="model",
        line_dash="model",
        markers=True,
        color_discrete_map=MODEL_COLORS,
        line_dash_map=BASELINE_DASH,
    )
    fig.update_layout(height=360, margin={"t": 30}, xaxis_title="Fold test start", yaxis_title=y_title)
    return fig


@st.cache_data(show_spinner=False)
def cached_run_all(city: str, tf: str, task: str, cfg: dict, horizon: int, models: tuple[str, ...]):
    """Walk-forward results for one selection, cached so reruns (widget changes) do not refit models."""
    return run_all(city, tf, task, cfg, horizon=horizon, models=models)


cfg = load_config()

configured = set(cfg["cities"])
location, cfg, city = location_picker(cfg)
st.sidebar.header("⚙️ Thiết lập mô hình")
# Hourly history for a searched place is ~24x larger to download and fit, so it is offered for config cities only.
timeframes = cfg["timeframes"] if city in configured else ["1d"]
tf = st.sidebar.selectbox("Timeframe", timeframes, format_func=lambda k: TF_LABELS.get(k, (k,))[0])
task = st.sidebar.selectbox("Task", cfg["tasks"], format_func=lambda k: TASK_LABELS.get(k, k))
unit = TF_LABELS.get(tf, (tf, "bar"))[1]
horizon = int(
    st.sidebar.number_input(f"Horizon ({unit}s ahead)", min_value=1, max_value=168, value=int(cfg["horizons"][tf]))
)

st.title(f"{cfg['cities'][city]['name']} · {TASK_LABELS.get(task, task)}, +{horizon} {unit}{'s' * (horizon > 1)} ahead")
st.caption(f"Design period only (< {cfg['holdout_start']}): the holdout is never shown here.")

# Remember every selection already run: later widget changes (picking a model, or going back to an earlier
# city/task) show its cached results at once, and only a new selection waits for the button.
selection = (city, tf, task, horizon, tuple(MODEL_NAMES[task]))
ran = st.session_state.setdefault("ran", set())
if st.sidebar.button("Load & Run Walk-Forward", type="primary"):
    ran.add(selection)

if selection not in ran:
    st.info("Pick a city, timeframe and task, then press **Load & Run Walk-Forward**.")
    st.stop()

with st.spinner("Loading Open-Meteo data & running walk-forward..."):
    summary, exps = cached_run_all(city, tf, task, cfg, horizon, selection[-1])

models = list(exps.keys())
chosen = st.selectbox("Inspect model predictions", models, index=models.index(default_model(summary, task)))
kpi_cards(summary, chosen, task)
wf = exps[chosen].wf
info = (
    f"{len(wf.folds)} walk-forward folds · {len(wf.predictions):,} out-of-sample predictions · "
    f"{wf.predictions.index.min():%Y-%m-%d} → {wf.predictions.index.max():%Y-%m-%d}"
)
if "threshold" in wf.folds:
    thr = wf.folds["threshold"]
    info += (
        f" · rain threshold {thr.iloc[0]:.2f}"
        if thr.nunique() == 1
        else f" · rain threshold {thr.min():.2f}–{thr.max():.2f}"
    )
st.caption(info)

st.subheader("Model Comparison")
st.dataframe(
    comparison_table(summary),
    width="stretch",
    column_config={
        header: st.column_config.Column(help=GLOSSARY.get(header)) for header, _, _ in TABLE_COLUMNS.values()
    },
)
if task == "rain" and "rain_rate" in summary:
    st.caption(f"Rain rate in the scored period: {summary['rain_rate'].iloc[0]:.1%} of test bars.")

with st.expander("Giải thích thuật ngữ"):
    st.markdown("\n".join(f"- **{term}**: {text}" for term, text in GLOSSARY.items()))

tab_series, tab_folds, tab_imp = st.tabs(["Actual vs Predicted", "Per-fold metrics", "Feature importance"])

with tab_series:
    st.plotly_chart(actual_vs_predicted(exps[chosen].wf.predictions, task, chosen), width="stretch")

with tab_folds:
    folds = fold_metrics(exps, task)
    err_label = "Brier" if task == "rain" else "MAE (°C)"
    st.plotly_chart(per_model_line(folds, "error", err_label), width="stretch")
    skill = folds.dropna(subset=["skill_vs_clim"])
    if not skill.empty:
        skill_label = "Brier Skill Score vs Climatology" if task == "rain" else "Skill Score vs Climatology"
        fig = per_model_line(skill, "skill_vs_clim", skill_label)
        fig.add_hline(y=0, line_dash="dot", line_color="grey", annotation_text="Climatology")
        st.plotly_chart(fig, width="stretch")

with tab_imp:
    importance = exps[chosen].wf.importance
    if importance is None:
        st.info(f"`{chosen}` has no feature importance (baselines read one column or a lookup table).")
    else:
        top = importance.head(15).iloc[::-1]
        fig = px.bar(x=top.values, y=top.index, orientation="h", labels={"x": "Mean normalized importance", "y": ""})
        fig.update_traces(marker_color=MODEL_COLORS.get(chosen))
        fig.update_layout(height=480, margin={"t": 30})
        st.caption("Gain for LightGBM, |coefficient| on standardized features for linear; averaged over folds.")
        st.plotly_chart(fig, width="stretch")
