from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from meteo.analysis import (
    CITY_REGION,
    brier_decomposition,
    error_by_month,
    error_by_season,
    expected_calibration_error,
    reliability_bins,
)
from meteo.dashboard import default_model, fold_metrics
from meteo.data import load_weather
from meteo.decision import cost_loss_curve
from meteo.pipeline import BASELINES, holdout_start, load_config, period_summary, run_all, slice_period

st.set_page_config(
    page_title="meteo-ml Dashboard",
    page_icon="🌦️",
    layout="wide",
)

MONTH_NAMES = {
    1: "Tháng 1",
    2: "Tháng 2",
    3: "Tháng 3",
    4: "Tháng 4",
    5: "Tháng 5",
    6: "Tháng 6",
    7: "Tháng 7",
    8: "Tháng 8",
    9: "Tháng 9",
    10: "Tháng 10",
    11: "Tháng 11",
    12: "Tháng 12",
}


@st.cache_data(show_spinner=False)
def get_config() -> dict:
    return load_config()


@st.cache_data(show_spinner="Đang tải dữ liệu thời tiết...")
def get_weather_data(city: str, timeframe: str, include_holdout: bool) -> pd.DataFrame:
    cfg = get_config()
    weather = load_weather(city, cfg, timeframe=timeframe)
    if not include_holdout:
        weather = slice_period(weather, end=holdout_start(cfg))
    return weather


@st.cache_data(show_spinner="Đang chạy walk-forward cho các mô hình...")
def get_walk_forward_results(
    city: str,
    timeframe: str,
    task: str,
    include_holdout: bool,
) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame, dict[str, dict[str, object]]]:
    cfg = get_config()
    design_summary, exps = run_all(city, timeframe, task, cfg, include_holdout=include_holdout)
    holdout_summary = period_summary(exps, task, cfg, start=holdout_start(cfg)) if include_holdout else None
    folds_df = fold_metrics(exps, task)
    payloads: dict[str, dict[str, object]] = {
        name: {
            "predictions": exp.wf.predictions,
            "folds": exp.wf.folds,
            "importance": exp.wf.importance,
            "metrics": exp.metrics,
        }
        for name, exp in exps.items()
    }
    return design_summary, holdout_summary, folds_df, payloads


def _fmt_metric(value: float | None, decimals: int = 3, suffix: str = "") -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"{value:.{decimals}f}{suffix}"


def _fmt_skill(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    return f"{value:+.1%}"


def _render_kpi_cards(design_summary: pd.DataFrame, task: str, best_model: str) -> None:
    row = design_summary.loc[best_model]
    cols = st.columns(4)
    if task == "temp":
        cols[0].metric("Mô hình tốt nhất (Design)", best_model)
        cols[1].metric("MAE (°C)", _fmt_metric(row.get("mae"), 3, " °C"))
        cols[2].metric("Skill vs Climatology", _fmt_skill(row.get("skill_vs_clim")))
        cols[3].metric("Skill vs Persistence", _fmt_skill(row.get("skill_vs_pers")))
    else:
        cols[0].metric("Mô hình tốt nhất (Design)", best_model)
        cols[1].metric("Brier Score", _fmt_metric(row.get("brier"), 4))
        cols[2].metric("Skill vs Climatology", _fmt_skill(row.get("skill_vs_clim")))
        cols[3].metric("Skill vs Persistence", _fmt_skill(row.get("skill_vs_pers")))


def _render_actual_vs_predicted(preds: pd.DataFrame, task: str, model_name: str) -> None:
    st.subheader(f"Actual vs Predicted — `{model_name}`")
    max_points = len(preds)
    default_window = min(240, max_points)
    n_points = st.slider(
        "Số điểm gần nhất hiển thị",
        min_value=min(30, max_points),
        max_value=max_points,
        value=default_window,
        step=max(1, min(30, max_points // 10)),
    )
    view = preds.tail(n_points)

    fig, ax = plt.subplots(figsize=(11, 3.8))
    if task == "temp":
        ax.plot(view.index, view["y_true"], label="Thực tế (y_true)", linewidth=1.6, color="#1f77b4")
        ax.plot(view.index, view["y_pred"], label=f"Dự báo ({model_name})", linewidth=1.4, color="#ff7f0e")
        ax.set_ylabel("Nhiệt độ (°C)")
    else:
        ax.plot(view.index, view["proba"], label="Xác suất mưa dự báo (proba)", linewidth=1.4, color="#1f77b4")
        rain_days = view[view["y_true"] == 1]
        ax.scatter(rain_days.index, rain_days["y_true"], label="Ngày mưa thực tế (y_true=1)", color="#d62728", s=22)
        ax.set_ylabel("Xác suất / Nhãn mưa")
        ax.set_ylim(-0.05, 1.08)

    ax.set_xlabel("Thời gian (UTC)")
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def _render_fold_charts(folds_df: pd.DataFrame, task: str) -> None:
    st.subheader("Hiệu năng theo từng Fold (Walk-Forward)")
    err_label = "MAE (°C)" if task == "temp" else "Brier Score"
    col1, col2 = st.columns(2)

    with col1:
        pivot_err = folds_df.pivot(index="fold", columns="model", values="error")
        fig, ax = plt.subplots(figsize=(6, 3.6))
        for col in pivot_err.columns:
            ax.plot(pivot_err.index, pivot_err[col], marker="o", markersize=3.5, label=col)
        ax.set_title(f"{err_label} theo Fold (thấp hơn là tốt hơn)")
        ax.set_xlabel("Fold")
        ax.set_ylabel(err_label)
        ax.grid(alpha=0.25)
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        non_clim = folds_df[folds_df["model"] != "climatology"]
        pivot_skill = non_clim.pivot(index="fold", columns="model", values="skill_vs_clim")
        fig, ax = plt.subplots(figsize=(6, 3.6))
        for col in pivot_skill.columns:
            ax.plot(pivot_skill.index, pivot_skill[col], marker="o", markersize=3.5, label=col)
        ax.axhline(0.0, color="gray", linestyle="--", linewidth=1.0)
        ax.set_title("Skill Score so với Climatology theo Fold (cao hơn là tốt hơn)")
        ax.set_xlabel("Fold")
        ax.set_ylabel("Skill vs Climatology")
        ax.grid(alpha=0.25)
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


def _render_feature_importance(importance: pd.Series | None, model_name: str) -> None:
    st.subheader(f"Top 15 Feature Importance — `{model_name}`")
    if importance is None or importance.empty:
        st.info(f"Mô hình `{model_name}` là baseline hoặc không hỗ trợ trích xuất Feature Importance.")
        return
    top15 = importance.head(15).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.barh(top15.index, top15.values, color="#2ca02c")
    ax.set_xlabel("Độ quan trọng trung bình qua các fold")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def _render_rain_diagnostics(
    payloads: dict[str, dict[str, object]],
    cutoff: pd.Timestamp,
    cfg: dict,
) -> None:
    st.subheader("Biểu đồ chuyên sâu cho bài toán Mưa (Design Period)")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Reliability Diagram (Calibration Curve)**")
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, label="Hoàn hảo (y = x)")

        brier_rows = []
        for name, data in payloads.items():
            design_preds = slice_period(data["predictions"], end=cutoff)
            if design_preds.empty:
                continue
            bins = reliability_bins(design_preds, n_bins=10, holdout_start=cutoff)
            filled = bins[bins["n"] > 0]
            ece = expected_calibration_error(bins)
            decomp = brier_decomposition(design_preds, n_bins=10, holdout_start=cutoff)
            brier_rows.append(
                {
                    "model": name,
                    "brier": decomp["brier"],
                    "reliability": decomp["reliability"],
                    "resolution": decomp["resolution"],
                    "uncertainty": decomp["uncertainty"],
                    "ece": ece,
                }
            )
            ax.plot(
                filled["mean_proba"],
                filled["observed_freq"],
                marker="o",
                linewidth=1.5,
                label=f"{name} (ECE={ece:.3f})",
            )

        ax.set_xlabel("Xác suất mưa dự báo trung bình")
        ax.set_ylabel("Tần suất mưa thực tế")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        if brier_rows:
            st.dataframe(pd.DataFrame(brier_rows).set_index("model").round(4), use_container_width=True)

    with col2:
        st.markdown("**Cost-Loss Economic Value Curve**")
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ratios = [round(0.05 * i, 2) for i in range(1, 20)]
        for name, data in payloads.items():
            design_preds = slice_period(data["predictions"], end=cutoff)
            if design_preds.empty:
                continue
            curve = cost_loss_curve(design_preds["y_true"], design_preds["proba"], ratios=ratios)
            ax.plot(curve["cost_loss_ratio"], curve["economic_value"], linewidth=1.6, label=name)

        ax.axhline(0.0, color="gray", linestyle="--", linewidth=1.0)
        for ref_ratio in cfg.get("cost_loss_ratios", []):
            ax.axvline(float(ref_ratio), color="lightgray", linestyle=":", linewidth=1.0)
        ax.set_xlabel("Tỷ lệ Cost / Loss (C/L)")
        ax.set_ylabel("Richardson Economic Value")
        ax.set_ylim(-0.2, 1.0)
        ax.grid(alpha=0.25)
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


def _render_seasonal_analysis(
    design_preds: pd.DataFrame,
    task: str,
    city: str,
    model_name: str,
    cutoff: pd.Timestamp,
) -> None:
    st.subheader(f"Phân tích lỗi theo Tháng & Mùa (Design Period) — `{model_name}`")
    if design_preds.empty:
        st.warning("Không có dữ liệu giai đoạn Design để phân tích theo tháng/mùa.")
        return

    monthly = error_by_month(design_preds, task, holdout_start=cutoff)
    seasonal = error_by_season(design_preds, task, city=city, holdout_start=cutoff)
    primary_col = "mae" if task == "temp" else "brier"
    primary_label = "MAE (°C)" if task == "temp" else "Brier Score"

    col1, col2 = st.columns([1.4, 1.0])
    with col1:
        fig, ax = plt.subplots(figsize=(7, 3.6))
        labels = [MONTH_NAMES.get(int(m), str(m)) for m in monthly.index]
        ax.bar(labels, monthly[primary_col], color="#4c78a8")
        ax.set_title(f"{primary_label} theo từng tháng")
        ax.set_ylabel(primary_label)
        ax.tick_params(axis="x", rotation=35)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.dataframe(monthly.round(4), use_container_width=True)

    with col2:
        region = CITY_REGION.get(city, "unknown")
        st.markdown(f"**So sánh Mùa mưa vs Mùa khô** (Vùng khí hậu: `{region}`)")
        fig, ax = plt.subplots(figsize=(5, 3.6))
        ax.bar(seasonal.index.astype(str), seasonal[primary_col], color=["#e45756", "#72b7b2"])
        ax.set_title(f"{primary_label} theo mùa")
        ax.set_ylabel(primary_label)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.dataframe(seasonal.round(4), use_container_width=True)


def _render_design_vs_holdout(
    design_summary: pd.DataFrame,
    holdout_summary: pd.DataFrame | None,
    task: str,
    include_holdout: bool,
) -> None:
    st.subheader("Bảng so sánh Design vs Holdout")
    if not include_holdout or holdout_summary is None or holdout_summary.empty:
        st.info("Bật tùy chọn **Bao gồm giai đoạn Holdout** ở thanh bên trái để xem bảng so sánh Design vs Holdout.")
        return

    cols = (
        ["mae", "rmse", "skill_vs_clim", "skill_vs_pers"]
        if task == "temp"
        else [
            "brier",
            "pr_auc",
            "csi",
            "skill_vs_clim",
            "skill_vs_pers",
        ]
    )
    avail_cols = [c for c in cols if c in design_summary.columns and c in holdout_summary.columns]
    left = design_summary[avail_cols].add_prefix("Design_")
    right = holdout_summary[avail_cols].add_prefix("Holdout_")
    combined = left.join(right, how="inner")
    primary = "mae" if task == "temp" else "brier"
    if primary in avail_cols:
        combined[f"Delta_{primary} (Holdout-Design)"] = combined[f"Holdout_{primary}"] - combined[f"Design_{primary}"]
    st.dataframe(combined.round(4), use_container_width=True)


def main() -> None:
    cfg = get_config()
    cities = cfg["cities"]
    timeframes = cfg["timeframes"]
    tasks = cfg["tasks"]

    st.title("meteo-ml — Forecast Verification Dashboard")
    st.caption("Đánh giá mô hình dự báo thời tiết Việt Nam theo chuẩn Walk-Forward có khoảng đệm (embargo).")

    with st.sidebar:
        st.header("Cấu hình thí nghiệm")
        city = st.selectbox(
            "Thành phố",
            options=list(cities.keys()),
            format_func=lambda k: f"{cities[k]['name']} ({k})",
        )
        timeframe = st.selectbox("Khung thời gian", options=timeframes)
        task = st.selectbox(
            "Bài toán",
            options=tasks,
            format_func=lambda t: "Nhiệt độ (temp)" if t == "temp" else "Xác suất mưa (rain)",
        )
        include_holdout = st.checkbox(
            f"Bao gồm giai đoạn Holdout (>= {cfg['holdout_start']})",
            value=False,
        )
        if include_holdout:
            st.warning("Chế độ Holdout đang bật — chỉ dùng cho đánh giá cuối cùng, không dùng để chọn mô hình.")

    weather = get_weather_data(city, timeframe, include_holdout)
    design_summary, holdout_summary, folds_df, payloads = get_walk_forward_results(
        city, timeframe, task, include_holdout
    )

    if design_summary.empty:
        st.error("Không đủ dữ liệu để chạy walk-forward cho cấu hình đã chọn.")
        return

    best_model = default_model(design_summary, task)
    model_options = list(design_summary.index)
    default_idx = model_options.index(best_model) if best_model in model_options else 0
    selected_model = st.sidebar.selectbox("Mô hình chi tiết", options=model_options, index=default_idx)

    st.markdown(
        f"**Thành phố:** `{cities[city]['name']}` · **Timeframe:** `{timeframe}` · "
        f"**Task:** `{task}` · **Số dòng dữ liệu:** `{len(weather):,}`"
    )

    _render_kpi_cards(design_summary, task, best_model)

    st.subheader("Bảng tổng hợp tất cả mô hình (Design Period)")
    st.dataframe(design_summary.round(4), use_container_width=True)

    selected_payload = payloads[selected_model]
    selected_preds: pd.DataFrame = selected_payload["predictions"]
    cutoff = holdout_start(cfg)
    design_preds = slice_period(selected_preds, end=cutoff)

    _render_actual_vs_predicted(selected_preds, task, selected_model)
    _render_fold_charts(folds_df, task)

    imp_model = selected_model
    if imp_model in BASELINES and best_model not in BASELINES:
        imp_model = best_model
    _render_feature_importance(payloads[imp_model]["importance"], imp_model)

    if task == "rain":
        _render_rain_diagnostics(payloads, cutoff, cfg)

    _render_seasonal_analysis(design_preds, task, city, selected_model, cutoff)
    _render_design_vs_holdout(design_summary, holdout_summary, task, include_holdout)


if __name__ == "__main__":
    main()
