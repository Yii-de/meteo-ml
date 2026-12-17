// Model verification page: walk-forward results of every model on the Design period for the selected place.
import {
  api, baseLayout, css, currentPlace, esc, fmt, initSearch, legend, placeParams, plot, renderPlaceChips, series,
  setNavActive,
} from "./common.js";

const $ = (id) => document.getElementById(id);

// Color follows the model everywhere on the page (fixed categorical slots, validated as a set).
const SLOT = { lightgbm: 1, linear: 2, persistence: 3, climatology: 4 };
const NAME = { lightgbm: "LightGBM", linear: "Linear", persistence: "Persistence", climatology: "Climatology" };
const ABOUT = {
  persistence: "Baseline: thời tiết sắp tới giống hệt hiện tại (“mai giống hôm nay”).",
  climatology: "Baseline: trung bình nhiều năm của cùng ngày (và giờ) trong năm.",
  linear: "Hồi quy tuyến tính (Ridge / Logistic) trên các feature nhân quả.",
  lightgbm: "Gradient boosting (LightGBM) trên các feature nhân quả.",
};
const color = (m) => series(SLOT[m] ?? 1);

// column -> [header, explanation, format, best ("min" | "max" | "abs")]
const COLUMNS = {
  n: ["n", "Số mẫu dự báo ngoài mẫu được chấm điểm.", (v) => v.toLocaleString("vi-VN"), null],
  mae: ["MAE (°C)", "Sai số tuyệt đối trung bình: mỗi lần lệch bao nhiêu °C. Càng nhỏ càng tốt.", (v) => fmt.num(v, 3), "min"],
  rmse: ["RMSE (°C)", "Giống MAE nhưng phạt nặng các lần lệch lớn. Càng nhỏ càng tốt.", (v) => fmt.num(v, 3), "min"],
  bias: ["Bias (°C)", "Độ lệch hệ thống: dương là dự báo cao hơn thực tế. Càng gần 0 càng tốt.", (v) => fmt.num(v, 3), "abs"],
  brier: ["Brier", "Sai số bình phương của xác suất mưa (0 = hoàn hảo). Càng nhỏ càng tốt.", (v) => fmt.num(v, 4), "min"],
  log_loss: ["Log loss", "Phạt nặng khi tự tin sai. Càng nhỏ càng tốt.", (v) => fmt.num(v, 4), "min"],
  roc_auc: ["ROC-AUC", "Khả năng xếp ngày mưa cao hơn ngày khô (0.5 = đoán mò).", (v) => fmt.num(v, 3), "max"],
  pr_auc: ["PR-AUC", "Như ROC-AUC nhưng tập trung vào ngày mưa; hữu ích khi mưa hiếm.", (v) => fmt.num(v, 3), "max"],
  csi: ["CSI", "Báo mưa đúng / (đúng + báo nhầm + bỏ sót). Càng lớn càng tốt.", (v) => fmt.num(v, 3), "max"],
  accuracy: ["Accuracy", "Tỷ lệ dự báo mưa/không mưa đúng; dễ bị đánh lừa khi mưa hiếm.", (v) => fmt.num(v, 3), "max"],
  skill_vs_clim: ["Skill vs Clim", "Cải thiện so với Climatology: > 0 là tốt hơn, 1 là hoàn hảo.", fmt.signedPct, "max"],
  skill_vs_pers: ["Skill vs Pers", "Cải thiện so với Persistence: > 0 là tốt hơn.", fmt.signedPct, "max"],
};
const KPIS = {
  temp: [["mae", "Sai số MAE", (v) => `±${fmt.num(v, 2)}°C`], ["rmse", "RMSE", (v) => `${fmt.num(v, 2)}°C`]],
  rain: [["brier", "Brier", (v) => fmt.num(v, 3)], ["csi", "CSI", (v) => fmt.num(v, 3)]],
};

const state = { tf: "1d", task: "temp", horizon: null, model: null };
let place;
let token = 0;

function segment(id, key) {
  const el = $(id);
  const sync = () => el.querySelectorAll("button").forEach((b) => b.classList.toggle("active", b.dataset.v === state[key]));
  el.onclick = (e) => {
    const b = e.target.closest("button");
    if (!b || b.disabled || state[key] === b.dataset.v) return;
    state[key] = b.dataset.v;
    if (key === "tf") state.horizon = null;
    state.model = null;
    sync();
    load();
  };
  sync();
  return sync;
}
const syncTf = segment("tf", "tf");
segment("task", "task");
$("horizon").addEventListener("change", () => {
  const h = Number($("horizon").value);
  if (h >= 1 && h <= 168) {
    state.horizon = h;
    load();
  }
});
$("model").addEventListener("change", () => {
  state.model = $("model").value;
  load();
});

async function load() {
  const mine = ++token;
  const hourlyOk = Boolean(place.key);
  $("tf").querySelector('[data-v="1h"]').disabled = !hourlyOk;
  $("tf").querySelector('[data-v="1h"]').title = hourlyOk ? "" : "Dữ liệu theo giờ chỉ có cho 4 thành phố có sẵn";
  if (!hourlyOk && state.tf === "1h") {
    state.tf = "1d";
    state.horizon = null;
    syncTf();
  }
  $("horizon-label").textContent = state.tf === "1d" ? "Dự báo trước (ngày)" : "Dự báo trước (giờ)";
  $("title").textContent = `Kiểm chứng mô hình · ${place.name}`;
  document.title = `Kiểm chứng mô hình · ${place.name}`;

  const content = $("content");
  if (content.querySelector(".kpis")) content.classList.add("loading");
  else content.innerHTML = `<div class="notice"><span class="spinner"></span>Đang chạy walk-forward cho ${esc(place.name)}… (lần đầu mất vài giây đến một phút)</div>`;
  try {
    const data = await api("/api/model-check", {
      ...placeParams(place), tf: state.tf, task: state.task, horizon: state.horizon, model: state.model,
    });
    if (mine !== token) return;
    state.horizon = data.horizon;
    state.model = data.model;
    $("horizon").value = data.horizon;
    $("model").innerHTML = data.models.map((m) => `<option value="${m}"${m === data.model ? " selected" : ""}>${NAME[m] ?? m}</option>`).join("");
    render(data);
  } catch (err) {
    if (mine === token) content.innerHTML = `<div class="notice error">${esc(err.message)}</div>`;
  } finally {
    if (mine === token) content.classList.remove("loading");
  }
}

function render(d) {
  const rows = new Map(d.summary.map((r) => [r.model, r]));
  const chosen = rows.get(d.model);
  const bases = d.baselines.filter((b) => b !== d.model).map((b) => rows.get(b)).filter(Boolean);
  const unit = d.tf === "1d" ? "ngày" : "giờ";
  const run = d.run;
  $("subtitle").innerHTML =
    `Walk-forward trên giai đoạn design (trước ${esc(d.holdout_start)}): ${run.n_folds} fold · ` +
    `${run.n_predictions.toLocaleString("vi-VN")} dự báo ngoài mẫu · ${run.start.slice(0, 10)} → ${run.end.slice(0, 10)}` +
    (run.thresholds ? ` · ngưỡng mưa ${fmt.num(Math.min(...run.thresholds), 2)}–${fmt.num(Math.max(...run.thresholds), 2)}` : "");

  const kpi = (label, value, delta = "", up = false) =>
    `<div class="kpi"><div class="k">${label}</div><div class="v">${value}</div><div class="d${up ? " up" : ""}">${delta}</div></div>`;
  const kpis = KPIS[d.task].map(([key, label, f]) => {
    const v = chosen[key];
    const vals = bases.map((b) => b[key]).filter((x) => x != null);
    const best = vals.length ? (COLUMNS[key][3] === "min" ? Math.min(...vals) : Math.max(...vals)) : null;
    const better = v != null && best != null && (COLUMNS[key][3] === "min" ? v < best : v > best);
    const delta = best == null ? "" : `${better ? "▲ tốt hơn" : "▼ kém hơn"} baseline tốt nhất (${f(best)})`;
    return kpi(label, f(v), delta, better);
  });
  const skillKpi = (key, label) => {
    const v = chosen[key];
    return v == null ? kpi(label, "–", "chính là baseline này") : kpi(label, fmt.signedPct(v), v > 0 ? "▲ tốt hơn" : "▼ kém hơn", v > 0);
  };
  kpis.push(skillKpi("skill_vs_clim", "Skill vs Climatology"), skillKpi("skill_vs_pers", "Skill vs Persistence"));

  const cols = Object.keys(COLUMNS).filter((c) => d.summary.some((r) => r[c] != null));
  const bestOf = Object.fromEntries(
    cols.filter((c) => COLUMNS[c][3]).map((c) => {
      const vals = d.summary.map((r) => r[c]).filter((v) => v != null);
      const rule = COLUMNS[c][3];
      const best = rule === "max" ? Math.max(...vals) : rule === "min" ? Math.min(...vals) : Math.min(...vals.map(Math.abs));
      return [c, best];
    }),
  );
  const cell = (c, v) => {
    if (v == null) return `<td class="muted">–</td>`;
    const isBest = c in bestOf && (COLUMNS[c][3] === "abs" ? Math.abs(v) : v) === bestOf[c];
    return `<td${isBest ? ' class="best"' : ""}>${COLUMNS[c][2](v)}</td>`;
  };
  const table = `<div class="table-wrap"><table>
    <thead><tr><th>Mô hình</th>${cols.map((c) => `<th><abbr title="${esc(COLUMNS[c][1])}">${COLUMNS[c][0]}</abbr></th>`).join("")}</tr></thead>
    <tbody>${d.summary
      .map((r) => `<tr${r.model === d.model ? ' class="best"' : ""} data-model="${r.model}" style="cursor:pointer">
        <td><span class="key dot" style="display:inline-block;width:.6rem;height:.6rem;border-radius:50%;margin-right:.4rem;background:${color(r.model)}"></span>
        <abbr title="${esc(ABOUT[r.model] ?? "")}">${NAME[r.model] ?? r.model}</abbr></td>${cols.map((c) => cell(c, r[c])).join("")}</tr>`)
      .join("")}</tbody></table></div>
    <p class="muted small">Giá trị tốt nhất mỗi cột in đậm. Bấm một dòng để xem chi tiết mô hình đó. Di chuột lên tên cột để xem giải thích.</p>`;

  const foldRows = groupFolds(d.folds);
  const foldTable = `<div class="table-wrap"><table><thead><tr><th>Fold bắt đầu</th>${d.models
    .map((m) => `<th>${NAME[m]}</th>`).join("")}</tr></thead><tbody>${foldRows
    .map((f) => `<tr><td>${f.start.slice(0, 10)}</td>${d.models.map((m) => `<td>${f[m] == null ? "–" : fmt.num(f[m], d.task === "temp" ? 2 : 3)}</td>`).join("")}</tr>`)
    .join("")}</tbody></table></div>`;

  $("content").innerHTML = `
    <div class="card"><div class="card-head"><h2>${NAME[d.model]} · ${d.task === "temp" ? "nhiệt độ" : "mưa"}, dự báo trước ${d.horizon} ${unit}</h2>
      <span class="muted small">${esc(ABOUT[d.model] ?? "")}</span></div><div class="kpis">${kpis.join("")}</div></div>
    <div class="card" style="margin-top:1.25rem"><div class="card-head"><h2>So sánh các mô hình</h2></div>${table}</div>
    <div class="card" style="margin-top:1.25rem"><div class="card-head"><h2>Thực tế và dự báo</h2>
      <span class="muted small">Kéo thanh bên dưới để xem cả giai đoạn</span></div>
      <div id="legend-series"></div><div id="chart-series" class="chart tall"></div></div>
    <div class="grid-2" style="margin-top:1.25rem">
      <div class="card"><div class="card-head"><h2>${d.task === "temp" ? "MAE" : "Brier"} theo từng fold</h2>
        <span class="muted small">càng thấp càng tốt</span></div>
        ${legend(d.models.map((m) => [NAME[m], color(m)]))}<div id="chart-fold-error" class="chart"></div>
        <details><summary>Xem bảng số liệu</summary>${foldTable}</details></div>
      <div class="card"><div class="card-head"><h2>Skill so với Climatology theo fold</h2>
        <span class="muted small">trên 0 là tốt hơn</span></div>
        ${legend(d.models.filter((m) => m !== "climatology").map((m) => [NAME[m], color(m)]))}<div id="chart-fold-skill" class="chart"></div></div>
    </div>
    <div class="card" style="margin-top:1.25rem"><div class="card-head"><h2>Feature quan trọng nhất · ${NAME[d.model]}</h2>
      <span class="muted small">${d.model === "lightgbm" ? "gain" : "|hệ số| trên feature chuẩn hoá"}, trung bình qua các fold</span></div>
      <div id="importance"></div></div>
    <details class="card" style="margin-top:1.25rem"><summary>Giải thích thuật ngữ</summary>
      <ul class="small">${Object.values(COLUMNS).map(([h, t]) => `<li><b>${h}</b>: ${esc(t)}</li>`).join("")}
        ${Object.entries(ABOUT).map(([m, t]) => `<li><b>${NAME[m]}</b>: ${esc(t)}</li>`).join("")}
        <li><b>Walk-forward</b>: huấn luyện trên quá khứ rồi dự báo giai đoạn kế tiếp, lặp lại theo thời gian: mô phỏng dùng thật.</li></ul>
    </details>`;

  $("content").querySelector("tbody").onclick = (e) => {
    const tr = e.target.closest("tr[data-model]");
    if (tr && tr.dataset.model !== state.model) {
      state.model = tr.dataset.model;
      load();
    }
  };
  drawSeries(d);
  drawFolds(d, foldRows);
  drawImportance(d);
}

function groupFolds(folds) {
  const byStart = new Map();
  for (const f of folds) {
    const row = byStart.get(f.test_start) ?? { start: f.test_start, skill: {} };
    row[f.model] = f.error;
    row.skill[f.model] = f.skill_vs_clim;
    byStart.set(f.test_start, row);
  }
  return [...byStart.values()].sort((a, b) => a.start.localeCompare(b.start));
}

function drawSeries(d) {
  const p = d.predictions;
  const big = p.time.length > 5000;
  const type = big ? "scattergl" : "scatter";
  const end = p.time.at(-1);
  const span = d.tf === "1d" ? 365 : 60;
  const start = new Date(Date.parse(end) - span * 86400000).toISOString();
  const name = NAME[d.model];
  // Colors come from CSS tokens, so the traces and the legend are rebuilt inside `build` when the theme changes.
  plot($("chart-series"), () => ({
    data: d.task === "rain" ? rainSeries(d, p, type, name) : tempSeries(d, p, type, name),
    layout: baseLayout({
      height: 380,
      xaxis: { range: [start, end], rangeslider: { visible: true, thickness: 0.08, bgcolor: css("--surface-2") } },
      yaxis: d.task === "rain" ? { range: [-0.02, 1.06], tickformat: ".0%" } : { ticksuffix: "°" },
    }),
  }));
}

function rainSeries(d, p, type, name) {
  const rainy = p.time.filter((_, i) => p.y_true[i] === 1);
  const data = [
    { x: p.time, y: p.proba, name: `Xác suất mưa (${name})`, type, mode: "lines", line: { color: color(d.model), width: 1.5 },
      hovertemplate: "%{y:.0%}" },
    { x: rainy, y: rainy.map(() => 1.02), name: "Có mưa thật", type, mode: "markers",
      marker: { color: css("--ink-2"), size: 6, symbol: "line-ns-open", line: { width: 1.5, color: css("--ink-2") } }, hoverinfo: "skip" },
  ];
  if (p.threshold) {
    data.push({ x: p.time, y: p.threshold, name: "Ngưỡng", type, mode: "lines", line: { color: css("--muted"), width: 1 }, hoverinfo: "skip" });
  }
  $("legend-series").innerHTML = legend([[`Xác suất mưa (${name})`, color(d.model)], ["Có mưa thật", css("--ink-2"), "dot"], ["Ngưỡng báo mưa", css("--muted")]]);
  return data;
}

function tempSeries(d, p, type, name) {
  $("legend-series").innerHTML = legend([["Thực tế (ERA5)", css("--ink-2")], [`Dự báo (${name})`, color(d.model)]]);
  return [
    { x: p.time, y: p.y_true, name: "Thực tế", type, mode: "lines", line: { color: css("--ink-2"), width: 1.5 }, hovertemplate: "%{y:.1f} °C" },
    { x: p.time, y: p.y_pred, name: `Dự báo (${name})`, type, mode: "lines", line: { color: color(d.model), width: 1.5 },
      hovertemplate: "%{y:.1f} °C" },
  ];
}

function drawFolds(d, rows) {
  const x = rows.map((r) => r.start);
  const marker = (m) => ({ size: 8, color: color(m), line: { color: css("--surface"), width: 2 } });
  plot($("chart-fold-error"), () => ({
    data: d.models.map((m) => ({
      x, y: rows.map((r) => r[m]), name: NAME[m], mode: "lines+markers", line: { color: color(m), width: 2 }, marker: marker(m),
      hovertemplate: `${NAME[m]}: %{y:.3f}<extra></extra>`,
    })),
    layout: baseLayout({ xaxis: { tickformat: "%m/%Y" }, yaxis: { rangemode: "tozero" } }),
  }));
  plot($("chart-fold-skill"), () => ({
    data: d.models
      .filter((m) => m !== "climatology")
      .map((m) => ({
        x, y: rows.map((r) => r.skill[m]), name: NAME[m], mode: "lines+markers", line: { color: color(m), width: 2 }, marker: marker(m),
        hovertemplate: `${NAME[m]}: %{y:.0%}<extra></extra>`,
      })),
    layout: baseLayout({
      xaxis: { tickformat: "%m/%Y" },
      yaxis: { tickformat: ".0%" },
      shapes: [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: 0, y1: 0, line: { color: css("--axis"), width: 1 } }],
      annotations: [{ xref: "paper", x: 1, y: 0, yanchor: "bottom", xanchor: "right", text: "Climatology", showarrow: false,
        font: { color: css("--muted"), size: 11 } }],
    }),
  }));
}

function drawImportance(d) {
  const el = $("importance");
  if (!d.importance) {
    el.innerHTML = `<div class="notice">${NAME[d.model]} không có feature importance: baseline chỉ đọc một cột hoặc một bảng tra cứu.</div>`;
    return;
  }
  const feats = [...d.importance.feature].reverse();
  const vals = [...d.importance.value].reverse();
  el.innerHTML = `<div id="chart-importance" class="chart"></div>`;
  plot($("chart-importance"), () => ({
    data: [{
      x: vals, y: feats, type: "bar", orientation: "h", marker: { color: color(d.model), cornerradius: 4 }, width: 0.6,
      hovertemplate: "%{y}: %{x:.1%}<extra></extra>",
    }],
    layout: baseLayout({ height: 40 + feats.length * 26, hovermode: "closest", margin: { t: 6, r: 16, b: 30, l: 10 },
      xaxis: { tickformat: ".0%", showgrid: true }, yaxis: { showgrid: false, tickfont: { color: css("--ink-2"), size: 12 } } }),
  }));
}

setNavActive();
initSearch();
async function boot() {
  place = await currentPlace();
  renderPlaceChips($("places"), place);
  load();
}
window.addEventListener("placechange", (e) => {
  place = e.detail;
  state.model = null;
  renderPlaceChips($("places"), place);
  load();
});
boot().catch((err) => ($("content").innerHTML = `<div class="notice error">${esc(err.message)}</div>`));
