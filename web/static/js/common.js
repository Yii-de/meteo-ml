// Shared helpers for the Meteo ML pages: API calls, formatting, the selected city and chart theming.

export const esc = (s) =>
  String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

export const fmt = {
  num: (v, d = 1) => (v == null ? "–" : Number(v).toLocaleString("vi-VN", { minimumFractionDigits: d, maximumFractionDigits: d })),
  pct: (v, d = 0) => (v == null ? "–" : `${(v * 100).toFixed(d)}%`),
  signed: (v, d = 2) => (v == null ? "–" : `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(d)}`),
  signedPct: (v) => (v == null ? "–" : `${v >= 0 ? "+" : "−"}${Math.abs(v * 100).toFixed(0)}%`),
  temp: (v) => (v == null ? "–" : `${Math.round(v)}°`),
};

const WEEKDAYS = ["Chủ Nhật", "Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy"];

// Dates from the API are ISO strings of UTC days.
export function dayLabel(iso, todayIso) {
  const d = iso.slice(0, 10);
  const diff = Math.round((Date.parse(d) - Date.parse(todayIso.slice(0, 10))) / 86400000);
  if (diff === 0) return "Hôm nay";
  if (diff === 1) return "Ngày mai";
  return WEEKDAYS[new Date(`${d}T00:00:00Z`).getUTCDay()];
}
export const ddmm = (iso) => `${iso.slice(8, 10)}/${iso.slice(5, 7)}`;

export async function api(path, params = {}) {
  const url = new URL(path, location.origin);
  for (const [k, v] of Object.entries(params)) if (v != null && v !== "") url.searchParams.set(k, v);
  const resp = await fetch(url);
  const body = await resp.json().catch(() => ({}));
  if (!resp.ok) throw new Error(body.detail || `Lỗi ${resp.status}`);
  return body;
}

// ---- Selected city: one of config.yaml, shared by every page through localStorage -------------------------------

const CITY_KEY = "meteo.city";
let citiesCache = null;
export async function cities() {
  citiesCache ??= api("/api/cities");
  return citiesCache;
}
export async function currentCity() {
  const list = await cities();
  return list.find((c) => c.key === localStorage.getItem(CITY_KEY)) ?? list[0];
}
export function setCity(city) {
  localStorage.setItem(CITY_KEY, city.key);
  window.dispatchEvent(new CustomEvent("citychange", { detail: city }));
}

// Chips for the config cities; picking one fires "citychange".
export async function renderCityChips(el, current) {
  const list = await cities();
  el.innerHTML = list
    .map((c) => `<button class="chip${c.key === current.key ? " active" : ""}" data-key="${esc(c.key)}">${esc(c.name)}</button>`)
    .join("");
  el.onclick = (e) => {
    const b = e.target.closest("button[data-key]");
    if (b && b.dataset.key !== current.key) setCity(list.find((c) => c.key === b.dataset.key));
  };
}

// ---- Sources: fixed colours so a source keeps its colour on every page -----------------------------------------
// Only three categorical slots are used (validated all-pairs in both modes); every other model is neutral grey.

// The ML model is told apart by shape (diamond markers in secondary ink), not by a fourth hue.
const HIGHLIGHT = { blend: 1, ecmwf_ifs: 2, chronos: 3 };
export function sourceColor(key) {
  if (key in HIGHLIGHT) return css(`--series-${HIGHLIGHT[key]}`);
  if (key === "obs") return css("--ink");
  if (key === "ml") return css("--ink-2");
  return css("--muted");
}

// ---- Charts: Plotly themed from the CSS tokens, re-drawn when the color scheme changes ----------------------------

export const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
export const series = (i) => css(`--series-${i}`);
// A CSS hex colour with transparency, in a form Plotly understands.
export function alpha(hex, a) {
  const h = hex.replace("#", "");
  const [r, g, b] = [0, 2, 4].map((i) => parseInt(h.length === 3 ? h[i / 2].repeat(2) : h.slice(i, i + 2), 16));
  return `rgba(${r},${g},${b},${a})`;
}

export function baseLayout(extra = {}) {
  const grid = css("--grid");
  const axis = {
    gridcolor: grid,
    linecolor: css("--axis"),
    zeroline: false,
    tickfont: { color: css("--muted"), size: 11 },
    title: { font: { color: css("--ink-2"), size: 12 } },
    automargin: true,
  };
  return {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: { family: css("--font"), color: css("--ink-2"), size: 12 },
    margin: { t: 10, r: 16, b: 36, l: 44 },
    showlegend: false,
    hovermode: "x unified",
    hoverlabel: { bgcolor: css("--surface"), bordercolor: css("--border"), font: { color: css("--ink") } },
    xaxis: { ...axis, showgrid: false, ...(extra.xaxis || {}) },
    yaxis: { ...axis, ...(extra.yaxis || {}) },
    ...Object.fromEntries(Object.entries(extra).filter(([k]) => k !== "xaxis" && k !== "yaxis")),
  };
}

const PLOT_CONFIG = { displayModeBar: false, responsive: true, locale: "vi" };
const charts = new Map();

// Draw (or redraw) a chart; `build` returns {data, layout} and is re-run when the theme changes.
export function plot(el, build) {
  if (!window.Plotly) {
    el.innerHTML = `<div class="notice">Không tải được thư viện biểu đồ.</div>`;
    return;
  }
  charts.set(el, build);
  const { data, layout } = build();
  window.Plotly.react(el, data, layout, PLOT_CONFIG);
}
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
  for (const [el, build] of charts) {
    if (!el.isConnected) {
      charts.delete(el);
      continue;
    }
    const { data, layout } = build();
    window.Plotly.react(el, data, layout, PLOT_CONFIG);
  }
});

export function legend(items) {
  return `<div class="legend">${items
    .map(([label, color, kind = "line"]) => {
      const style = kind === "dash" ? `border-color:${color}` : `background:${color}`;
      return `<span><span class="key ${kind}" style="${style}"></span>${esc(label)}</span>`;
    })
    .join("")}</div>`;
}

export function setNavActive() {
  for (const a of document.querySelectorAll(".nav a")) a.classList.toggle("active", a.getAttribute("href") === location.pathname);
}
