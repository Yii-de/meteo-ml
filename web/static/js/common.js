// Shared helpers for the Meteo ML pages: API calls, the selected place, the search box and chart theming.

export const esc = (s) =>
  String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

export const fmt = {
  num: (v, d = 1) => (v == null ? "–" : Number(v).toLocaleString("vi-VN", { minimumFractionDigits: d, maximumFractionDigits: d })),
  pct: (v, d = 0) => (v == null ? "–" : `${(v * 100).toFixed(d)}%`),
  signedPct: (v) => (v == null ? "–" : `${v >= 0 ? "+" : "−"}${Math.abs(v * 100).toFixed(0)}%`),
  temp: (v) => (v == null ? "–" : `${Math.round(v)}°`),
};

const WEEKDAYS = ["Chủ Nhật", "Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy"];

// Dates from the API are ISO strings; local NWP times have no offset, ML dates are UTC days.
export function dayLabel(iso, todayIso) {
  const d = iso.slice(0, 10);
  const diff = Math.round((Date.parse(d) - Date.parse(todayIso.slice(0, 10))) / 86400000);
  if (diff === 0) return "Hôm nay";
  if (diff === 1) return "Ngày mai";
  if (diff === -1) return "Hôm qua";
  return WEEKDAYS[new Date(`${d}T00:00:00Z`).getUTCDay()];
}
export const ddmm = (iso) => `${iso.slice(8, 10)}/${iso.slice(5, 7)}`;
export const hhmm = (iso) => (iso ? iso.slice(11, 16) : "–");

export async function api(path, params = {}) {
  const url = new URL(path, location.origin);
  for (const [k, v] of Object.entries(params)) if (v != null && v !== "") url.searchParams.set(k, v);
  const resp = await fetch(url);
  const body = await resp.json().catch(() => ({}));
  if (!resp.ok) throw new Error(body.detail || `Lỗi ${resp.status}`);
  return body;
}

// ---- Selected place: shared by both pages through localStorage ------------------------------------------------

const PLACE_KEY = "meteo.place";
const RECENT_KEY = "meteo.recent";

export function getPlace() {
  try {
    return JSON.parse(localStorage.getItem(PLACE_KEY)) || null;
  } catch {
    return null;
  }
}
export function getRecent() {
  try {
    return JSON.parse(localStorage.getItem(RECENT_KEY)) || [];
  } catch {
    return [];
  }
}
export function setPlace(place) {
  localStorage.setItem(PLACE_KEY, JSON.stringify(place));
  if (!place.key) {
    const recent = getRecent().filter((p) => !(p.lat === place.lat && p.lon === place.lon));
    localStorage.setItem(RECENT_KEY, JSON.stringify([place, ...recent].slice(0, 6)));
  }
  window.dispatchEvent(new CustomEvent("placechange", { detail: place }));
}
export const placeParams = (p) => ({ lat: p.lat, lon: p.lon, name: p.name, detail: p.detail, tz: p.timezone });
export const samePlace = (a, b) => a && b && Math.abs(a.lat - b.lat) < 1e-6 && Math.abs(a.lon - b.lon) < 1e-6;

let presetsCache = null;
export async function presets() {
  presetsCache ??= api("/api/places/presets");
  return presetsCache;
}

export async function currentPlace() {
  return getPlace() ?? (await presets())[0];
}

// Chips for the config cities and the places searched before; `onPick` runs with the chosen place.
export async function renderPlaceChips(el, current) {
  const list = [...(await presets()), ...getRecent()];
  el.innerHTML = list
    .map((p, i) => `<button class="chip${samePlace(p, current) ? " active" : ""}" data-i="${i}">${esc(p.name)}</button>`)
    .join("");
  el.onclick = (e) => {
    const b = e.target.closest("button[data-i]");
    if (b) setPlace(list[Number(b.dataset.i)]);
  };
}

// ---- Search box in the top bar ----------------------------------------------------------------------------------

export function initSearch() {
  const input = document.getElementById("search");
  const list = document.getElementById("results");
  let items = [];
  let active = -1;
  let timer;
  let token = 0; // ignore search responses for text the user already changed

  const close = () => {
    list.hidden = true;
    active = -1;
  };
  const render = () => {
    list.innerHTML = items.length
      ? items
          .map(
            (p, i) =>
              `<li role="option" data-i="${i}" aria-selected="${i === active}">${esc(p.name)}` +
              `${p.detail ? `<div class="d">${esc(p.detail)}</div>` : ""}</li>`,
          )
          .join("")
      : `<li class="muted">Không tìm thấy địa điểm nào</li>`;
    list.hidden = false;
  };
  const pick = (i) => {
    if (!items[i]) return;
    setPlace(items[i]);
    input.value = "";
    input.blur();
    close();
  };

  input.addEventListener("input", () => {
    clearTimeout(timer);
    const mine = ++token;
    const q = input.value.trim();
    if (q.length < 2) return close();
    timer = setTimeout(async () => {
      let found;
      try {
        found = await api("/api/places/search", { q });
      } catch (err) {
        if (mine !== token) return;
        items = [];
        list.innerHTML = `<li class="muted">${esc(err.message)}</li>`;
        list.hidden = false;
        return;
      }
      if (mine !== token) return;
      items = found;
      active = items.length ? 0 : -1;
      render();
    }, 250);
  });
  input.addEventListener("keydown", (e) => {
    if (list.hidden) return;
    if (e.key === "ArrowDown") active = Math.min(active + 1, items.length - 1);
    else if (e.key === "ArrowUp") active = Math.max(active - 1, 0);
    else if (e.key === "Enter") return pick(active);
    else if (e.key === "Escape") return close();
    else return;
    e.preventDefault();
    render();
  });
  list.addEventListener("mousedown", (e) => {
    const li = e.target.closest("li[data-i]");
    if (li) pick(Number(li.dataset.i));
  });
  input.addEventListener("blur", () => setTimeout(close, 150));
}

// ---- Charts: Plotly themed from the CSS tokens, re-drawn when the color scheme changes ----------------------------

export const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
export const series = (i) => css(`--series-${i}`);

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
