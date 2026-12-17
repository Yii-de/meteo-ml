// Forecast page: today's runs of every model, their raw mean, the blend with its 80% interval and the ML model.
import {
  alpha, api, baseLayout, currentCity, css, dayLabel, ddmm, esc, fmt, legend, plot, renderCityChips, setNavActive, sourceColor,
} from "./common.js";

const $ = (id) => document.getElementById(id);
let city;
let token = 0; // ignore responses for a city the user already left

async function load() {
  const mine = ++token;
  await renderCityChips($("cities"), city);
  document.title = `Dự báo · ${city.name} · Meteo ML`;
  const content = $("content");
  if (content.querySelector(".days")) content.classList.add("loading");
  try {
    const data = await api("/api/forecast", { city: city.key });
    if (mine === token) render(data);
  } catch (err) {
    if (mine === token) content.innerHTML = `<div class="notice error">${esc(err.message)}</div>`;
  } finally {
    if (mine === token) content.classList.remove("loading");
  }
}

function models(d) {
  return d.sources.filter((s) => s.kind === "physics" || s.kind === "ai");
}

function dayCard(day, d) {
  const others = [
    ["Trung bình NWP thô", fmt.temp(day.nwp_mean_temp)],
    day.ml_temp != null ? ["LightGBM (ERA5)", fmt.temp(day.ml_temp)] : null,
  ].filter(Boolean);
  return `<div class="dcard">
    <div><span class="name">${dayLabel(day.date, d.today)}</span> <span class="date">${ddmm(day.date)}</span></div>
    <div class="date">dự báo trước ${day.horizon} ngày</div>
    <div class="temp">${fmt.temp(day.blend_temp)}</div>
    <div class="band">80%: ${fmt.temp(day.blend_lo80)} – ${fmt.temp(day.blend_hi80)}</div>
    <div class="rain">Khả năng mưa > ${fmt.num(d.rain_threshold_mm, 0)} mm: <b>${fmt.pct(day.blend_rain)}</b></div>
    <div class="bar" role="img" aria-label="Khả năng mưa ${fmt.pct(day.blend_rain)}"><span style="width:${Math.round((day.blend_rain ?? 0) * 100)}%"></span></div>
    <div class="others">${others.map(([k, v]) => `<span>${k}: <b>${v}</b></span>`).join("")}</div>
  </div>`;
}

function render(d) {
  const ahead = d.days.filter((x) => x.horizon >= 1 && x.blend_temp != null);
  const ms = models(d);
  const table = `<div class="table-wrap"><table>
    <thead><tr><th>Nguồn</th>${ahead.map((x) => `<th>${dayLabel(x.date, d.today)} ${ddmm(x.date)}</th>`).join("")}</tr></thead>
    <tbody>
      <tr class="blend"><td>Bộ trộn (khoảng 80%)</td>${ahead.map((x) => `<td>${fmt.num(x.blend_temp)}° <span class="muted">(${fmt.num(x.blend_lo80)}–${fmt.num(x.blend_hi80)})</span></td>`).join("")}</tr>
      <tr class="blend"><td>Bộ trộn: khả năng mưa</td>${ahead.map((x) => `<td>${fmt.pct(x.blend_rain)}</td>`).join("")}</tr>
      ${ms.map((m) => `<tr><td>${esc(m.name)}<span class="kind">${m.kind === "ai" ? "AI" : "vật lý"}</span></td>${ahead
        .map((x) => `<td>${x[`${m.key}_temp`] == null ? "–" : `${fmt.num(x[`${m.key}_temp`])}° <span class="muted">${fmt.num(x[`${m.key}_precip`])} mm</span>`}</td>`)
        .join("")}</tr>`).join("")}
      <tr class="ref"><td>Trung bình NWP thô</td>${ahead.map((x) => `<td>${fmt.num(x.nwp_mean_temp)}° <span class="muted">${fmt.pct(x.nwp_mean_rain)} mưa</span></td>`).join("")}</tr>
      <tr class="ref"><td>LightGBM (ERA5)</td>${ahead.map((x) => `<td>${x.ml_temp == null ? "–" : `${fmt.num(x.ml_temp)}° <span class="muted">${fmt.pct(x.ml_rain)} mưa</span>`}</td>`).join("")}</tr>
    </tbody></table></div>`;

  $("content").innerHTML = `
    <section class="card">
      <div class="card-head"><h2>Dự báo ${ahead.length} ngày tới · ${esc(d.city.name)}</h2>
        <span class="muted small">Quan trắc tới ${ddmm(d.last_obs)} · các mô hình chạy ngày ${ddmm(d.today)}</span></div>
      <div class="days">${ahead.map((x) => dayCard(x, d)).join("")}</div>
      <p class="muted small">Số lớn là bộ trộn: nhiệt độ trung bình ngày, kèm khoảng mà nhiệt độ thật rơi vào khoảng 80% số ngày
        (đã kiểm chứng trên giai đoạn Design). Xem <a href="/benchmark">bảng xếp hạng</a> để biết bộ trộn tốt hơn từng mô hình bao nhiêu.</p>
    </section>
    <section class="card">
      <div class="card-head"><h2>Nhiệt độ: các mô hình và bộ trộn</h2><span class="muted small">°C, trung bình ngày (UTC)</span></div>
      <div id="legend-temp"></div><div id="chart-temp" class="chart tall"></div>
      <details><summary>Xem bảng số liệu của từng nguồn</summary>${table}</details>
    </section>`;
  drawTemp(d, ahead, ms);
}

function drawTemp(d, ahead, ms) {
  const x = ahead.map((r) => r.date);
  const ml = d.days.filter((r) => r.ml_temp != null);
  $("legend-temp").innerHTML = legend([
    ["Quan trắc", sourceColor("obs")],
    ["Bộ trộn và khoảng 80%", sourceColor("blend")],
    ["ECMWF IFS", sourceColor("ecmwf_ifs")],
    ["Các mô hình khác", sourceColor("gfs")],
    ["Trung bình NWP thô", sourceColor("nwp_mean"), "dash"],
    ["LightGBM (ERA5)", sourceColor("ml"), "dot"],
  ]);
  plot($("chart-temp"), () => {
    const band = css("--series-1");
    const data = [
      { x: d.history.map((r) => r.date), y: d.history.map((r) => r.temp), name: "Quan trắc", mode: "lines",
        line: { color: sourceColor("obs"), width: 2 }, hovertemplate: "%{y:.1f}°" },
      { x, y: ahead.map((r) => r.blend_hi80), mode: "lines", line: { width: 0 }, hoverinfo: "skip", showlegend: false },
      { x, y: ahead.map((r) => r.blend_lo80), mode: "lines", line: { width: 0 }, fill: "tonexty",
        fillcolor: alpha(band, 0.18), hoverinfo: "skip" },
      ...ms.filter((m) => m.key !== "ecmwf_ifs").map((m) => ({
        x, y: ahead.map((r) => r[`${m.key}_temp`]), name: m.name, mode: "lines", line: { color: sourceColor(m.key), width: 1 },
        opacity: 0.7, hovertemplate: `${m.name}: %{y:.1f}°<extra></extra>`,
      })),
      { x, y: ahead.map((r) => r.nwp_mean_temp), name: "Trung bình NWP thô", mode: "lines",
        line: { color: sourceColor("nwp_mean"), width: 2, dash: "dash" }, hovertemplate: "NWP thô: %{y:.1f}°<extra></extra>" },
      { x, y: ahead.map((r) => r.ecmwf_ifs_temp), name: "ECMWF IFS", mode: "lines",
        line: { color: sourceColor("ecmwf_ifs"), width: 2 }, hovertemplate: "ECMWF IFS: %{y:.1f}°<extra></extra>" },
      { x, y: ahead.map((r) => r.blend_temp), name: "Bộ trộn", mode: "lines+markers", line: { color: band, width: 2.5 },
        marker: { size: 8, color: band, line: { color: css("--surface"), width: 2 } },
        customdata: ahead.map((r) => [r.blend_lo80, r.blend_hi80]),
        hovertemplate: "Bộ trộn: %{y:.1f}° (80%: %{customdata[0]:.1f}–%{customdata[1]:.1f})<extra></extra>" },
      { x: ml.map((r) => r.date), y: ml.map((r) => r.ml_temp), name: "LightGBM (ERA5)", mode: "markers",
        marker: { symbol: "diamond", size: 9, color: sourceColor("ml"), line: { color: css("--surface"), width: 2 } },
        hovertemplate: "LightGBM: %{y:.1f}°<extra></extra>" },
    ];
    return { data, layout: baseLayout({ height: 380, yaxis: { ticksuffix: "°" }, xaxis: { tickformat: "%d/%m" } }) };
  });
}

setNavActive();
currentCity()
  .then((c) => {
    city = c;
    load();
  })
  .catch((err) => ($("content").innerHTML = `<div class="notice error">${esc(err.message)}</div>`));
window.addEventListener("citychange", (e) => {
  city = e.detail;
  load();
});
