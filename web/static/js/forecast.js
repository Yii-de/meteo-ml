// Forecast page: Open-Meteo NWP for now / hourly / 7 days, then this project's ML forecast and its local skill.
import {
  api, baseLayout, currentPlace, ddmm, dayLabel, esc, fmt, hhmm, initSearch, legend, placeParams, plot,
  renderPlaceChips, series, setNavActive,
} from "./common.js";

const $ = (id) => document.getElementById(id);
let token = 0; // ignore responses for a place the user already left

async function load(place) {
  const mine = ++token;
  document.title = `${place.name} · Dự báo thời tiết`;
  renderPlaceChips($("places"), place);
  $("now").innerHTML = `<div class="skeleton hero-sk"></div>`;
  $("ml-body").innerHTML =
    `<div class="notice"><span class="spinner"></span>Đang tải dữ liệu và huấn luyện mô hình cho ${esc(place.name)}… ` +
    `(lần đầu ở địa điểm mới mất khoảng 20–40 giây)</div>`;

  api("/api/weather", { lat: place.lat, lon: place.lon })
    .then((w) => mine === token && renderWeather(place, w))
    .catch((err) => {
      if (mine !== token) return;
      $("now").innerHTML = `<div class="notice error">${esc(err.message)}</div>`;
      $("hours").innerHTML = $("week").innerHTML = "";
    });

  // Forecast first, then skill: both need the same history, and the first call downloads it.
  try {
    const ml = await api("/api/ml/forecast", placeParams(place));
    if (mine !== token) return;
    renderML(ml, null);
    try {
      const skill = await api("/api/ml/skill", placeParams(place));
      if (mine === token) renderML(ml, skill);
    } catch (err) {
      if (mine === token) renderML(ml, { error: err.message });
    }
  } catch (err) {
    if (mine === token) $("ml-body").innerHTML = `<div class="notice error">${esc(err.message)}</div>`;
  }
}

// ---- Now, hourly and 7 days (NWP) ------------------------------------------------------------------------------

function renderWeather(place, w) {
  const now = w.current;
  const today = w.daily[0];
  const rainy = now.weather_code >= 51;
  const mood = rainy ? "rain" : now.is_day ? "" : "night";
  const tile = (k, v, s = "") => `<div class="tile"><div class="k">${k}</div><div class="v">${v}</div><div class="s">${s}</div></div>`;
  const air = w.air?.us_aqi != null
    ? tile("Chất lượng không khí", `<span class="aqi-dot" style="background:${w.air.color}"></span>${w.air.us_aqi}`, esc(w.air.level))
    : tile("Mây", `${Math.round(now.cloud_cover ?? 0)}%`);

  $("now").innerHTML = `
    <div class="hero ${mood}">
      <div>
        <div class="place">${esc(place.detail ? `${place.name}, ${place.detail}` : place.name)}</div>
        <div class="time">Bây giờ, ${hhmm(now.time)} · giờ địa phương</div>
        <div class="now"><div class="icon">${now.icon}</div><div class="temp">${Math.round(now.temperature_2m)}°</div></div>
        <div class="desc">${esc(now.text)}</div>
        <div class="hl">Cao ${fmt.temp(today.temperature_2m_max)} · Thấp ${fmt.temp(today.temperature_2m_min)} ·
          Cảm giác như ${fmt.temp(now.apparent_temperature)}</div>
      </div>
      <div class="tiles">
        ${tile("Độ ẩm", `${Math.round(now.relative_humidity_2m)}%`)}
        ${tile("Gió", `${Math.round(now.wind_speed_10m)} km/h`, `${esc(now.wind_dir_text)} · giật ${Math.round(now.wind_gusts_10m)}`)}
        ${tile("Chỉ số UV", Math.round(now.uv_index ?? 0), esc(now.uv_text))}
        ${tile("Áp suất", `${Math.round(now.surface_pressure)} hPa`)}
        ${tile("Mặt trời", `${hhmm(today.sunrise)}`, `lặn ${hhmm(today.sunset)}`)}
        ${air}
      </div>
    </div>`;

  $("tz").textContent = `Giờ địa phương (${w.timezone})`;
  const first = w.hourly[0]?.time;
  $("hours").innerHTML = `<div class="hours">${w.hourly
    .slice(0, 24)
    .map((h) => {
      const isNow = h.time === first;
      const rain = h.precipitation_probability >= 10 ? `💧 ${Math.round(h.precipitation_probability)}%` : "";
      return `<div class="hour${isNow ? " now" : ""}" title="${esc(h.text)}"><div class="t">${isNow ? "Bây giờ" : hhmm(h.time)}</div>
        <div class="icon">${h.icon}</div><div class="temp">${Math.round(h.temperature_2m)}°</div><div class="rain">${rain}</div></div>`;
    })
    .join("")}</div>`;

  const x = w.hourly.map((h) => h.time);
  plot($("chart-hour-temp"), () => ({
    data: [{
      x, y: w.hourly.map((h) => h.temperature_2m), type: "scatter", mode: "lines", name: "Nhiệt độ",
      line: { color: series(1), width: 2, shape: "spline" }, hovertemplate: "%{y:.1f} °C<extra></extra>",
    }],
    layout: baseLayout({ xaxis: { tickformat: "%H:%M\n%d/%m" }, yaxis: { ticksuffix: "°" } }),
  }));
  plot($("chart-hour-rain"), () => ({
    data: [{
      x, y: w.hourly.map((h) => h.precipitation_probability), type: "bar", name: "Khả năng mưa",
      marker: { color: series(1), cornerradius: 4 }, hovertemplate: "%{y:.0f}%<extra></extra>",
    }],
    layout: baseLayout({ xaxis: { tickformat: "%H:%M\n%d/%m" }, yaxis: { range: [0, 100], ticksuffix: "%" }, bargap: 0.25 }),
  }));

  const lo = Math.min(...w.daily.map((d) => d.temperature_2m_min));
  const hi = Math.max(...w.daily.map((d) => d.temperature_2m_max));
  const span = Math.max(hi - lo, 1e-6);
  $("week").innerHTML = w.daily
    .map((d) => {
      const left = ((d.temperature_2m_min - lo) / span) * 100;
      const width = Math.max(((d.temperature_2m_max - d.temperature_2m_min) / span) * 100, 3);
      const rain = d.precipitation_probability_max >= 10 ? `💧 ${Math.round(d.precipitation_probability_max)}%` : "";
      return `<div class="day">
        <div><div class="name">${dayLabel(d.date, w.current.time)}</div><div class="date">${ddmm(d.date)}</div></div>
        <div class="icon" title="${esc(d.text)}">${d.icon}</div><div class="text">${esc(d.text)}</div>
        <div class="rain">${rain}</div><div class="lo num">${fmt.temp(d.temperature_2m_min)}</div>
        <div class="range" title="${fmt.temp(d.temperature_2m_min)} – ${fmt.temp(d.temperature_2m_max)}">
          <span style="left:${left}%;width:${width}%"></span></div>
        <div class="num"><b>${fmt.temp(d.temperature_2m_max)}</b></div></div>`;
    })
    .join("");
}

// ---- This project's ML model -----------------------------------------------------------------------------------

const TRUST_ICON = { good: "✅", fair: "⚠️", poor: "⛔" };
const TRUST_TITLE = { good: "Đáng tin ở địa điểm này", fair: "Chỉ nên tham khảo", poor: "Không nên dựa vào" };

function renderML(ml, skill) {
  const today = new Date().toISOString();
  const byH = new Map((skill?.by_horizon ?? []).map((r) => [r.horizon, r]));
  $("ml-intro").textContent =
    `Mô hình ${ml.model} của dự án, chỉ học từ lịch sử thời tiết của chính địa điểm này: nhiệt độ trung bình ngày ` +
    `và khả năng mưa > ${ml.rain_threshold_mm} mm/ngày, tính theo ngày UTC.`;

  const cards = ml.days
    .map((d) => {
      const acc = byH.get(d.horizon);
      const nwp = d.nwp_temp != null ? `<div class="nwp">Open-Meteo: ${fmt.temp(d.nwp_temp)} · ${fmt.num(d.nwp_precip)} mm</div>` : "";
      return `<div class="mlcard">
        <div class="name">${dayLabel(d.date, today)}</div><div class="date">${ddmm(d.date)}</div>
        <div class="icon" title="${esc(d.text)}">${d.icon}</div>
        <div class="temp">${fmt.temp(d.temp)}C</div>
        <div class="acc">${acc ? `sai số thường gặp ±${fmt.num(acc.temp_mae)}°C` : "&nbsp;"}</div>
        <div class="rain">💧 ${fmt.pct(d.rain_prob)}</div>
        <div class="bar"><span style="width:${Math.round(d.rain_prob * 100)}%"></span></div>${nwp}</div>`;
    })
    .join("");

  let trust;
  if (!skill) {
    trust = `<div class="notice"><span class="spinner"></span>Đang kiểm chứng mô hình trên dữ liệu quá khứ của địa điểm này…</div>`;
  } else if (skill.error) {
    trust = `<div class="notice">${esc(skill.error)}</div>`;
  } else {
    const rows = skill.by_horizon
      .map((r) => `<tr><td>Trước ${r.horizon} ngày</td><td>±${fmt.num(r.temp_mae)}°C</td><td>${fmt.signedPct(r.temp_vs_clim)}</td>
        <td>${fmt.signedPct(r.temp_vs_pers)}</td><td>${fmt.signedPct(r.rain_vs_clim)}</td><td>${fmt.signedPct(r.rain_vs_pers)}</td></tr>`)
      .join("");
    trust = `
      <div class="callout ${skill.level}"><span class="ic">${TRUST_ICON[skill.level]}</span>
        <div><b>${TRUST_TITLE[skill.level]}</b>${esc(skill.text.replaceAll("**", ""))}</div></div>
      <div class="table-wrap" style="margin-top:.8rem"><table>
        <thead><tr><th>Dự báo</th><th><abbr title="Trung bình mỗi ngày lệch bao nhiêu (MAE)">Sai số nhiệt độ</abbr></th>
          <th><abbr title="Skill score so với trung bình nhiều năm (Climatology): > 0 là tốt hơn">Nhiệt độ vs TB nhiều năm</abbr></th>
          <th><abbr title="Skill score so với “mai giống hôm nay” (Persistence)">Nhiệt độ vs “giống hôm nay”</abbr></th>
          <th><abbr title="Brier Skill Score so với Climatology">Mưa vs TB nhiều năm</abbr></th>
          <th><abbr title="Brier Skill Score so với Persistence">Mưa vs “giống hôm nay”</abbr></th></tr></thead>
        <tbody>${rows}</tbody></table></div>
      <p class="muted small">Kiểm chứng walk-forward trên ${skill.by_horizon[0].n.toLocaleString("vi-VN")} ngày trước
        ${esc(skill.holdout_start)}; mô hình luôn chỉ học từ quá khứ của ngày được dự báo. Càng xa càng kém chính xác.</p>`;
  }

  const bias = ml.input_bias;
  const biasText = bias && Object.values(bias).some((v) => Math.abs(v) > 0)
    ? `<p class="small">Các ngày sau ERA5 lấy từ Forecast API và đã được <b>hiệu chỉnh độ lệch</b> so với ERA5 (đo trên 30 ngày chung):
        nhiệt độ ${signed(-bias.temp, "°C")}, độ ẩm ${signed(-bias.humidity, "%", 0)}, gió ${signed(-bias.wind_speed, " km/h")}.</p>`
    : "";
  const o = ml.latest_obs;

  $("ml-body").innerHTML = `
    <div class="mlcards">${cards}</div>
    <div style="margin-top:1.1rem">${trust}</div>
    <div class="grid-2" style="margin-top:1.1rem">
      <div><div class="muted small">Nhiệt độ trung bình ngày (°C)</div>
        ${legend([["Đã đo", series(1)], ["Mô hình ML", series(2), "dash"], ["Open-Meteo NWP", series(3), "dash"]])}
        <div id="chart-ml-temp" class="chart"></div></div>
      <div><div class="muted small">Lượng mưa ngày (mm)</div>
        ${legend([["Đã đo", series(1), "box"], ["Open-Meteo NWP", series(3), "box"]])}
        <div id="chart-ml-rain" class="chart"></div></div>
    </div>
    <details style="margin-top:1rem"><summary>Dữ liệu đầu vào của mô hình (ngày gần nhất: ${ddmm(o.date)})</summary>
      <p class="small">Nhiệt độ TB ${fmt.num(o.temp)}°C · Độ ẩm ${Math.round(o.humidity)}% · Mưa ${fmt.num(o.precip)} mm ·
        Gió ${Math.round(o.wind_speed)} km/h · Áp suất ${Math.round(o.pressure)} hPa. ERA5 đến ${ddmm(ml.era5_end)}.</p>${biasText}
    </details>`;
  drawMLCharts(ml);
}

const signed = (v, unit, d = 1) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(d)}${unit}`;

function drawMLCharts(ml) {
  const hx = ml.history.map((h) => h.date);
  const last = ml.history.at(-1);
  const days = ml.days;
  const hasNwp = days.some((d) => d.nwp_temp != null);
  plot(document.getElementById("chart-ml-temp"), () => {
    const data = [
      { x: hx, y: ml.history.map((h) => h.temp), name: "Đã đo", mode: "lines+markers",
        line: { color: series(1), width: 2 }, marker: { size: 8, line: { color: baseSurface(), width: 2 } } },
      { x: [last.date, ...days.map((d) => d.date)], y: [last.temp, ...days.map((d) => d.temp)], name: "Mô hình ML",
        mode: "lines+markers", line: { color: series(2), width: 2, dash: "dash" }, marker: { size: 8, line: { color: baseSurface(), width: 2 } } },
    ];
    if (hasNwp) {
      data.push({ x: days.map((d) => d.date), y: days.map((d) => d.nwp_temp), name: "Open-Meteo NWP", mode: "lines+markers",
        line: { color: series(3), width: 2, dash: "dot" }, marker: { size: 8, line: { color: baseSurface(), width: 2 } } });
    }
    for (const t of data) t.hovertemplate = "%{y:.1f} °C";
    return { data, layout: baseLayout({ xaxis: { tickformat: "%d/%m" }, yaxis: { ticksuffix: "°" } }) };
  });
  plot(document.getElementById("chart-ml-rain"), () => {
    const data = [{ x: hx, y: ml.history.map((h) => h.precip), name: "Đã đo", type: "bar",
      marker: { color: series(1), cornerradius: 4 }, hovertemplate: "%{y:.1f} mm" }];
    if (hasNwp) {
      data.push({ x: days.map((d) => d.date), y: days.map((d) => d.nwp_precip), name: "Open-Meteo NWP", type: "bar",
        marker: { color: series(3), cornerradius: 4 }, hovertemplate: "%{y:.1f} mm" });
    }
    return { data, layout: baseLayout({ xaxis: { tickformat: "%d/%m" }, yaxis: { rangemode: "tozero" }, bargap: 0.3, barmode: "overlay" }) };
  });
}

const baseSurface = () => getComputedStyle(document.documentElement).getPropertyValue("--surface").trim();

// ---- Boot --------------------------------------------------------------------------------------------------------

setNavActive();
initSearch();
window.addEventListener("placechange", (e) => load(e.detail));
currentPlace()
  .then(load)
  .catch((err) => ($("now").innerHTML = `<div class="notice error">${esc(err.message)}</div>`));
