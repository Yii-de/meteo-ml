// Benchmark page: the Design-period leaderboard of every source, by city and lead time.
import {
  api, baseLayout, css, currentCity, esc, fmt, legend, plot, renderCityChips, setNavActive, sourceColor,
} from "./common.js";

const $ = (id) => document.getElementById(id);
const METRIC = {
  temp: { col: "crps_skill", label: "CRPS skill (nhiệt độ)", help: "1 − CRPS / CRPS của trung bình NWP thô" },
  rain: { col: "bss", label: "Brier skill (mưa)", help: "1 − Brier / Brier của trung bình NWP thô" },
};
const state = { task: "temp" };
let city;
let board;

// Diverging cell colour: blue when better than the raw NWP mean, red when worse, grey around zero.
function heat(v) {
  if (v == null) return "";
  const t = Math.max(-1, Math.min(1, v / 0.6));
  const pole = t >= 0 ? "var(--div-pos)" : "var(--div-neg)";
  return `background: color-mix(in oklab, ${pole} ${Math.round(Math.abs(t) * 55)}%, var(--div-mid))`;
}

function render() {
  const rows = board.rows.filter((r) => r.city === city.key);
  const { col, label, help } = METRIC[state.task];
  if (!rows.length) {
    $("content").innerHTML = `<div class="notice">Chưa có kết quả cho ${esc(city.name)}.</div>`;
    return;
  }
  const leads = [...new Set(rows.map((r) => r.horizon))].sort((a, b) => a - b);
  const known = new Map(board.sources.map((s) => [s.key, s]));
  const present = new Set(rows.map((r) => r.source));
  // Sources in the leaderboard without display metadata still get a row (named by their key), after the known ones.
  for (const k of present) if (!known.has(k)) known.set(k, { key: k, name: k, kind: "other" });
  const order = [...known.keys()].filter((k) => present.has(k));
  const at = (src, h) => rows.find((r) => r.source === src && r.horizon === h);
  // Rank by the metric on screen (the CSV rank follows CRPS skill only): 1 + sources with a strictly higher skill.
  const rankOf = (src, h) => {
    const v = at(src, h)?.[col];
    return v == null ? null : 1 + rows.filter((r) => r.horizon === h && r[col] != null && r[col] > v).length;
  };
  const blendFirst = leads.filter((h) => rankOf("blend", h) === 1).length;
  const skill = leads.map((h) => at("blend", h)?.[col]).filter((v) => v != null);
  const cover = leads.map((h) => at("blend", h)?.cover80).filter((v) => v != null);

  const kinds = { blend: "bộ trộn", physics: "vật lý", ai: "AI", foundation: "foundation", reference: "tham chiếu", baseline: "baseline" };
  const table = `<div class="table-wrap"><table>
    <thead><tr><th>Nguồn</th>${leads.map((h) => `<th>trước ${h} ngày</th>`).join("")}<th><abbr title="Số ngày được chấm ở lead 1">n</abbr></th></tr></thead>
    <tbody>${order.map((k) => {
      const s = known.get(k);
      return `<tr class="${k === "blend" ? "blend" : s.kind === "reference" || s.kind === "baseline" ? "ref" : ""}">
        <td>${esc(s.name)}<span class="kind">${kinds[s.kind] ?? ""}</span></td>
        ${leads.map((h) => {
          const r = at(k, h);
          const v = r?.[col];
          return `<td class="heat" style="${heat(v)}" title="${r ? `hạng ${rankOf(k, h) ?? "–"} · MAE ${fmt.num(r.mae, 2)}° · Brier ${fmt.num(r.brier, 3)}` : ""}">${fmt.signed(v)}</td>`;
        }).join("")}
        <td class="muted">${at(k, leads[0])?.n ?? "–"}</td></tr>`;
    }).join("")}</tbody></table></div>
    <div class="scale"><span>kém hơn</span><span class="ramp"></span><span>tốt hơn trung bình NWP thô</span></div>`;

  const meta = board.meta ?? {};
  $("content").innerHTML = `
    <div class="kpis">
      <div class="kpi"><div class="k">Bộ trộn đứng đầu</div><div class="v">${blendFirst}/${leads.length}</div><div class="d">số lead mà bộ trộn có skill cao nhất</div></div>
      <div class="kpi"><div class="k">Skill của bộ trộn</div><div class="v">${skill.length ? `${fmt.signed(Math.min(...skill))} → ${fmt.signed(Math.max(...skill))}` : "–"}</div><div class="d">${esc(label)}, thấp nhất → cao nhất</div></div>
      <div class="kpi"><div class="k">Khoảng 80% của bộ trộn</div><div class="v">${cover.length ? `${fmt.pct(Math.min(...cover))}–${fmt.pct(Math.max(...cover))}` : "–"}</div><div class="d">tỷ lệ ngày nằm trong khoảng (lý tưởng 80%)</div></div>
      <div class="kpi"><div class="k">Giai đoạn chấm điểm</div><div class="v">Design</div>
        <div class="d">trước ${esc(meta.blend_design_end ?? meta.holdout_start ?? "")} · commit ${esc((meta.git_commit ?? "").slice(0, 7))}</div></div>
    </div>
    <h3 style="margin:1.2rem 0 .5rem">${esc(label)} theo lead</h3>
    <div class="muted small" style="margin-bottom:.5rem">${esc(help)}. Mỗi nguồn được chấm trên đúng các ngày nó có dự báo (cột n).</div>
    ${table}
    <h3 style="margin:1.4rem 0 .5rem">Skill giảm dần theo lead</h3>
    <div id="legend-skill"></div><div id="chart-skill" class="chart"></div>`;
  drawSkill(order, known, leads, at, col);
}

function drawSkill(order, known, leads, at, col) {
  const shown = order.filter((k) => !["nwp_mean", "climatology"].includes(k));
  const highlight = ["blend", "ecmwf_ifs", "chronos"].filter((k) => shown.includes(k));
  $("legend-skill").innerHTML = legend([
    ...highlight.map((k) => [known.get(k).name, sourceColor(k)]),
    ["Các nguồn khác", sourceColor("gfs")],
    ["Trung bình NWP thô (= 0)", css("--axis"), "dash"],
  ]);
  plot($("chart-skill"), () => ({
    data: [...shown.filter((k) => !highlight.includes(k)), ...highlight].map((k) => {
      const hi = highlight.includes(k);
      return {
        x: leads, y: leads.map((h) => at(k, h)?.[col] ?? null), name: known.get(k).name, mode: "lines+markers",
        line: { color: sourceColor(k), width: hi ? 2.5 : 1 }, opacity: hi ? 1 : 0.6,
        marker: { size: hi ? 8 : 5, color: sourceColor(k), line: { color: css("--surface"), width: 2 } },
        hovertemplate: `${known.get(k).name}: %{y:+.2f}<extra></extra>`,
      };
    }),
    layout: baseLayout({
      height: 300,
      hovermode: "closest",
      xaxis: { title: { text: "Dự báo trước (ngày)" }, tickvals: leads, dtick: 1 },
      yaxis: { zeroline: true, zerolinecolor: css("--axis"), zerolinewidth: 1.5 },
    }),
  }));
}

function segment() {
  const el = $("task");
  const sync = () => el.querySelectorAll("button").forEach((b) => b.classList.toggle("active", b.dataset.v === state.task));
  el.onclick = (e) => {
    const b = e.target.closest("button");
    if (!b || b.dataset.v === state.task) return;
    state.task = b.dataset.v;
    sync();
    if (board) render();
  };
  sync();
}

async function boot() {
  setNavActive();
  segment();
  city = await currentCity();
  await renderCityChips($("cities"), city);
  board = await api("/api/benchmark");
  render();
}
window.addEventListener("citychange", async (e) => {
  city = e.detail;
  await renderCityChips($("cities"), city);
  if (board) render();
});
boot().catch((err) => ($("content").innerHTML = `<div class="notice error">${esc(err.message)}</div>`));
