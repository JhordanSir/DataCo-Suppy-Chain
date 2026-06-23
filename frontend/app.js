/* AMLLAP — Front-end D3.js (pantalla única, 4 cuadrantes con linqueo).
   Consume la API FastAPI (src/api.py). El back-end procesa KNN; las
   visualizaciones de patrones se computan en el cliente. */

const API = "";                       // mismo origen (FastAPI sirve el estático)
const SYMBOLS = [d3.symbolCircle, d3.symbolSquare, d3.symbolDiamond,
                 d3.symbolTriangle, d3.symbolStar, d3.symbolCross, d3.symbolWye];
// Paleta categórica colorblind-safe (Okabe-Ito, sin amarillo bajo contraste).
const PALETTE = ["#56B4E9", "#009E73", "#CC79A7", "#0072B2", "#D55E00", "#E69F00"];
const LEAK_COLOR = "#e74c3c";         // rojo de alerta para la FUGA DE MARGEN
const tip = d3.select("body").append("div").attr("class", "tip");

const FEAT_ES = {
  Avg_Tariff_Rate: "Arancel", Late_Delivery_Rate: "Retraso",
  Total_Sales_Volume: "Volumen", Avg_Discount_Percent: "Descuento",
};
const featEs = f => FEAT_ES[f] || f;

const state = {
  meta: null, cells: [], clusters: [], clusterById: {}, clusterColor: {},
  selected: null, knn: new Set(), highlight: null,
  popVar: "market", phi: 0, rate: 3, useReal: true, group: "market",
  proj: "umap", colorby: "cluster",
  q1view: "latent", q2view: "detail", q3view: "population", q4view: "bars",
};

const fmtUSD = d => (d == null ? "—" : "$" + d3.format(",.2f")(d));
const fmtPct = d => (d == null ? "—" : d3.format(".1f")(d) + "%");
const clusterColor = id => state.clusterColor[id] || "#888";

async function getJSON(path) {
  const r = await fetch(API + path);
  if (!r.ok) throw new Error(path + " → " + r.status);
  return r.json();
}
function size(sel) {
  const r = sel.node().parentNode.getBoundingClientRect();
  return { w: Math.max(120, r.width), h: Math.max(120, r.height) };
}
function showTip(e, html) {
  tip.html(html).style("opacity", 1)
    .style("left", (e.pageX + 12) + "px").style("top", (e.pageY + 12) + "px");
}
function hideTip() { tip.style("opacity", 0); }

// ===========================================================================
// Leyenda de clústeres (color + símbolo + etiqueta), compartida
// ===========================================================================
function renderLegend() {
  const box = d3.select("#q1-legend").html("");
  state.clusters.forEach(c => {
    const active = state.highlight && state.highlightCluster === c.cluster;
    const item = box.append("span")
      .attr("class", "leg-item" + (active ? " active" : ""))
      .on("click", () => toggleClusterHighlight(c.cluster));
    const sv = item.append("svg").attr("width", 16).attr("height", 16);
    sv.append("path")
      .attr("transform", "translate(8,8)")
      .attr("d", d3.symbol().type(SYMBOLS[c.cluster % SYMBOLS.length]).size(70)())
      .attr("fill", clusterColor(c.cluster))
      .attr("stroke", "#0f1117").attr("stroke-width", 0.6);
    const lbl = c.label.length > 32 ? c.label.slice(0, 30) + "…" : c.label;
    item.append("span").html(`${c.is_leak ? "⚠ " : ""}<b>C${c.cluster}</b> ${lbl}`);
  });
}
function toggleClusterHighlight(cl) {
  if (state.highlightCluster === cl) {
    state.highlight = null; state.highlightCluster = null;
  } else {
    state.highlightCluster = cl;
    state.highlight = new Set(state.cells.filter(c => c.cluster === cl).map(c => c.cell_id));
  }
  renderLegend(); renderQ1();
}

// ===========================================================================
// Q1 — Espacio latente / Arancel vs Margen
// ===========================================================================
let vulnColor;
function renderQ1() {
  d3.selectAll("#q1 .proj-only").style("display", state.q1view === "latent" ? null : "none");
  if (state.q1view === "tariffmargin") return renderTariffMargin();
  return renderLatent();
}

function pointFill(d) {
  return state.colorby === "vulnerability" ? vulnColor(d.vulnerability) : clusterColor(d.cluster);
}

function renderLatent() {
  const svg = d3.select("#q1-svg"); svg.selectAll("*").remove();
  const { w, h } = size(svg);
  const m = { t: 14, r: 14, b: 30, l: 40 };
  const cells = state.cells, P = state.proj;
  const ax = d => d[P + "_x"], ay = d => d[P + "_y"];
  const x = d3.scaleLinear().domain(d3.extent(cells, ax)).nice().range([m.l, w - m.r]);
  const y = d3.scaleLinear().domain(d3.extent(cells, ay)).nice().range([h - m.b, m.t]);
  const area = d3.scaleSqrt().domain(d3.extent(cells, d => d.volume)).range([20, 280]);

  svg.append("g").attr("class", "axis").attr("transform", `translate(0,${h - m.b})`).call(d3.axisBottom(x).ticks(5));
  svg.append("g").attr("class", "axis").attr("transform", `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5));

  if (P === "pca") drawPcaAnnotations(svg, x, y, w, h, m);
  else svg.append("text").attr("x", w - m.r).attr("y", m.t + 2).attr("text-anchor", "end")
    .attr("class", "note").text("UMAP: coordenadas no lineales · cercanía = comportamiento similar");

  const hl = state.highlight, sym = d3.symbol();
  svg.append("g").selectAll("path").data(cells).join("path")
    .attr("class", "pt")
    .attr("transform", d => `translate(${x(ax(d))},${y(ay(d))})`)
    .attr("d", d => sym.type(SYMBOLS[d.cluster % SYMBOLS.length]).size(area(d.volume))())
    .attr("fill", pointFill).attr("stroke", "#0f1117").attr("stroke-width", 0.6)
    .attr("opacity", d => (hl && !hl.has(d.cell_id)) ? 0.1 : 0.92)
    .on("mousemove", (e, d) => showTip(e, cellTip(d)))
    .on("mouseleave", hideTip)
    .on("click", (e, d) => { e.stopPropagation(); selectCell(d.cell_id); });

  drawSelectionRings(svg, x, y, ax, ay);
  svg.on("click", () => clearSelection());
  updateSepIndicator();
  d3.select("#q1-cap").html(
    state.colorby === "cluster"
      ? "Color = clúster (ver leyenda) · tamaño = volumen · clic en un punto: vecinos KNN + ficha."
      : "Color = vulnerabilidad (rojo = más erosión) · forma = clúster · clic: vecinos KNN + ficha.");
}

function drawPcaAnnotations(svg, x, y, w, h, m) {
  const a = (state.meta && state.meta.pca_axis) || {};
  const xN = featEs(a.x || "PC1"), yN = featEs(a.y || "PC2");
  const xHighRight = (a.x_sign ?? 1) >= 0, yHighTop = (a.y_sign ?? 1) >= 0;
  // Rótulos de eje interpretables.
  svg.append("text").attr("x", w - m.r).attr("y", h - 8).attr("text-anchor", "end")
    .attr("class", "axis-lbl").text(`PC1 ≈ ${xN} ${xHighRight ? "→" : "←"}`);
  svg.append("text").attr("transform", `translate(${m.l - 28},${m.t + 6}) rotate(-90)`)
    .attr("class", "axis-lbl").text(`PC2 ≈ ${yN} ${yHighTop ? "↑" : "↓"}`);
  // 4 anotaciones de cuadrante (asume mayor arancel/retraso = peor).
  const cx = (x.range()[0] + x.range()[1]) / 2, cy = (y.range()[0] + y.range()[1]) / 2;
  const corners = [
    { px: x.range()[1], py: y.range()[1], xa: "right", ya: "top", xHigh: xHighRight, yHigh: yHighTop },
    { px: x.range()[0], py: y.range()[1], xa: "left", ya: "top", xHigh: !xHighRight, yHigh: yHighTop },
    { px: x.range()[1], py: y.range()[0], xa: "right", ya: "bottom", xHigh: xHighRight, yHigh: !yHighTop },
    { px: x.range()[0], py: y.range()[0], xa: "left", ya: "bottom", xHigh: !xHighRight, yHigh: !yHighTop },
  ];
  // crosshair tenue
  svg.append("line").attr("x1", cx).attr("x2", cx).attr("y1", y.range()[1]).attr("y2", y.range()[0])
    .attr("class", "crosshair");
  svg.append("line").attr("x1", x.range()[0]).attr("x2", x.range()[1]).attr("y1", cy).attr("y2", cy)
    .attr("class", "crosshair");
  corners.forEach(c => {
    let tag = "";
    if (c.xHigh && c.yHigh) tag = " → VULNERABLE";
    else if (!c.xHigh && !c.yHigh) tag = " → SANO";
    const txt = `${xN} ${c.xHigh ? "alto" : "bajo"} + ${yN} ${c.yHigh ? "alto" : "bajo"}${tag}`;
    svg.append("text").attr("x", c.px + (c.xa === "right" ? -6 : 6)).attr("y", c.py + (c.ya === "top" ? 14 : -8))
      .attr("text-anchor", c.xa === "right" ? "end" : "start")
      .attr("class", "quad-lbl" + (tag.includes("VULNERABLE") ? " vuln" : tag.includes("SANO") ? " sano" : ""))
      .text(txt);
  });
}

function drawSelectionRings(svg, x, y, ax, ay) {
  if (!state.selected) return;
  const byId = new Map(state.cells.map(c => [c.cell_id, c]));
  const g = svg.append("g");
  state.knn.forEach(id => {
    const d = byId.get(id); if (!d) return;
    g.append("circle").attr("cx", x(ax(d))).attr("cy", y(ay(d))).attr("r", 11)
      .attr("fill", "none").attr("stroke", "#e8d44d").attr("stroke-width", 2);
  });
  const s = byId.get(state.selected);
  if (s) g.append("circle").attr("cx", x(ax(s))).attr("cy", y(ay(s))).attr("r", 13)
    .attr("fill", "none").attr("stroke", "#00e5ff").attr("stroke-width", 2.5);
}

function cellTip(d) {
  return `<b>${d.product}</b><br>Mercado: ${d.market} · C${d.cluster}` +
    `<br>Arancel: ${fmtPct(d.tariff)} · Margen: ${fmtPct(d.margin_pct)}` +
    `<br>Vulnerabilidad: ${fmtPct(d.vulnerability)} · Vol: ${fmtUSD(d.volume)}`;
}

function updateSepIndicator() {
  const m = state.meta || {}; if (m.sil2d_pca == null) return;
  const f = v => (v == null ? "—" : v.toFixed(2));
  const tag = (n, v) => `<b style="color:${state.proj === n ? "#e8d44d" : "#8a8a9a"}">${n.toUpperCase()} ${f(v)}</b>`;
  d3.select("#q1-sep").html(`Separación 2D: ${tag("umap", m.sil2d_umap)} vs ${tag("pca", m.sil2d_pca)} (mayor = menos solape)`);
}

// --- Q1 vista: Arancel vs Margen (ejes interpretables) ---------------------
function renderTariffMargin() {
  const svg = d3.select("#q1-svg"); svg.selectAll("*").remove();
  const { w, h } = size(svg);
  const m = { t: 14, r: 14, b: 40, l: 48 };
  const cells = state.cells;
  const x = d3.scaleLinear().domain([0, d3.max(cells, d => d.tariff) * 1.05]).nice().range([m.l, w - m.r]);
  const y = d3.scaleLinear().domain(d3.extent(cells, d => d.margin_pct)).nice().range([h - m.b, m.t]);
  const area = d3.scaleSqrt().domain(d3.extent(cells, d => d.volume)).range([18, 260]);

  svg.append("g").attr("class", "axis").attr("transform", `translate(0,${h - m.b})`)
    .call(d3.axisBottom(x).ticks(6).tickFormat(d => d + "%"));
  svg.append("g").attr("class", "axis").attr("transform", `translate(${m.l},0)`)
    .call(d3.axisLeft(y).ticks(5).tickFormat(d => d + "%"));
  svg.append("text").attr("x", (w + m.l) / 2).attr("y", h - 4).attr("text-anchor", "middle")
    .attr("class", "axis-lbl").text("Arancel AHS (%)");
  svg.append("text").attr("transform", `translate(14,${(h - m.b) / 2}) rotate(-90)`)
    .attr("text-anchor", "middle").attr("class", "axis-lbl").text("Margen (%)");

  const hl = state.highlight, sym = d3.symbol();
  svg.append("g").selectAll("path").data(cells).join("path").attr("class", "pt")
    .attr("transform", d => `translate(${x(d.tariff)},${y(d.margin_pct)})`)
    .attr("d", d => sym.type(SYMBOLS[d.cluster % SYMBOLS.length]).size(area(d.volume))())
    .attr("fill", d => clusterColor(d.cluster)).attr("stroke", "#0f1117").attr("stroke-width", 0.6)
    .attr("opacity", d => (hl && !hl.has(d.cell_id)) ? 0.1 : 0.9)
    .on("mousemove", (e, d) => showTip(e, cellTip(d)))
    .on("mouseleave", hideTip)
    .on("click", (e, d) => { e.stopPropagation(); selectCell(d.cell_id); });
  drawSelectionRings(svg, x, y, d => d.tariff, d => d.margin_pct);
  svg.on("click", () => clearSelection());
  d3.select("#q1-sep").html("");
  d3.select("#q1-cap").html("Relación directa <b>arancel → margen</b> (color = clúster, tamaño = volumen). Arriba-izquierda = sano; abajo-derecha = arancel alto y margen bajo.");
}

// ===========================================================================
// Q2 — Detalle / Perfil de clúster
// ===========================================================================
function renderQ2() {
  const isProfile = state.q2view === "profile";
  d3.select("#q2-body").classed("hidden", isProfile);
  d3.select("#q2-plot").classed("hidden", !isProfile);
  if (isProfile) return renderClusterProfile();
  return renderDetail();
}

function renderDetail() {
  const box = d3.select("#q2-body");
  if (!state.selected) {
    let html = "<div>Selecciona una celda en el Espacio Latente. Resumen de segmentos:</div><table>" +
      "<tr><td class='k'>Clúster</td><td class='k'>n</td><td class='k'>Arancel</td><td class='k'>Margen</td><td class='k'>Erosión</td></tr>";
    state.clusters.forEach(c => {
      html += `<tr><td><span class="dot" style="background:${clusterColor(c.cluster)}"></span>` +
        `${c.is_leak ? "⚠️ " : ""}C${c.cluster} — ${c.label}</td>` +
        `<td class='v'>${c.n_celdas}</td><td class='v'>${fmtPct(c.tariff)}</td>` +
        `<td class='v'>${fmtPct(c.margin_pct)}</td><td class='v'>${fmtPct(c.erosion_pct)}</td></tr>`;
    });
    box.html(html + "</table>"); d3.select("#q2-cap").html(""); return;
  }
  const d = state.cells.find(c => c.cell_id === state.selected);
  const cl = state.clusterById[d.cluster] || {};
  const t = state.useReal ? d.tariff : state.rate;
  const marginPhi = d.gross_profit - (1 - state.phi) * (t / 100) * d.volume;
  const marginPhiPct = d.volume ? 100 * marginPhi / d.volume : 0;
  const buyer = d.effective_price == null ? null : d.effective_price * (1 + state.phi * t / 100);
  const knnChips = [...state.knn].map(id => {
    const n = state.cells.find(c => c.cell_id === id);
    return `<span class="chip">${n ? n.product + " · " + n.market : id}</span>`;
  }).join("");
  box.html(
    `<div class="big">${d.product}</div>` +
    `<div>Mercado <b>${d.market}</b> · <span class="dot" style="background:${clusterColor(d.cluster)}"></span>` +
    `<span class="${cl.is_leak ? "leak" : ""}">C${d.cluster} — ${cl.label || ""}</span></div><table>` +
    row("Arancel AHS", fmtPct(d.tariff), `clúster ${fmtPct(cl.tariff)}`) +
    row("Precio efectivo", fmtUSD(d.effective_price), "") +
    row(`Precio comprador (φ=${(state.phi * 100).toFixed(0)}%)`, fmtUSD(buyer), `+${(state.phi * t).toFixed(2)}%`) +
    row("Margen actual", fmtPct(d.margin_pct), `clúster ${fmtPct(cl.margin_pct)}`) +
    row("Margen escenario φ", fmtPct(marginPhiPct), marginPhi < 0 ? "⚠ pérdida" : "") +
    row("Vulnerabilidad (erosión)", fmtPct(d.vulnerability), "") +
    row("Volumen ventas", fmtUSD(d.volume), `${d.n_orders} órdenes`) +
    row("Ganancia neta", fmtUSD(d.net_gain), "") + `</table>` +
    (knnChips ? `<div class="knn">Vecinos KNN: ${knnChips}</div>` : ""));
  d3.select("#q2-cap").html("");
}
function row(k, v, extra) {
  return `<tr><td class="k">${k}</td><td class="v">${v}</td><td class="k">${extra || ""}</td></tr>`;
}

// --- Perfil de clúster: heatmap clúster × features (z-score) ----------------
const PROFILE_FEATS = [
  ["Arancel", "tariff", "%"], ["Retraso", "late_rate", "p"], ["Descuento", "discount", "p"],
  ["Volumen", "volume", "$"], ["Margen", "margin_pct", "%"], ["Erosión", "vulnerability", "%"],
];
function fmtFeat(v, kind) {
  if (kind === "%") return v.toFixed(1) + "%";
  if (kind === "p") return (v * 100).toFixed(0) + "%";
  if (kind === "$") return Math.abs(v) >= 1e3 ? "$" + (v / 1e3).toFixed(0) + "K" : "$" + v.toFixed(0);
  return v.toFixed(2);
}
function renderClusterProfile() {
  const svg = d3.select("#q2-svg"); svg.selectAll("*").remove();
  const { w, h } = size(svg);
  const m = { t: 18, r: 12, b: 24, l: 150 };
  const clusters = state.clusters.map(c => c.cluster);
  // medias por clúster desde las celdas
  const means = {};
  clusters.forEach(cl => {
    const cc = state.cells.filter(c => c.cluster === cl);
    means[cl] = {};
    PROFILE_FEATS.forEach(([, key]) => means[cl][key] = d3.mean(cc, c => c[key]));
  });
  // z-score por columna
  const z = {};
  PROFILE_FEATS.forEach(([, key]) => {
    const vals = clusters.map(cl => means[cl][key]);
    const mu = d3.mean(vals), sd = d3.deviation(vals) || 1;
    z[key] = {}; clusters.forEach(cl => z[key][cl] = (means[cl][key] - mu) / sd);
  });
  const x = d3.scaleBand().domain(PROFILE_FEATS.map(f => f[0])).range([m.l, w - m.r]).padding(0.05);
  const y = d3.scaleBand().domain(clusters).range([m.t, h - m.b]).padding(0.08);
  const color = d3.scaleSequential(d3.interpolateRdBu).domain([2.2, -2.2]);

  // encabezados de columna
  svg.append("g").selectAll("text").data(PROFILE_FEATS).join("text")
    .attr("x", f => x(f[0]) + x.bandwidth() / 2).attr("y", m.t - 6)
    .attr("text-anchor", "middle").attr("class", "hm-head").text(f => f[0]);
  // filas: etiqueta de clúster
  svg.append("g").selectAll("text").data(state.clusters).join("text")
    .attr("x", m.l - 8).attr("y", c => y(c.cluster) + y.bandwidth() / 2)
    .attr("text-anchor", "end").attr("dominant-baseline", "middle")
    .attr("class", "hm-row").attr("fill", c => clusterColor(c.cluster))
    .text(c => `${c.is_leak ? "⚠ " : ""}C${c.cluster} ${c.label.slice(0, 18)}`);
  // celdas
  const rows = svg.append("g");
  clusters.forEach(cl => PROFILE_FEATS.forEach(([lbl, key, kind]) => {
    rows.append("rect").attr("x", x(lbl)).attr("y", y(cl)).attr("width", x.bandwidth()).attr("height", y.bandwidth())
      .attr("fill", color(z[key][cl])).attr("stroke", "#0f1117")
      .on("mousemove", (e) => showTip(e, `<b>C${cl} · ${lbl}</b><br>valor: ${fmtFeat(means[cl][key], kind)}<br>z = ${z[key][cl].toFixed(2)}`))
      .on("mouseleave", hideTip);
    rows.append("text").attr("x", x(lbl) + x.bandwidth() / 2).attr("y", y(cl) + y.bandwidth() / 2)
      .attr("text-anchor", "middle").attr("dominant-baseline", "middle").attr("class", "hm-val")
      .text(fmtFeat(means[cl][key], kind));
  }));
  d3.select("#q2-cap").html("<b>Firma de cada segmento</b>: color = z-score entre clústeres (rojo = alto, azul = bajo). Revela qué hace distinto a cada grupo.");
}

// ===========================================================================
// Q3 — Población / Correlación
// ===========================================================================
async function renderQ3() {
  const isCorr = state.q3view === "correlation";
  d3.selectAll("#q3 .pop-only").style("display", isCorr ? "none" : null);
  if (isCorr) return renderCorrelation();
  return renderPopulation();
}

async function renderPopulation() {
  const data = await getJSON(`/api/population?var=${state.popVar}`);
  const bins = data.bins;
  const svg = d3.select("#q3-svg"); svg.selectAll("*").remove();
  const { w, h } = size(svg); const m = { t: 14, r: 10, b: 46, l: 40 };
  const x = d3.scaleBand().domain(bins.map(b => b.label)).range([m.l, w - m.r]).padding(0.2);
  const y = d3.scaleLinear().domain([0, d3.max(bins, b => b.count)]).nice().range([h - m.b, m.t]);
  svg.append("g").attr("class", "axis").attr("transform", `translate(0,${h - m.b})`)
    .call(d3.axisBottom(x)).selectAll("text").attr("transform", "rotate(-25)").style("text-anchor", "end");
  svg.append("g").attr("class", "axis").attr("transform", `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(4));
  const active = state.highlight;
  const isActive = b => active && b.cell_ids.every(id => active.has(id)) && b.cell_ids.length === active.size;
  // color por clúster cuando la variable es "cluster"
  const barFill = b => {
    if (isActive(b)) return "#e8d44d";
    if (state.popVar === "cluster") { const id = +String(b.label).replace("C", ""); return clusterColor(id); }
    return "#2e5fa3";
  };
  svg.append("g").selectAll("rect").data(bins).join("rect").attr("class", "bar")
    .attr("x", b => x(b.label)).attr("width", x.bandwidth())
    .attr("y", b => y(b.count)).attr("height", b => y(0) - y(b.count)).attr("fill", barFill)
    .on("mousemove", (e, b) => showTip(e, `<b>${b.label}</b><br>${b.count} celdas`))
    .on("mouseleave", hideTip)
    .on("click", (e, b) => {
      e.stopPropagation();
      if (isActive(b)) { state.highlight = null; state.highlightCluster = null; d3.select("#q3-cap").text(""); }
      else {
        state.highlight = new Set(b.cell_ids); state.highlightCluster = null;
        d3.select("#q3-cap").text(`Resaltando ${b.cell_ids.length} celdas de «${b.label}» en el mapa →`);
      }
      renderLegend(); renderQ1();
    });
  svg.append("text").attr("x", m.l).attr("y", m.t - 2).attr("class", "note").text("nº de celdas producto×mercado");
}

// --- Correlación (Pearson sobre las celdas, en cliente) --------------------
const CORR_VARS = [["Arancel", "tariff"], ["Retraso", "late_rate"], ["Descuento", "discount"],
  ["Volumen", "volume"], ["Margen", "margin_pct"], ["Vulnerab.", "vulnerability"]];
function pearson(a, b) {
  const ma = d3.mean(a), mb = d3.mean(b); let n = 0, da = 0, db = 0;
  for (let i = 0; i < a.length; i++) { const x = a[i] - ma, y = b[i] - mb; n += x * y; da += x * x; db += y * y; }
  return (da && db) ? n / Math.sqrt(da * db) : 0;
}
function renderCorrelation() {
  const svg = d3.select("#q3-svg"); svg.selectAll("*").remove();
  const { w, h } = size(svg); const m = { t: 20, r: 12, b: 70, l: 80 };
  const cols = CORR_VARS.map(v => state.cells.map(c => c[v[1]]));
  const labels = CORR_VARS.map(v => v[0]);
  const x = d3.scaleBand().domain(labels).range([m.l, w - m.r]).padding(0.04);
  const y = d3.scaleBand().domain(labels).range([m.t, h - m.b]).padding(0.04);
  const color = d3.scaleSequential(d3.interpolateRdBu).domain([1, -1]);
  svg.append("g").selectAll("text").data(labels).join("text")
    .attr("x", l => x(l) + x.bandwidth() / 2).attr("y", h - m.b + 14)
    .attr("text-anchor", "end").attr("transform", l => `rotate(-35,${x(l) + x.bandwidth() / 2},${h - m.b + 14})`)
    .attr("class", "hm-head").text(l => l);
  svg.append("g").selectAll("text").data(labels).join("text")
    .attr("x", m.l - 6).attr("y", l => y(l) + y.bandwidth() / 2).attr("text-anchor", "end")
    .attr("dominant-baseline", "middle").attr("class", "hm-head").text(l => l);
  const g = svg.append("g");
  labels.forEach((li, i) => labels.forEach((lj, j) => {
    const r = pearson(cols[i], cols[j]);
    g.append("rect").attr("x", x(lj)).attr("y", y(li)).attr("width", x.bandwidth()).attr("height", y.bandwidth())
      .attr("fill", color(r)).attr("stroke", "#0f1117")
      .on("mousemove", (e) => showTip(e, `<b>${li} ↔ ${lj}</b><br>r = ${r.toFixed(2)}`))
      .on("mouseleave", hideTip);
    g.append("text").attr("x", x(lj) + x.bandwidth() / 2).attr("y", y(li) + y.bandwidth() / 2)
      .attr("text-anchor", "middle").attr("dominant-baseline", "middle").attr("class", "hm-val")
      .text(r.toFixed(2));
  }));
  d3.select("#q3-cap").html("<b>Correlación de Pearson</b> entre variables (rojo = +1, azul = −1). Revela qué se mueve junto.");
}

// ===========================================================================
// Q4 — Barras (real vs φ) / Curva pass-through
// ===========================================================================
async function renderQ4() {
  if (state.q4view === "curve") return renderPassthroughCurve();
  return renderScenarioBars();
}

async function renderScenarioBars() {
  const q = new URLSearchParams({ phi: state.phi, group: state.group });
  if (!state.useReal) q.set("rate", state.rate);
  const data = await getJSON(`/api/scenario?${q.toString()}`);
  let segs = data.segments; if (segs.length > 14) segs = segs.slice(0, 14);
  const svg = d3.select("#q4-svg"); svg.selectAll("*").remove();
  const { w, h } = size(svg); const m = { t: 12, r: 12, b: 60, l: 44 };
  const x0 = d3.scaleBand().domain(segs.map(s => s.segment)).range([m.l, w - m.r]).padding(0.25);
  const x1 = d3.scaleBand().domain(["real", "phi"]).range([0, x0.bandwidth()]).padding(0.1);
  const yvals = segs.flatMap(s => [s.margin_pct_real, s.margin_pct_phi, 0]);
  const y = d3.scaleLinear().domain([d3.min(yvals), d3.max(yvals)]).nice().range([h - m.b, m.t]);
  svg.append("g").attr("class", "axis").attr("transform", `translate(0,${y(0)})`).call(d3.axisBottom(x0).tickSize(0))
    .selectAll("text").attr("y", h - m.b - y(0) + 10).attr("transform", "rotate(-25)").style("text-anchor", "end");
  svg.append("g").attr("class", "axis").attr("transform", `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5).tickFormat(d => d + "%"));
  const g = svg.append("g").selectAll("g").data(segs).join("g").attr("transform", s => `translate(${x0(s.segment)},0)`);
  g.append("rect").attr("x", x1("real")).attr("width", x1.bandwidth())
    .attr("y", s => Math.min(y(s.margin_pct_real), y(0))).attr("height", s => Math.abs(y(s.margin_pct_real) - y(0)))
    .attr("fill", "#94a3b8").on("mousemove", (e, s) => showTip(e, tipScenario(s))).on("mouseleave", hideTip);
  g.append("rect").attr("x", x1("phi")).attr("width", x1.bandwidth())
    .attr("y", s => Math.min(y(s.margin_pct_phi), y(0))).attr("height", s => Math.abs(y(s.margin_pct_phi) - y(0)))
    .attr("fill", s => s.margin_pct_phi < 0 ? "#e74c3c" : "#27ae60")
    .on("mousemove", (e, s) => showTip(e, tipScenario(s))).on("mouseleave", hideTip);
  svg.append("line").attr("x1", m.l).attr("x2", w - m.r).attr("y1", y(0)).attr("y2", y(0))
    .attr("stroke", "#e74c3c").attr("stroke-dasharray", "4 3").attr("opacity", 0.6);
  const buyer = segs.length ? segs[0].buyer_price_increase_pct : 0;
  d3.select("#q4-cap").html(`Gris = margen real (φ=0, absorción). Color = margen bajo φ=${(state.phi * 100).toFixed(0)}% (rojo = pérdida). ↑ precio comprador ≈ +${buyer.toFixed(2)}%.`);
}
function tipScenario(s) {
  return `<b>${s.segment}</b><br>Margen real: ${fmtPct(s.margin_pct_real)}<br>Margen φ: ${fmtPct(s.margin_pct_phi)}` +
    `<br>Arancel medio: ${fmtPct(s.mean_tariff)}<br>Precio comprador: ${fmtUSD(s.buyer_price)}<br>En pérdida: ${s.n_negative}/${s.n_cells}`;
}

// --- Curva pass-through: margen vs φ por segmento + punto de equilibrio -----
function segmentKey(c) {
  return state.group === "cluster" ? `C${c.cluster}` : state.group === "product" ? c.product : c.market;
}
function renderPassthroughCurve() {
  const svg = d3.select("#q4-svg"); svg.selectAll("*").remove();
  const { w, h } = size(svg); const m = { t: 14, r: 90, b: 40, l: 44 };
  // agrega por segmento: gross, cost(=t/100*vol), vol
  const segs = {};
  state.cells.forEach(c => {
    const k = segmentKey(c); const t = state.useReal ? c.tariff : state.rate;
    const s = segs[k] || (segs[k] = { k, gross: 0, cost: 0, vol: 0, cluster: c.cluster });
    s.gross += c.gross_profit; s.cost += (t / 100) * c.volume; s.vol += c.volume;
  });
  let arr = Object.values(segs).filter(s => s.vol > 0);
  // a + b*phi  (a = margen φ=0, b = pendiente)
  arr.forEach(s => { s.a = 100 * (s.gross - s.cost) / s.vol; s.b = 100 * s.cost / s.vol; });
  arr.sort((p, q) => p.a - q.a);                       // más vulnerable primero
  if (arr.length > 8) arr = arr.slice(0, 8);
  const target = d3.max(arr, s => s.a);                // margen del segmento más sano (φ=0)
  const color = (state.group === "cluster")
    ? (s => clusterColor(s.cluster))
    : d3.scaleOrdinal(arr.map(s => s.k), d3.schemeTableau10);
  const segColor = s => (state.group === "cluster") ? clusterColor(s.cluster) : color(s.k);

  const x = d3.scaleLinear().domain([0, 1]).range([m.l, w - m.r]);
  const ymin = d3.min(arr, s => s.a), ymax = d3.max(arr, s => s.a + s.b);
  const y = d3.scaleLinear().domain([Math.min(ymin, 0), ymax]).nice().range([h - m.b, m.t]);
  svg.append("g").attr("class", "axis").attr("transform", `translate(0,${h - m.b})`)
    .call(d3.axisBottom(x).ticks(5).tickFormat(d3.format(".0%")));
  svg.append("g").attr("class", "axis").attr("transform", `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5).tickFormat(d => d + "%"));
  svg.append("text").attr("x", (w + m.l) / 2).attr("y", h - 4).attr("text-anchor", "middle").attr("class", "axis-lbl").text("Traspaso φ");
  // línea objetivo (margen del segmento más sano)
  svg.append("line").attr("x1", m.l).attr("x2", w - m.r).attr("y1", y(target)).attr("y2", y(target))
    .attr("stroke", "#e8d44d").attr("stroke-dasharray", "5 3").attr("opacity", 0.7);
  svg.append("text").attr("x", w - m.r).attr("y", y(target) - 4).attr("text-anchor", "end").attr("class", "note")
    .style("fill", "#e8d44d").text(`objetivo ${target.toFixed(1)}%`);

  const line = d3.line().x(d => x(d.phi)).y(d => y(d.m));
  arr.forEach(s => {
    const pts = d3.range(0, 1.001, 0.1).map(p => ({ phi: p, m: s.a + s.b * p }));
    svg.append("path").datum(pts).attr("fill", "none").attr("stroke", segColor(s)).attr("stroke-width", 2.2).attr("d", line);
    // punto de equilibrio: phi* para alcanzar el objetivo
    const phiStar = s.b > 1e-9 ? Math.min(1, Math.max(0, (target - s.a) / s.b)) : 0;
    svg.append("circle").attr("cx", x(phiStar)).attr("cy", y(target)).attr("r", 4).attr("fill", segColor(s))
      .on("mousemove", (e) => showTip(e, `<b>${s.k}</b><br>margen φ=0: ${s.a.toFixed(1)}%<br>requiere φ=${(phiStar * 100).toFixed(0)}% para ${target.toFixed(1)}%`))
      .on("mouseleave", hideTip);
    // etiqueta al final de la línea
    svg.append("text").attr("x", x(1) + 4).attr("y", y(s.a + s.b)).attr("dominant-baseline", "middle")
      .attr("class", "note").style("fill", segColor(s)).text(s.k.slice(0, 12));
  });
  d3.select("#q4-cap").html("<b>Curva margen vs φ</b> por segmento. La línea dorada = margen del segmento más sano; el punto sobre ella = el <b>φ que cada segmento necesita</b> para igualarlo (más a la derecha = más traspaso requerido).");
}

// ===========================================================================
// Interacción / linqueo
// ===========================================================================
async function selectCell(cellId) {
  state.selected = cellId;
  try {
    const r = await getJSON(`/api/knn?cell_id=${encodeURIComponent(cellId)}&k=5`);
    state.knn = new Set(r.neighbors.map(n => n.cell_id));
  } catch { state.knn = new Set(); }
  renderQ1(); if (state.q2view === "detail") renderQ2();
}
function clearSelection() {
  if (!state.selected) return;
  state.selected = null; state.knn = new Set();
  renderQ1(); if (state.q2view === "detail") renderQ2();
}

// ===========================================================================
function wireControls() {
  d3.select("#q1-view").on("change", function () { state.q1view = this.value; renderQ1(); });
  d3.selectAll('input[name="proj"]').on("change", function () { state.proj = this.value; renderQ1(); });
  d3.select("#colorby").on("change", function () { state.colorby = this.value; renderQ1(); });
  d3.select("#q2-view").on("change", function () { state.q2view = this.value; renderQ2(); });
  d3.select("#q3-view").on("change", function () { state.q3view = this.value; renderQ3(); });
  d3.select("#q4-view").on("change", function () { state.q4view = this.value; renderQ4(); });
  d3.selectAll('input[name="popvar"]').on("change", function () { state.popVar = this.value; renderQ3(); });
  d3.select("#phi").on("input", function () {
    state.phi = +this.value / 100; d3.select("#phi-val").text(this.value + "%");
    renderQ4(); if (state.q2view === "detail") renderQ2();
  });
  d3.select("#rate").on("input", function () {
    state.rate = +this.value; d3.select("#rate-val").text(this.value + "%");
    if (!state.useReal) { renderQ4(); if (state.q2view === "detail") renderQ2(); }
  });
  d3.select("#useReal").on("change", function () { state.useReal = this.checked; renderQ4(); renderQ2(); });
  d3.select("#group").on("change", function () { state.group = this.value; renderQ4(); });
  window.addEventListener("resize", () => { renderQ1(); renderQ3(); renderQ4(); if (state.q2view === "profile") renderQ2(); });
}

async function init() {
  try {
    const [meta, cells, clusters] = await Promise.all([
      getJSON("/api/meta"), getJSON("/api/latent"), getJSON("/api/clusters"),
    ]);
    state.meta = meta; state.cells = cells; state.clusters = clusters;
    state.clusterById = Object.fromEntries(clusters.map(c => [c.cluster, c]));
    // color por clúster: FUGA DE MARGEN en rojo de alerta; resto, paleta.
    let pi = 0;
    clusters.forEach(c => { state.clusterColor[c.cluster] = c.is_leak ? LEAK_COLOR : PALETTE[pi++ % PALETTE.length]; });
    vulnColor = d3.scaleSequential(d3.interpolateReds).domain(d3.extent(cells, d => d.vulnerability));
    d3.select("#meta").text(
      `${meta.n_cells} celdas (${meta.n_products} productos) · PCA ${(meta.pca_var_sum * 100).toFixed(1)}% var · silueta ${meta.silhouette.toFixed(3)} · k=${meta.k}`);
    renderLegend(); wireControls();
    renderQ1(); renderQ2(); await renderQ3(); await renderQ4();
  } catch (err) {
    d3.select("#meta").text("Error: " + err.message);
    d3.select("#q1-svg").append("text").attr("x", 20).attr("y", 40).attr("fill", "#e74c3c")
      .text("No se pudo cargar la API. ¿Ejecutaste `python -m src.tool_data` y uvicorn?");
  }
}

init();
