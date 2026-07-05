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
  proj: "pca", colorby: "cluster",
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
    .attr("class", "note").text("UMAP: coordenadas abstractas · cercanía = comportamiento similar");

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
  const base = state.colorby === "cluster"
    ? "Color = clúster (ver leyenda) · tamaño = volumen · clic: vecinos KNN + ficha."
    : "Color = vulnerabilidad (rojo = más erosión) · forma = clúster · clic: vecinos KNN + ficha.";
  let quadNote = "";
  if (P === "pca") {
    const a = (state.meta && state.meta.pca_axis) || {};
    const xN = featEs(a.x || "PC1"), yN = featEs(a.y || "PC2");
    quadNote = ` · <b>las líneas en 0 dividen 4 cuadrantes:</b> ↗ ${xN} alto + ${yN} alto = ` +
      `<b style="color:#e74c3c">VULNERABLE</b>; ↙ ambos bajos = <b style="color:#27ae60">SANO</b>.`;
  }
  d3.select("#q1-cap").html(base + quadNote);
}

function drawPcaAnnotations(svg, x, y, w, h, m) {
  const a = (state.meta && state.meta.pca_axis) || {};
  const xN = featEs(a.x || "PC1"), yN = featEs(a.y || "PC2");
  const xHighRight = (a.x_sign ?? 1) >= 0, yHighTop = (a.y_sign ?? 1) >= 0;
  const xL = x.range()[0], xR = x.range()[1], yB = y.range()[0], yT = y.range()[1];
  // Líneas divisorias EXACTAS en x=0 e y=0 (PCA centra los datos → 0 está dentro
  // del dominio). Dividen el plano en los 4 cuadrantes.
  const x0 = Math.max(xL, Math.min(xR, x(0)));
  const y0 = Math.max(yT, Math.min(yB, y(0)));
  svg.append("line").attr("class", "zeroline").attr("x1", x0).attr("x2", x0).attr("y1", yT).attr("y2", yB);
  svg.append("line").attr("class", "zeroline").attr("x1", xL).attr("x2", xR).attr("y1", y0).attr("y2", y0);
  svg.append("text").attr("class", "zerolbl").attr("x", x0 + 3).attr("y", y0 - 3).text("(0,0)");
  // Rótulos de eje interpretables.
  svg.append("text").attr("x", xR).attr("y", yB - 6).attr("text-anchor", "end")
    .attr("class", "axis-lbl").text(`PC1 ≈ ${xN} ${xHighRight ? "→" : "←"}`);
  svg.append("text").attr("transform", `translate(${xL - 28},${yT + 6}) rotate(-90)`)
    .attr("class", "axis-lbl").text(`PC2 ≈ ${yN} ${yHighTop ? "↑" : "↓"}`);
  // Etiqueta de qué significa cada cuadrante (en la esquina, con halo legible).
  const corners = [
    { px: xR - 6, py: yT + 13, xa: "end", xHigh: xHighRight, yHigh: yHighTop },
    { px: xL + 6, py: yT + 13, xa: "start", xHigh: !xHighRight, yHigh: yHighTop },
    { px: xR - 6, py: yB - 7, xa: "end", xHigh: xHighRight, yHigh: !yHighTop },
    { px: xL + 6, py: yB - 7, xa: "start", xHigh: !xHighRight, yHigh: !yHighTop },
  ];
  corners.forEach(c => {
    const tag = (c.xHigh && c.yHigh) ? " · VULNERABLE" : (!c.xHigh && !c.yHigh) ? " · SANO" : "";
    const txt = `${xN} ${c.xHigh ? "alto" : "bajo"} + ${yN} ${c.yHigh ? "alto" : "bajo"}${tag}`;
    svg.append("text").attr("x", c.px).attr("y", c.py).attr("text-anchor", c.xa)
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
  d3.select("#q1-cap").html("<b>Arancel frente a margen</b> por celda (color = clúster, tamaño = volumen). Arriba-izquierda = margen alto con arancel bajo; abajo-derecha = arancel alto y margen bajo.");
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
  // Perfil CANÓNICO (mismas cifras que la leyenda y la ficha): arancel, retraso,
  // descuento, margen y erosión vienen de /api/clusters —donde la erosión es
  // AGREGADA por beneficio, no un promedio simple por celda—; el volumen es la
  // media de las celdas del clúster. Así el heatmap es consistente con el resto.
  const means = {};
  state.clusters.forEach(co => {
    const cc = state.cells.filter(c => c.cluster === co.cluster);
    means[co.cluster] = {
      tariff: co.tariff, late_rate: co.late_rate, discount: co.discount,
      volume: d3.mean(cc, c => c.volume), margin_pct: co.margin_pct,
      vulnerability: co.erosion_pct,
    };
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
  d3.select("#q2-cap").html("<b>Firma de cada segmento</b>: color = z-score entre clústeres (rojo = alto, azul = bajo). Erosión = % del beneficio bruto perdido en aranceles (agregada). Revela qué hace distinto a cada grupo.");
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
  svg.append("text").attr("transform", `translate(12,${(m.t + h - m.b) / 2}) rotate(-90)`)
    .attr("text-anchor", "middle").attr("class", "axis-lbl").text("Margen (% de ventas)");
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
  // a + b*phi  (a = margen φ=0 absorción; a+b = margen φ=1 = margen BRUTO;
  // b = pendiente = coste del arancel en pts de margen = exposición arancelaria)
  arr.forEach(s => { s.a = 100 * (s.gross - s.cost) / s.vol; s.b = 100 * s.cost / s.vol; });
  arr.sort((p, q) => q.b - p.b);                       // más expuesto (mayor pendiente) primero
  if (arr.length > 8) arr = arr.slice(0, 8);
  const color = (state.group === "cluster")
    ? (s => clusterColor(s.cluster))
    : d3.scaleOrdinal(arr.map(s => s.k), d3.schemeTableau10);
  const segColor = s => (state.group === "cluster") ? clusterColor(s.cluster) : color(s.k);

  const x = d3.scaleLinear().domain([0, 1]).range([m.l, w - m.r]);
  const ymin = d3.min(arr, s => Math.min(s.a, s.a + s.b));
  const ymax = d3.max(arr, s => Math.max(s.a, s.a + s.b));
  const y = d3.scaleLinear().domain([Math.min(ymin, 0), ymax]).nice().range([h - m.b, m.t]);
  svg.append("g").attr("class", "axis").attr("transform", `translate(0,${h - m.b})`)
    .call(d3.axisBottom(x).ticks(5).tickFormat(d3.format(".0%")));
  svg.append("g").attr("class", "axis").attr("transform", `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(5).tickFormat(d => d + "%"));
  svg.append("text").attr("x", (w + m.l) / 2).attr("y", h - 4).attr("text-anchor", "middle").attr("class", "axis-lbl").text("Traspaso φ");
  // línea de referencia: margen 0 (umbral de pérdida)
  svg.append("line").attr("x1", m.l).attr("x2", w - m.r).attr("y1", y(0)).attr("y2", y(0))
    .attr("stroke", "#e74c3c").attr("stroke-dasharray", "5 3").attr("opacity", 0.75);
  svg.append("text").attr("x", w - m.r).attr("y", y(0) - 4).attr("text-anchor", "end").attr("class", "note")
    .style("fill", "#e74c3c").text("margen 0 (pérdida)");

  const line = d3.line().x(d => x(d.phi)).y(d => y(d.m));
  arr.forEach(s => {
    const pts = d3.range(0, 1.001, 0.1).map(p => ({ phi: p, m: s.a + s.b * p }));
    svg.append("path").datum(pts).attr("fill", "none").attr("stroke", segColor(s)).attr("stroke-width", 2.2).attr("d", line);
    const tip = `<b>${s.k}</b><br>margen φ=0: ${s.a.toFixed(1)}% · φ=1: ${(s.a + s.b).toFixed(1)}% (bruto)` +
      `<br>pendiente ${s.b.toFixed(1)} pts = exposición al arancel`;
    // punto de salida de pérdida: solo si el segmento arranca en pérdida (a<0)
    if (s.a < 0 && s.b > 1e-9) {
      const phi0 = Math.min(1, -s.a / s.b);
      svg.append("circle").attr("cx", x(phi0)).attr("cy", y(0)).attr("r", 4).attr("fill", segColor(s))
        .on("mousemove", (e) => showTip(e, tip + `<br><b>sale de pérdida en φ=${(phi0 * 100).toFixed(0)}%</b>`))
        .on("mouseleave", hideTip);
    }
    // marcador de exposición al final (φ=1)
    svg.append("circle").attr("cx", x(1)).attr("cy", y(s.a + s.b)).attr("r", 3).attr("fill", segColor(s))
      .on("mousemove", (e) => showTip(e, tip)).on("mouseleave", hideTip);
    // etiqueta al final de la línea
    svg.append("text").attr("x", x(1) + 6).attr("y", y(s.a + s.b)).attr("dominant-baseline", "middle")
      .attr("class", "note").style("fill", segColor(s)).text(s.k.slice(0, 12));
  });
  d3.select("#q4-cap").html("<b>Curva margen vs φ</b> por segmento. La <b>pendiente</b> es lo que el arancel cuesta en margen: a φ=1 el segmento traslada todo el arancel y su margen vuelve al <b>bruto</b>. Línea roja = margen 0; el punto sobre ella (si la recta la cruza) = el <b>φ que saca de pérdida</b>. Más pendiente = más expuesto al arancel.");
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
// Panel de documentación (qué significa cada vista; se llena con datos reales)
// ===========================================================================
function renderDoc() {
  const m = state.meta || {}, ax = m.pca_axis || {}, pv = m.pca_var || [0, 0];
  const xN = featEs(ax.x || "PC1"), yN = featEs(ax.y || "PC2");
  const xArrow = (ax.x_sign ?? 1) >= 0 ? "→ (derecha = más)" : "← (izquierda = más)";
  const yArrow = (ax.y_sign ?? 1) >= 0 ? "↑ (arriba = más)" : "↓ (abajo = más)";
  const pct = v => (v * 100).toFixed(1) + "%";
  const legend = state.clusters.map(c =>
    `<li><span class="dot" style="background:${clusterColor(c.cluster)}"></span>` +
    `${c.is_leak ? "⚠️ " : ""}<b>C${c.cluster}</b> — ${c.label} ` +
    `<span class="muted">(arancel ${fmtPct(c.tariff)}, margen ${fmtPct(c.margin_pct)}, erosión ${fmtPct(c.erosion_pct)})</span></li>`
  ).join("");

  d3.select("#doc-body").html(`
    <h1>📖 Guía de la herramienta</h1>
    <p>Esta herramienta cuantifica cómo un <b>shock arancelario</b> se propaga al
    <b>precio</b> y al <b>margen</b> de la cadena de suministro. La unidad de análisis
    es la <b>celda producto×mercado</b> (el mismo producto enfrenta aranceles distintos
    según el mercado de destino): <b>${m.n_cells ?? "—"}</b> celdas de
    <b>${m.n_products ?? "—"}</b> productos. Todo está enlazado: una acción en un
    cuadrante actualiza los demás.</p>

    <h2>① Espacio Latente — el mapa del comportamiento</h2>
    <p>Cada <b>punto = una celda producto×mercado</b>. Resume las 4 variables de
    comportamiento en 2D para poder verlas. Codificación:</p>
    <ul>
      <li><b>Color</b>: por <b>clúster</b> (ver leyenda abajo) o por <b>vulnerabilidad</b>
      (rojo = más erosión de margen), según el selector «Color».</li>
      <li><b>Tamaño</b>: volumen de ventas.</li>
      <li><b>Símbolo</b>: el clúster al que pertenece.</li>
    </ul>
    <h3>¿Qué significa cada eje? (modo PCA)</h3>
    <p>El PCA comprime las 4 variables en 2 ejes. En estos datos:</p>
    <table>
      <tr><th>Eje</th><th>Significa</th><th>Varianza</th><th>Cómo leerlo</th></tr>
      <tr><td><b>X · PC1</b></td><td>≈ <b>${xN}</b></td><td>${pct(pv[0])}</td><td>${xArrow}</td></tr>
      <tr><td><b>Y · PC2</b></td><td>≈ <b>${yN}</b></td><td>${pct(pv[1])}</td><td>${yArrow}</td></tr>
    </table>
    <p>Juntos reconstruyen el <b>${pct(m.pca_var_sum ?? 0)}</b> de la información. Por eso
    los 4 cuadrantes del mapa significan:</p>
    <ul>
      <li><b>Arriba-derecha</b>: ${xN} alto + ${yN} alto → <b style="color:#e74c3c">VULNERABLE</b>.</li>
      <li><b>Abajo-izquierda</b>: ${xN} bajo + ${yN} bajo → <b style="color:#27ae60">SANO</b>.</li>
      <li>Las otras dos esquinas son combinaciones mixtas.</li>
    </ul>
    <h3>PCA vs UMAP</h3>
    <p><b>PCA</b> es lineal y da ejes interpretables (arriba), pero los puntos se
    <b>solapan</b> un poco porque el plano retiene el ${pct(m.pca_var_sum ?? 0)} de la
    varianza y el resto queda fuera. <b>UMAP</b> no tiene
    ejes interpretables (coordenadas abstractas; <i>la cercanía = comportamiento similar</i>)
    pero <b>separa mejor</b> los grupos. La «separación 2D» indica cuán despegados quedan
    los clústeres: <b>UMAP ${(m.sil2d_umap ?? 0).toFixed(2)}</b> vs
    <b>PCA ${(m.sil2d_pca ?? 0).toFixed(2)}</b> (mayor = menos solape).</p>
    <p><b>Interacción:</b> clic en un punto → resalta sus <b>vecinos KNN</b> (anillos dorados)
    y abre su ficha en ②. La vista <b>«Arancel vs Margen»</b> muestra la misma relación con
    ejes directos (no abstractos).</p>

    <h2>② Detalle / Perfil de clúster</h2>
    <ul>
      <li><b>Detalle</b>: radiografía de la celda seleccionada vs. el promedio de su clúster
      (arancel, precio efectivo, precio al comprador bajo φ, margen actual y bajo escenario,
      vulnerabilidad, volumen) + sus vecinos KNN.</li>
      <li><b>Perfil de clúster</b>: <i>heatmap</i> clúster × variables con color = <b>z-score</b>
      (rojo = por encima del promedio entre clústeres, azul = por debajo). Revela la
      <b>«firma»</b> de cada segmento.</li>
    </ul>

    <h2>③ Población / Correlación</h2>
    <ul>
      <li><b>Población</b>: cuántas celdas hay por mercado / clúster / arancel / vulnerabilidad.
      <b>Clic en una barra</b> → ilumina esas celdas en el mapa (<b>linqueo inverso</b>).</li>
      <li><b>Correlación</b>: matriz de Pearson entre variables (rojo = +1, azul = −1). Revela
      qué se mueve junto.</li>
    </ul>

    <h2>④ Traspaso φ — absorción vs. pass-through</h2>
    <p><b>φ (phi)</b> es la fracción del arancel que se <b>traslada al precio del comprador</b>:
    <b>φ=0</b> = el vendedor lo absorbe todo (peor caso de margen); <b>φ=1</b> = pass-through
    completo (sube el precio, el margen no cae). <code>Margen(φ) = Bruto − (1−φ)·(arancel/100)·Ventas</code>.</p>
    <ul>
      <li><b>Barras</b>: margen real (φ=0) vs. margen bajo el φ elegido, por segmento.</li>
      <li><b>Curva pass-through</b>: margen vs. φ por segmento. La <b>pendiente</b> de cada recta
      es lo que el arancel cuesta en margen; a φ=1 el segmento traslada todo el arancel y su
      margen vuelve al <b>bruto</b> (neutraliza el arancel). La línea roja marca el <b>margen 0</b>
      (pérdida); si una recta la cruza, el punto indica el <b>φ que saca a ese segmento de
      pérdida</b>. Cuanto más pronunciada la pendiente, más expuesto al arancel.</li>
    </ul>

    <h2>Leyenda de clústeres (actual)</h2>
    <ul class="doc-legend">${legend}</ul>

    <h2>Glosario</h2>
    <table>
      <tr><td><b>Arancel AHS</b></td><td>Tasa efectivamente aplicada (promedio simple, WITS/Banco Mundial) por país y año.</td></tr>
      <tr><td><b>Precio efectivo</b></td><td>Precio unitario realmente cobrado = Ventas / Cantidad.</td></tr>
      <tr><td><b>Margen</b></td><td>Ganancia tras costos y arancel.</td></tr>
      <tr><td><b>Vulnerabilidad / Erosión</b></td><td>% del beneficio bruto que el arancel destruye.</td></tr>
      <tr><td><b>Clúster (K-means)</b></td><td>Grupo de celdas con comportamiento similar.</td></tr>
      <tr><td><b>KNN</b></td><td>Vecinos más parecidos a una celda (valida la calidad del mapa).</td></tr>
      <tr><td><b>PCA / UMAP</b></td><td>Técnicas que comprimen las 4 variables a un mapa 2D (proyección lineal / proyección de vecindad local).</td></tr>
    </table>
  `);
}
function openDoc() { renderDoc(); d3.select("#doc-modal").classed("hidden", false); }
function closeDoc() { d3.select("#doc-modal").classed("hidden", true); }

// ===========================================================================
// Modo guion (demo dirigida): cada botón ejecuta un clic exacto del guion
// sobre las MISMAS funciones que usa la interacción manual. Autocontenido:
// cada paso deja la herramienta en el estado que el guion describe.
// ===========================================================================
function demoFindId(prefix, market) {
  const cells = state.cells || [];
  let c = cells.find(x => x.product && x.product.indexOf(prefix) === 0 && x.market === market);
  if (!c) c = cells.find(x => x.product && x.product.includes(prefix) && x.market === market);
  return c ? c.cell_id : null;
}
function demoLeak() {
  if (state.meta && state.meta.leak_cluster != null) return state.meta.leak_cluster;
  const c = (state.clusters || []).find(x => x.is_leak);
  return c ? c.cluster : 0;
}
function demoSetSelect(id, val) { const el = document.getElementById(id); if (el) el.value = val; }

// Paso: aislar un clúster en el mapa (equivale a clic en la leyenda).
function demoHighlightCluster(cl) {
  state.highlightCluster = cl;
  state.highlight = new Set(state.cells.filter(c => c.cluster === cl).map(c => c.cell_id));
  renderLegend(); renderQ1();
}
// Paso: cambiar la vista de Q2 (Detalle <-> Perfil de clúster).
function demoQ2(v) { state.q2view = v; demoSetSelect("q2-view", v); renderQ2(); }
// Paso: seleccionar una celda concreta y abrir su ficha en Q2 (equivale a clic
// en su punto del mapa: dibuja anillos KNN + llena la ficha).
function demoSelect(prefix, market) {
  const id = demoFindId(prefix, market);
  if (!id) { d3.select("#q1-cap").text(`No se encontró la celda «${prefix} · ${market}».`); return; }
  demoQ2("detail"); selectCell(id);
}
// Paso: Q4 a curva de traspaso, agrupada por mercado.
function demoQ4Curva() {
  state.q4view = "curve"; demoSetSelect("q4-view", "curve");
  state.group = "market"; demoSetSelect("group", "market");
  state.useReal = true; const ur = document.getElementById("useReal"); if (ur) ur.checked = true;
  renderQ4();
}
// Paso: fijar el traspaso phi y mostrar el efecto en las barras real-vs-phi + ficha.
function demoPhi(pct) {
  state.q4view = "bars"; demoSetSelect("q4-view", "bars");
  state.phi = pct / 100;
  const s = document.getElementById("phi"); if (s) s.value = pct;
  d3.select("#phi-val").text(pct + "%");
  renderQ4(); if (state.q2view === "detail") renderQ2();
}
// Paso: resaltar un mercado (equivale a clic en su barra de población -> mapa).
function demoHighlightMarket(mk) {
  state.q3view = "population"; demoSetSelect("q3-view", "population");
  state.popVar = "market";
  const r = document.querySelector('input[name="popvar"][value="market"]'); if (r) r.checked = true;
  state.highlightCluster = null;
  state.highlight = new Set(state.cells.filter(c => c.market === mk).map(c => c.cell_id));
  renderLegend(); renderQ1(); renderQ3();
  d3.select("#q3-cap").text(`Resaltando ${[...state.highlight].length} celdas de «${mk}» en el mapa →`);
}
// Paso: volver a la vista general (limpia selección y resaltados).
function demoReset() {
  clearSelection(); state.highlight = null; state.highlightCluster = null;
  renderLegend(); renderQ1();
}

const DEMO_STEPS = [
  { grp: "Reset", cls: "", label: "↺ Vista general", fn: demoReset },
  { grp: "④ P1 · Fuga", cls: "p1", label: "1 · Aislar C1 (Fuga)", fn: () => demoHighlightCluster(demoLeak()) },
  { grp: "④ P1 · Fuga", cls: "p1", label: "2 · Q2 → Perfil", fn: () => demoQ2("profile") },
  { grp: "④ P1 · Fuga", cls: "p1", label: "3 · Ficha GoPro (−1.8 %)", fn: () => demoSelect("GoPro HERO3+", "Europe") },
  { grp: "④ P2 · Mercados", cls: "p2", label: "1 · Q4 curva · Mercado", fn: demoQ4Curva },
  { grp: "④ P2 · Mercados", cls: "p2", label: "2 · φ = 65 % (barras)", fn: () => demoPhi(65) },
  { grp: "④ P3 · Anomalía", cls: "p3", label: "KNN Nike Free · LATAM", fn: () => demoSelect("Nike Men's Free 5.0+", "LATAM") },
  { grp: "⑤ Linqueo", cls: "", label: "Resaltar Europa (Q3→Q1)", fn: () => demoHighlightMarket("Europe") },
];

function renderDemoBar() {
  const bar = d3.select("#demo-bar"); bar.html("");
  let lastGrp = null;
  DEMO_STEPS.forEach(st => {
    if (st.grp !== lastGrp) { bar.append("span").attr("class", "demo-grp").text(st.grp); lastGrp = st.grp; }
    bar.append("button")
      .attr("type", "button")
      .attr("class", "demo-btn2 " + st.cls)
      .text(st.label)
      .on("click", function () {
        try { st.fn(); } catch (e) { d3.select("#q1-cap").text("Paso no disponible: " + e.message); }
        d3.selectAll(".demo-btn2").classed("on", false);
        d3.select(this).classed("on", true);
      });
  });
}

function toggleDemo() {
  const bar = document.getElementById("demo-bar");
  const open = bar.classList.toggle("hidden") === false;
  document.body.classList.toggle("demo-open", open);
  const grid = document.querySelector(".grid");
  if (open) {
    const off = document.getElementById("topbar").offsetHeight + bar.offsetHeight;
    grid.style.height = `calc(100vh - ${off}px)`;
  } else {
    grid.style.height = "";
  }
  renderQ1(); renderQ3(); renderQ4(); if (state.q2view === "profile") renderQ2();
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
  // Panel de documentación: abrir/cerrar (botón, ✕, clic en fondo, tecla Esc).
  d3.select("#doc-btn").on("click", openDoc);
  d3.select("#demo-btn").on("click", toggleDemo);
  d3.select("#doc-close").on("click", closeDoc);
  d3.select("#doc-modal").on("click", function (e) { if (e.target === this) closeDoc(); });
  d3.select("body").on("keydown", (e) => { if (e.key === "Escape") closeDoc(); });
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
    renderLegend(); wireControls(); renderDemoBar();
    renderQ1(); renderQ2(); await renderQ3(); await renderQ4();
  } catch (err) {
    d3.select("#meta").text("Error: " + err.message);
    d3.select("#q1-svg").append("text").attr("x", 20).attr("y", 40).attr("fill", "#e74c3c")
      .text("No se pudo cargar la API. ¿Ejecutaste `python -m src.tool_data` y uvicorn?");
  }
}

init();
