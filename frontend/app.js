/* AMLLAP — Front-end D3.js (pantalla única, 4 cuadrantes con linqueo).
   Consume la API FastAPI (src/api.py). El back-end procesa KNN y escenarios φ. */

const API = "";                       // mismo origen (FastAPI sirve el estático)
const SYMBOLS = [d3.symbolCircle, d3.symbolSquare, d3.symbolDiamond,
                 d3.symbolTriangle, d3.symbolStar, d3.symbolCross, d3.symbolWye];
const tip = d3.select("body").append("div").attr("class", "tip");

const state = {
  meta: null, cells: [], clusters: [], clusterById: {},
  selected: null,          // cell_id seleccionado en Q1
  knn: new Set(),          // vecinos KNN del seleccionado
  highlight: null,         // Set de cell_ids resaltados desde Q3 (linqueo inverso)
  popVar: "market",
  phi: 0, rate: 3, useReal: true, group: "market",
  proj: "umap",            // proyeccion activa del espacio latente: umap | pca
};

const fmtUSD = d => (d == null ? "—" : "$" + d3.format(",.2f")(d));
const fmtPct = d => (d == null ? "—" : d3.format(".1f")(d) + "%");
const fmtK = d => (Math.abs(d) >= 1e3 ? d3.format(",.1f")(d / 1e3) + "K" : d3.format(",.0f")(d));

async function getJSON(path) {
  const r = await fetch(API + path);
  if (!r.ok) throw new Error(path + " → " + r.status);
  return r.json();
}

// --------------------------------------------------------------------------
function size(sel) {
  const el = sel.node().parentNode;
  const r = el.getBoundingClientRect();
  return { w: Math.max(120, r.width), h: Math.max(120, r.height) };
}

// --------------------------------------------------------------------------
// Q1 — Espacio latente
// --------------------------------------------------------------------------
let vulnColor;
function renderQ1() {
  const svg = d3.select("#q1-svg");
  svg.selectAll("*").remove();
  const { w, h } = size(svg);
  const m = { t: 12, r: 12, b: 28, l: 36 };
  const cells = state.cells;

  const P = state.proj;
  const ax = d => d[P + "_x"], ay = d => d[P + "_y"];
  const x = d3.scaleLinear().domain(d3.extent(cells, ax)).nice().range([m.l, w - m.r]);
  const y = d3.scaleLinear().domain(d3.extent(cells, ay)).nice().range([h - m.b, m.t]);
  const area = d3.scaleSqrt().domain(d3.extent(cells, d => d.volume)).range([20, 300]);

  svg.append("g").attr("class", "axis").attr("transform", `translate(0,${h - m.b})`)
    .call(d3.axisBottom(x).ticks(5));
  svg.append("g").attr("class", "axis").attr("transform", `translate(${m.l},0)`)
    .call(d3.axisLeft(y).ticks(5));
  const meta = state.meta || {};
  const annot = P === "pca"
    ? `PCA · PC1 ${(((meta.pca_var || [0])[0]) * 100).toFixed(1)}% + PC2 ${(((meta.pca_var || [0, 0])[1]) * 100).toFixed(1)}% var`
    : `UMAP · ${meta.umap_neighbors || 15} vecinos`;
  svg.append("text").attr("x", w - m.r).attr("y", h - 6).attr("text-anchor", "end")
    .attr("fill", "#8a8a9a").attr("font-size", 10).text(annot);
  updateSepIndicator();

  const hl = state.highlight;
  const sym = d3.symbol();
  svg.append("g").selectAll("path").data(cells).join("path")
    .attr("class", "pt")
    .attr("transform", d => `translate(${x(ax(d))},${y(ay(d))})`)
    .attr("d", d => sym.type(SYMBOLS[d.cluster % SYMBOLS.length]).size(area(d.volume))())
    .attr("fill", d => vulnColor(d.vulnerability))
    .attr("stroke", "#0f1117").attr("stroke-width", 0.6)
    .attr("opacity", d => (hl && !hl.has(d.cell_id)) ? 0.12 : 0.92)
    .on("mousemove", (e, d) => showTip(e,
      `<b>${d.product}</b><br>Mercado: ${d.market}<br>Clúster: ${d.cluster}` +
      `<br>Arancel: ${fmtPct(d.tariff)}<br>Precio efectivo: ${fmtUSD(d.effective_price)}` +
      `<br>Margen: ${fmtPct(d.margin_pct)}<br>Vulnerabilidad: ${fmtPct(d.vulnerability)}`))
    .on("mouseleave", hideTip)
    .on("click", (e, d) => { e.stopPropagation(); selectCell(d.cell_id); });

  // Anillos KNN (dorado) + selección (cian).
  const rings = svg.append("g");
  if (state.selected) {
    const byId = new Map(cells.map(c => [c.cell_id, c]));
    state.knn.forEach(id => {
      const d = byId.get(id); if (!d) return;
      rings.append("circle").attr("cx", x(ax(d))).attr("cy", y(ay(d))).attr("r", 11)
        .attr("fill", "none").attr("stroke", "#e8d44d").attr("stroke-width", 2);
    });
    const s = byId.get(state.selected);
    if (s) rings.append("circle").attr("cx", x(ax(s))).attr("cy", y(ay(s))).attr("r", 13)
      .attr("fill", "none").attr("stroke", "#00e5ff").attr("stroke-width", 2.5);
  }

  svg.on("click", () => clearSelection());     // clic en fondo = limpiar
}

function updateSepIndicator() {
  const m = state.meta || {};
  if (m.sil2d_pca == null) return;
  const f = v => (v == null ? "—" : v.toFixed(2));
  const tag = (name, v) =>
    `<b style="color:${state.proj === name ? "#e8d44d" : "#8a8a9a"}">${name.toUpperCase()} ${f(v)}</b>`;
  d3.select("#q1-sep").html(
    ` · separación 2D: ${tag("umap", m.sil2d_umap)} vs ${tag("pca", m.sil2d_pca)} ` +
    `(silueta; mayor = menos solape)`);
}

// --------------------------------------------------------------------------
// Q2 — Ficha de detalle
// --------------------------------------------------------------------------
function renderQ2() {
  const box = d3.select("#q2-body");
  if (!state.selected) {
    // Resumen de clústeres cuando no hay selección.
    let html = "<div>Selecciona una celda en el Espacio Latente. Resumen de segmentos:</div>";
    html += "<table><tr><td class='k'>Clúster</td><td class='k'>n</td><td class='k'>Arancel</td>" +
            "<td class='k'>Margen</td><td class='k'>Erosión</td></tr>";
    state.clusters.forEach(c => {
      html += `<tr><td>${c.is_leak ? "⚠️ " : ""}C${c.cluster} — ${c.label}</td>` +
        `<td class='v'>${c.n_celdas}</td><td class='v'>${fmtPct(c.tariff)}</td>` +
        `<td class='v'>${fmtPct(c.margin_pct)}</td><td class='v'>${fmtPct(c.erosion_pct)}</td></tr>`;
    });
    box.html(html + "</table>");
    return;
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
    `<div>Mercado <b>${d.market}</b> · <span class="${cl.is_leak ? "leak" : ""}">C${d.cluster} — ${cl.label || ""}</span></div>` +
    `<table>` +
    row("Arancel AHS", fmtPct(d.tariff), `clúster ${fmtPct(cl.tariff)}`) +
    row("Precio efectivo", fmtUSD(d.effective_price), "") +
    row(`Precio al comprador (φ=${(state.phi * 100).toFixed(0)}%)`, fmtUSD(buyer),
        `+${(state.phi * t).toFixed(2)}%`) +
    row("Margen actual", fmtPct(d.margin_pct), `clúster ${fmtPct(cl.margin_pct)}`) +
    row(`Margen escenario φ`, fmtPct(marginPhiPct), marginPhi < 0 ? "⚠ pérdida" : "") +
    row("Vulnerabilidad (erosión)", fmtPct(d.vulnerability), "") +
    row("Volumen ventas", fmtUSD(d.volume), `${d.n_orders} órdenes`) +
    row("Ganancia neta", fmtUSD(d.net_gain), "") +
    `</table>` +
    (knnChips ? `<div class="knn">Vecinos KNN (más similares): ${knnChips}</div>` : "")
  );
}
function row(k, v, extra) {
  return `<tr><td class="k">${k}</td><td class="v">${v}</td><td class="k">${extra || ""}</td></tr>`;
}

// --------------------------------------------------------------------------
// Q3 — Población general (linqueo inverso)
// --------------------------------------------------------------------------
async function renderQ3() {
  const data = await getJSON(`/api/population?var=${state.popVar}`);
  const bins = data.bins;
  const svg = d3.select("#q3-svg");
  svg.selectAll("*").remove();
  const { w, h } = size(svg);
  const m = { t: 10, r: 10, b: 46, l: 40 };

  const x = d3.scaleBand().domain(bins.map(b => b.label)).range([m.l, w - m.r]).padding(0.2);
  const y = d3.scaleLinear().domain([0, d3.max(bins, b => b.count)]).nice().range([h - m.b, m.t]);

  svg.append("g").attr("class", "axis").attr("transform", `translate(0,${h - m.b})`)
    .call(d3.axisBottom(x)).selectAll("text")
    .attr("transform", "rotate(-25)").style("text-anchor", "end");
  svg.append("g").attr("class", "axis").attr("transform", `translate(${m.l},0)`)
    .call(d3.axisLeft(y).ticks(4));

  const active = state.highlight;
  const isActive = b => active && b.cell_ids.every(id => active.has(id)) &&
    b.cell_ids.length === active.size;

  svg.append("g").selectAll("rect").data(bins).join("rect")
    .attr("class", "bar")
    .attr("x", b => x(b.label)).attr("width", x.bandwidth())
    .attr("y", b => y(b.count)).attr("height", b => y(0) - y(b.count))
    .attr("fill", b => isActive(b) ? "#e8d44d" : "#2e5fa3")
    .on("mousemove", (e, b) => showTip(e, `<b>${b.label}</b><br>${b.count} celdas`))
    .on("mouseleave", hideTip)
    .on("click", (e, b) => {
      e.stopPropagation();
      if (isActive(b)) { state.highlight = null; d3.select("#q3-cap").text(""); }
      else {
        state.highlight = new Set(b.cell_ids);
        d3.select("#q3-cap").text(`Resaltando ${b.cell_ids.length} celdas de «${b.label}» en el Espacio Latente →`);
      }
      renderQ1();
    });

  svg.append("text").attr("x", m.l).attr("y", m.t + 2).attr("fill", "#8a8a9a")
    .attr("font-size", 10).text("nº de celdas producto×mercado");
}

// --------------------------------------------------------------------------
// Q4 — Simulador de traspaso φ
// --------------------------------------------------------------------------
async function renderQ4() {
  const q = new URLSearchParams({ phi: state.phi, group: state.group });
  if (!state.useReal) q.set("rate", state.rate);
  const data = await getJSON(`/api/scenario?${q.toString()}`);
  let segs = data.segments;
  if (segs.length > 14) segs = segs.slice(0, 14);   // más vulnerables primero

  const svg = d3.select("#q4-svg");
  svg.selectAll("*").remove();
  const { w, h } = size(svg);
  const m = { t: 12, r: 12, b: 60, l: 42 };

  const x0 = d3.scaleBand().domain(segs.map(s => s.segment)).range([m.l, w - m.r]).padding(0.25);
  const x1 = d3.scaleBand().domain(["real", "phi"]).range([0, x0.bandwidth()]).padding(0.1);
  const yvals = segs.flatMap(s => [s.margin_pct_real, s.margin_pct_phi, 0]);
  const y = d3.scaleLinear().domain([d3.min(yvals), d3.max(yvals)]).nice().range([h - m.b, m.t]);

  svg.append("g").attr("class", "axis").attr("transform", `translate(0,${y(0)})`)
    .call(d3.axisBottom(x0).tickSize(0)).selectAll("text")
    .attr("y", h - m.b - y(0) + 10)
    .attr("transform", "rotate(-25)").style("text-anchor", "end");
  svg.append("g").attr("class", "axis").attr("transform", `translate(${m.l},0)`)
    .call(d3.axisLeft(y).ticks(5).tickFormat(d => d + "%"));

  const g = svg.append("g").selectAll("g").data(segs).join("g")
    .attr("transform", s => `translate(${x0(s.segment)},0)`);
  g.append("rect")
    .attr("x", x1("real")).attr("width", x1.bandwidth())
    .attr("y", s => Math.min(y(s.margin_pct_real), y(0)))
    .attr("height", s => Math.abs(y(s.margin_pct_real) - y(0)))
    .attr("fill", "#94a3b8")
    .on("mousemove", (e, s) => showTip(e, tipScenario(s)))
    .on("mouseleave", hideTip);
  g.append("rect")
    .attr("x", x1("phi")).attr("width", x1.bandwidth())
    .attr("y", s => Math.min(y(s.margin_pct_phi), y(0)))
    .attr("height", s => Math.abs(y(s.margin_pct_phi) - y(0)))
    .attr("fill", s => s.margin_pct_phi < 0 ? "#e74c3c" : "#27ae60")
    .on("mousemove", (e, s) => showTip(e, tipScenario(s)))
    .on("mouseleave", hideTip);

  svg.append("line").attr("x1", m.l).attr("x2", w - m.r).attr("y1", y(0)).attr("y2", y(0))
    .attr("stroke", "#e74c3c").attr("stroke-dasharray", "4 3").attr("opacity", 0.6);

  const buyer = segs.length ? segs[0].buyer_price_increase_pct : 0;
  d3.select("#q4-cap").html(
    `Gris = margen real (φ=0, absorción). Color = margen bajo φ=${(state.phi * 100).toFixed(0)}% ` +
    `(rojo = pérdida). Incremento medio de precio al comprador ≈ +${buyer.toFixed(2)}%. ` +
    `φ=1 ⇒ pass-through completo (sin pérdida de margen).`);
}
function tipScenario(s) {
  return `<b>${s.segment}</b><br>Margen real: ${fmtPct(s.margin_pct_real)}` +
    `<br>Margen φ: ${fmtPct(s.margin_pct_phi)}<br>Arancel medio: ${fmtPct(s.mean_tariff)}` +
    `<br>Precio efectivo: ${fmtUSD(s.effective_price)}<br>Precio comprador: ${fmtUSD(s.buyer_price)}` +
    `<br>Celdas en pérdida: ${s.n_negative}/${s.n_cells}`;
}

// --------------------------------------------------------------------------
// Interacción / linqueo
// --------------------------------------------------------------------------
async function selectCell(cellId) {
  state.selected = cellId;
  try {
    const r = await getJSON(`/api/knn?cell_id=${encodeURIComponent(cellId)}&k=5`);
    state.knn = new Set(r.neighbors.map(n => n.cell_id));
  } catch { state.knn = new Set(); }
  renderQ1(); renderQ2();
}
function clearSelection() {
  if (!state.selected) return;
  state.selected = null; state.knn = new Set();
  renderQ1(); renderQ2();
}
function showTip(e, html) {
  tip.html(html).style("opacity", 1)
    .style("left", (e.pageX + 12) + "px").style("top", (e.pageY + 12) + "px");
}
function hideTip() { tip.style("opacity", 0); }

// --------------------------------------------------------------------------
function wireControls() {
  d3.selectAll('input[name="proj"]').on("change", function () {
    state.proj = this.value; renderQ1();
  });
  d3.selectAll('input[name="popvar"]').on("change", function () {
    state.popVar = this.value; renderQ3();
  });
  d3.select("#phi").on("input", function () {
    state.phi = +this.value / 100; d3.select("#phi-val").text(this.value + "%");
    renderQ4(); renderQ2();
  });
  d3.select("#rate").on("input", function () {
    state.rate = +this.value; d3.select("#rate-val").text(this.value + "%");
    if (!state.useReal) { renderQ4(); renderQ2(); }
  });
  d3.select("#useReal").on("change", function () {
    state.useReal = this.checked; renderQ4(); renderQ2();
  });
  d3.select("#group").on("change", function () { state.group = this.value; renderQ4(); });
  window.addEventListener("resize", () => { renderQ1(); renderQ3(); renderQ4(); });
}

async function init() {
  try {
    const [meta, cells, clusters] = await Promise.all([
      getJSON("/api/meta"), getJSON("/api/latent"), getJSON("/api/clusters"),
    ]);
    state.meta = meta; state.cells = cells; state.clusters = clusters;
    state.clusterById = Object.fromEntries(clusters.map(c => [c.cluster, c]));
    vulnColor = d3.scaleSequential(d3.interpolateReds)
      .domain(d3.extent(cells, d => d.vulnerability));
    d3.select("#meta").text(
      `${meta.n_cells} celdas (${meta.n_products} productos) · ` +
      `PCA ${(meta.pca_var_sum * 100).toFixed(1)}% var · silueta ${meta.silhouette.toFixed(3)} · k=${meta.k}`);
    wireControls();
    renderQ1(); renderQ2(); await renderQ3(); await renderQ4();
  } catch (err) {
    d3.select("#meta").text("Error: " + err.message);
    d3.select("#q1-svg").append("text").attr("x", 20).attr("y", 40).attr("fill", "#e74c3c")
      .text("No se pudo cargar la API. ¿Ejecutaste `python -m src.tool_data` y uvicorn?");
  }
}

init();
