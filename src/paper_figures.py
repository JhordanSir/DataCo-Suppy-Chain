"""
Genera las 8 figuras del paper (reports/paper.tex) en reports/figures/.

Las 4 "vistas de la herramienta" (vista_general, caso_q1_pca, caso_q4_curva,
caso_knn) se renderizan desde el artefacto REAL (data/processed/tool/latent.json)
replicando el encoding del front-end D3 (frontend/app.js): misma paleta
Okabe-Ito + rojo de fuga, mismos simbolos por cluster, tamano = sqrt(volumen),
mismos calculos de KNN (matriz MinMax 4D) y de la curva de traspaso.
Los 4 diagramas (preprocesamiento, pipeline, modelo, encoding) siguen
reports/diagramas.md y reports/guia_figuras.md.

Uso:
    python -m src.paper_figures
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # backend sin pantalla (reproducible)

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
from sklearn.neighbors import NearestNeighbors

from src import config
from src.tool_data import build_minmax_matrix, load_master

FIG_DIR = Path(__file__).resolve().parents[1] / "reports" / "figures"

# Paleta y simbolos replicados de frontend/app.js (validada: CVD 17.9, PASS).
PALETTE = ["#56B4E9", "#009E73", "#CC79A7", "#0072B2", "#D55E00", "#E69F00"]
LEAK_COLOR = "#e74c3c"
MARKERS = ["o", "s", "D", "^", "*", "P", "X"]          # SYMBOLS de app.js
SEL_COLOR, KNN_COLOR = "#00b8d4", "#c9a227"            # anillo cian / dorado
BAR_BLUE, GRAY_REAL, GREEN_PHI = "#2e5fa3", "#94a3b8", "#27ae60"
INK, MUTED = "#1a1a1a", "#666666"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "font.size": 10, "axes.edgecolor": "#999999", "axes.linewidth": 0.8,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
})


# ---------------------------------------------------------------------------
# Datos de la herramienta
# ---------------------------------------------------------------------------
def load_tool():
    d = json.loads(config.TOOL_LATENT_JSON.read_text(encoding="utf-8"))
    cells, clusters, meta = d["cells"], d["clusters"], d["meta"]
    colors, pi = {}, 0
    for c in clusters:                       # misma logica que init() de app.js
        if c.get("is_leak"):
            colors[c["cluster"]] = LEAK_COLOR
        else:
            colors[c["cluster"]] = PALETTE[pi % len(PALETTE)]
            pi += 1
    return cells, clusters, meta, colors


def sizes_sqrt(vols, lo=18.0, hi=170.0):
    """Escala sqrt de area (como d3.scaleSqrt) para el tamano de los puntos."""
    v = np.sqrt(np.asarray(vols, dtype=float))
    v = (v - v.min()) / max(v.max() - v.min(), 1e-9)
    return lo + v * (hi - lo)


def knn_indices(k: int = 5):
    """Vecinos KNN sobre la matriz MinMax 4D (mismo calculo que la API)."""
    master = load_master()
    X, _, _ = build_minmax_matrix(master)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X)
    _, idx = nn.kneighbors(X)
    return idx  # idx[i][0] es la propia celda


def find_cell(cells, prod_prefix, market):
    for i, c in enumerate(cells):
        if c["product"].startswith(prod_prefix) and c["market"] == market:
            return i
    raise KeyError(f"{prod_prefix} x {market}")


def short_label(cl):
    lbl = cl["label"].split("(")[0].split(":")[0].strip()
    warn = "(!) " if cl.get("is_leak") else ""
    return f"{warn}C{cl['cluster']} {lbl}"


# ---------------------------------------------------------------------------
# Primitivas de diagrama (cajas + flechas sobre ejes 0-1 sin marco)
# ---------------------------------------------------------------------------
def _diagram_ax(figsize):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis("off"); ax.grid(False)
    return fig, ax


def box(ax, cx, cy, w, h, text, fc="#f7f7f7", ec="#555555", fs=9.0,
        weight="normal", tc=INK):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                boxstyle="round,pad=0.008", fc=fc, ec=ec,
                                lw=1.1, zorder=2))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs,
            weight=weight, color=tc, zorder=3, linespacing=1.35)


def diamond(ax, cx, cy, w, h, text, fc="#FFF4D6", ec="#b8860b", fs=9.0):
    ax.add_patch(Polygon([(cx, cy + h / 2), (cx + w / 2, cy),
                          (cx, cy - h / 2), (cx - w / 2, cy)],
                         closed=True, fc=fc, ec=ec, lw=1.1, zorder=2))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, zorder=3)


def arrow(ax, p1, p2, style="-|>", color="#333333", lw=1.4, ls="-",
          rad=0.0, label=None, fs=7.5, lox=0.0, loy=0.0):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, color=color,
                                 lw=lw, linestyle=ls, mutation_scale=13,
                                 connectionstyle=f"arc3,rad={rad}", zorder=1))
    if label:
        mx, my = (p1[0] + p2[0]) / 2 + lox, (p1[1] + p2[1]) / 2 + loy
        ax.text(mx, my, label, fontsize=fs, color=MUTED, ha="center",
                va="center", zorder=3,
                bbox=dict(fc="white", ec="none", pad=0.6))


# ---------------------------------------------------------------------------
# Fig. 1 — diagrama_preprocesamiento.png
# ---------------------------------------------------------------------------
def fig_preproc():
    fig, ax = _diagram_ax((7.0, 9.0))
    HL, HLE = "#E8F1FA", BAR_BLUE
    ys = [0.955, 0.850, 0.745, 0.640, 0.530, 0.425, 0.315, 0.185, 0.050]
    W, H = 0.74, 0.070
    box(ax, 0.5, ys[0], W, H, "Órdenes crudas DataCo Smart Supply Chain\n"
        "(2015–2018) · 180 519 órdenes", fc=HL, ec=HLE, weight="bold")
    box(ax, 0.5, ys[1], W, H * 0.8,
        "Normalización de países de destino a códigos ISO-3")
    box(ax, 0.5, ys[2], W, H * 0.8,
        "Join por país de destino × año con la tasa\narancelaria efectiva AHS (WITS)")
    box(ax, 0.5, ys[3], W, H,
        "Derivación del objetivo:  g = b − (t/100)·v\n"
        "y del precio efectivo = ventas / cantidad")
    box(ax, 0.5, ys[4], W, H,
        "Auditoría de data leakage (columnas que filtran el objetivo)\n"
        "+ depuración de nulos y órdenes sin arancel emparejado")
    box(ax, 0.5, ys[5], W, H * 0.8, "151 951 órdenes con arancel\n"
        "(84.2 % del total original)", fc=HL, ec=HLE, weight="bold")
    box(ax, 0.5, ys[6], W, H,
        "Agregación a la celda producto×mercado:\n"
        "vector de 4 atributos (volumen, arancel, retraso,\n"
        "descuento) normalizados a [0, 1] (MinMax)")
    diamond(ax, 0.5, ys[7], 0.42, 0.105, "¿soporte ≥ 30\nórdenes por celda?")
    box(ax, 0.865, ys[7], 0.22, 0.062, "Celda descartada\n(control de ruido)",
        fc="#fdecea", ec=LEAK_COLOR, fs=8.2)
    box(ax, 0.5, ys[8], W, H, "254 celdas producto×mercado finales\n"
        "111 productos × 5 mercados", fc=HL, ec=HLE, weight="bold")

    off = H / 2 + 0.004
    for a, b in zip(ys[:-2], ys[1:-1]):
        arrow(ax, (0.5, a - off), (0.5, b + off))
    arrow(ax, (0.5, ys[6] - off), (0.5, ys[7] + 0.058))
    arrow(ax, (0.71, ys[7]), (0.755, ys[7]), label="no", lox=0.0, loy=0.028)
    arrow(ax, (0.5, ys[7] - 0.058), (0.5, ys[8] + off), label="sí",
          lox=-0.045, loy=0.0)
    fig.savefig(FIG_DIR / "diagrama_preprocesamiento.png", dpi=200,
                bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig. 2 — diagrama_pipeline.png
# ---------------------------------------------------------------------------
def fig_pipeline():
    fig, ax = _diagram_ax((10.5, 6.0))

    def container(x0, x1, title):
        ax.add_patch(FancyBboxPatch((x0, 0.04), x1 - x0, 0.86,
                                    boxstyle="round,pad=0.008",
                                    fc="#fafafa", ec="#bbbbbb", lw=1.0,
                                    zorder=0))
        ax.text((x0 + x1) / 2, 0.945, title, ha="center", fontsize=10,
                weight="bold")

    container(0.010, 0.160, "Fuentes")
    container(0.205, 0.520, "Back-end · Python (CRISP-DM)")
    container(0.565, 0.800, "Front-end · D3.js")

    box(ax, 0.085, 0.70, 0.13, 0.13, "CSV crudos\nDataCo\n180 519 órdenes", fs=8)
    box(ax, 0.085, 0.30, 0.13, 0.13, "Aranceles AHS\nWITS / Banco\nMundial", fs=8)

    bx, bw = 0.3625, 0.27
    box(ax, bx, 0.795, bw, 0.085, "Preparación: limpieza +\njoin ISO-3 (Fig. 1)", fs=8)
    box(ax, bx, 0.640, bw, 0.085, "master_table.parquet\n254 celdas producto×mercado", fs=8)
    box(ax, bx, 0.485, bw, 0.085, "Modelado: PCA · UMAP ·\nK-means k=4 (Fig. 3)", fs=8)
    box(ax, bx, 0.330, bw, 0.085, "latent.json\ncoords 2D + clúster + métricas",
        fc="#E8F1FA", ec=BAR_BLUE, fs=8, weight="bold")
    box(ax, bx, 0.150, bw, 0.10, "API FastAPI\n/meta /latent /clusters\n"
        "/population /knn /scenario", fs=7.6)
    for a, b in [(0.795, 0.640), (0.640, 0.485), (0.485, 0.330), (0.330, 0.150)]:
        arrow(ax, (bx, a - 0.048), (bx, b + 0.055))

    fx, fw = 0.6825, 0.195
    box(ax, fx, 0.775, fw, 0.09, "Q1 Espacio latente /\nArancel vs. margen", fs=7.8)
    box(ax, fx, 0.580, fw, 0.09, "Q2 Ficha de detalle /\nPerfil de segmento", fs=7.8)
    box(ax, fx, 0.385, fw, 0.09, "Q3 Población /\nCorrelación", fs=7.8)
    box(ax, fx, 0.190, fw, 0.09, "Q4 Barras real vs. φ /\nCurva de traspaso", fs=7.8)
    # linqueo interno (gris, curvo)
    arrow(ax, (0.783, 0.755), (0.783, 0.605), color="#999999", lw=1.1,
          rad=-0.5, label="selección", fs=6.6, lox=0.045)
    arrow(ax, (0.582, 0.405), (0.582, 0.755), color="#999999", lw=1.1,
          rad=-0.5, label="linqueo\ninverso", fs=6.6, lox=-0.043)
    arrow(ax, (0.783, 0.210), (0.783, 0.560), color="#999999", lw=1.1,
          rad=-0.6, label="φ", fs=7.5, lox=0.052)

    # fuentes -> back-end
    arrow(ax, (0.152, 0.70), (0.225, 0.795))
    arrow(ax, (0.152, 0.30), (0.225, 0.760), rad=0.15)
    # API <-> front-end
    arrow(ax, (0.500, 0.170), (0.583, 0.230), label="carga única (JSON)",
          fs=7.0, loy=-0.055)
    arrow(ax, (0.583, 0.520), (0.500, 0.200), ls="--", color=MUTED, rad=0.25,
          label="KNN k=5 · escenarios φ\n(bajo demanda)", fs=6.8, lox=-0.010,
          loy=0.075)
    # front-end -> insights
    box(ax, 0.905, 0.475, 0.155, 0.20, "Conocimiento\naccionable\n\nsegmentos vulnerables\n"
        "φ* de equilibrio\npricing · sourcing", fc="#EAF6EF", ec=GREEN_PHI,
        fs=7.8, weight="bold")
    arrow(ax, (0.802, 0.475), (0.823, 0.475), lw=1.8)
    fig.savefig(FIG_DIR / "diagrama_pipeline.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig. 3 — diagrama_modelo.png
# ---------------------------------------------------------------------------
def fig_modelo():
    fig, ax = _diagram_ax((9.0, 6.6))
    box(ax, 0.5, 0.925, 0.56, 0.095, "Matriz 254 × 4 en [0, 1]\n"
        "volumen · arancel · retraso · descuento",
        fc="#E8F1FA", ec=BAR_BLUE, weight="bold")

    xs = [0.135, 0.38, 0.625, 0.87]
    box(ax, xs[0], 0.685, 0.225, 0.155, "PCA\nproyección principal\n"
        "PC1 ≈ arancel · PC2 ≈ retraso\n74.6 % de varianza\n(59.4 + 15.2)", fs=7.8)
    box(ax, xs[1], 0.685, 0.215, 0.155, "UMAP\nvista complementaria\n"
        "vecindad local\nsilueta 2D 0.73\n(vs. 0.35 del PCA)", fs=7.8)
    box(ax, xs[2], 0.685, 0.215, 0.155, "K-means (k=4)\nsobre la matriz 4D,\n"
        "no sobre la proyección\nk por barrido [2, 8]\nsilueta 0.30", fs=7.8)
    box(ax, xs[3], 0.685, 0.215, 0.155, "KNN (k=5)\nbajo demanda\n"
        "sobre la misma\nmatriz 4D", fs=7.8)
    for x in xs:
        arrow(ax, (0.5 + (x - 0.5) * 0.45, 0.875), (x, 0.767))

    box(ax, 0.2575, 0.455, 0.30, 0.105, "Mapa 2D de Q1 con cuadrantes\n"
        "interpretables (x=0, y=0 →\nVULNERABLE / SANO)", fs=7.8)
    box(ax, 0.625, 0.455, 0.24, 0.105, "4 segmentos etiquetados\n"
        "(incl. (!) FUGA DE MARGEN)", fs=7.8)
    box(ax, 0.87, 0.455, 0.215, 0.105, "Validación del mapa +\n"
        "detección de celdas\natípicas", fs=7.8)
    arrow(ax, (xs[0], 0.605), (0.21, 0.51))
    arrow(ax, (xs[1], 0.605), (0.31, 0.51))
    arrow(ax, (xs[2], 0.605), (0.625, 0.51))
    arrow(ax, (xs[3], 0.605), (0.87, 0.51))

    box(ax, 0.5, 0.235, 0.62, 0.115,
        "Modelo de traspaso (función cerrada, sin entrenamiento)\n"
        "M(φ) = B − (1−φ)·(t/100)·V\n"
        "φ = 0 absorción total · φ = 1 pass-through completo",
        fc="#FFF7E6", ec="#b8860b", fs=8.6, weight="bold")
    arrow(ax, (0.625, 0.400), (0.56, 0.295))
    box(ax, 0.5, 0.055, 0.62, 0.075, "Margen por escenario y punto de "
        "equilibrio φ*\npor segmento y por celda (Q4 y ficha Q2)", fs=8.2)
    arrow(ax, (0.5, 0.175), (0.5, 0.095))
    fig.savefig(FIG_DIR / "diagrama_modelo.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig. 5 — diagrama_encoding.png
# ---------------------------------------------------------------------------
def fig_encoding(cells, clusters, colors):
    fig = plt.figure(figsize=(10.5, 5.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], hspace=0.42,
                          wspace=0.16, left=0.02, right=0.98, top=0.90,
                          bottom=0.09)
    fig.suptitle("Codificación visual: Q1 (izquierda) y Q4 (derecha)",
                 fontsize=12, weight="bold")

    # --- Panel Q1: canales visuales -------------------------------------
    axl = fig.add_subplot(gs[:, 0]); axl.axis("off"); axl.grid(False)
    axl.set_xlim(0, 1); axl.set_ylim(0, 1)
    axl.set_title("Q1 · Espacio latente (dispersión)", fontsize=10.5,
                  weight="bold", loc="left")
    rows = [
        ("→", "Eje X = PC1 ≈ Arancel  (derecha = más arancel)"),
        ("↑", "Eje Y = PC2 ≈ Retraso  (arriba = más retraso)"),
        ("dots", "Color = clúster  (alternativa: vulnerabilidad en rojos)"),
        ("size", "Tamaño = volumen de ventas  (escala √ del área)"),
        ("shapes", "Forma = clúster  (lectura sin color)"),
        ("rings", "Clic = anillo cian (celda) + 5 anillos dorados (KNN) → ficha Q2"),
        ("quad", "Líneas x=0, y=0 = 4 cuadrantes  (sup. der. VULNERABLE · inf. izq. SANO)"),
    ]
    y = 0.88
    for glyph, text in rows:
        if glyph == "dots":
            for j, cl in enumerate(clusters[:4]):
                axl.scatter(0.035 + j * 0.030, y, s=55, c=colors[cl["cluster"]],
                            edgecolors="#222", linewidths=0.5, zorder=3)
        elif glyph == "size":
            for j, s in enumerate([20, 60, 140]):
                axl.scatter(0.045 + j * 0.038, y, s=s, c="#bbbbbb",
                            edgecolors="#222", linewidths=0.5, zorder=3)
        elif glyph == "shapes":
            for j, m in enumerate(MARKERS[:4]):
                axl.scatter(0.035 + j * 0.030, y, s=55, c="#bbbbbb", marker=m,
                            edgecolors="#222", linewidths=0.5, zorder=3)
        elif glyph == "rings":
            axl.scatter(0.045, y, s=120, facecolors="none", edgecolors=SEL_COLOR,
                        linewidths=2.0, zorder=3)
            axl.scatter(0.095, y, s=95, facecolors="none", edgecolors=KNN_COLOR,
                        linewidths=1.8, zorder=3)
        elif glyph == "quad":
            axl.plot([0.02, 0.125], [y, y], color="#888", lw=1.0, ls="--")
            axl.plot([0.0725, 0.0725], [y - 0.035, y + 0.035], color="#888",
                     lw=1.0, ls="--")
        else:
            axl.text(0.07, y, glyph, fontsize=16, ha="center", va="center",
                     color=BAR_BLUE, weight="bold")
        axl.text(0.16, y, text, fontsize=9.3, va="center")
        y -= 0.135

    # --- Panel Q4 arriba: barras real vs phi ------------------------------
    axb = fig.add_subplot(gs[0, 1])
    segs = ["Seg. A", "Seg. B", "Seg. C"]
    real, phi = [8.0, 5.5, -1.5], [9.6, 7.6, 1.4]
    x = np.arange(3); w = 0.36
    axb.bar(x - w / 2, real, w, color=GRAY_REAL, label="real (φ=0)")
    axb.bar(x + w / 2, phi, w,
            color=[GREEN_PHI if v >= 0 else LEAK_COLOR for v in phi],
            label="escenario φ")
    axb.bar(x[2] - w / 2, real[2], w, color=LEAK_COLOR)   # perdida en rojo
    axb.axhline(0, color=LEAK_COLOR, ls="--", lw=0.9, alpha=0.6)
    axb.set_xticks(x, segs, fontsize=8); axb.tick_params(labelsize=8)
    axb.set_ylabel("Margen (%)", fontsize=8.5)
    axb.set_title("Q4 · Barras: gris = real (φ=0) · verde = escenario φ · "
                  "rojo = pérdida", fontsize=8.8, weight="bold", loc="left")

    # --- Panel Q4 abajo: curva de traspaso --------------------------------
    axc = fig.add_subplot(gs[1, 1])
    ph = np.linspace(0, 1, 11)
    # un segmento arranca en pérdida (a<0) para mostrar el punto de salida
    a_b = [(-1.6, 4.0, "Seg. A"), (2.4, 2.4, "Seg. B"), (5.5, 0.9, "Seg. C")]
    for (a, b, name), col in zip(a_b, PALETTE):
        axc.plot(ph, a + b * ph, color=col, lw=2.0)
        axc.text(1.015, a + b, name, fontsize=7.6, color=col, va="center")
        if a < 0 and b > 1e-9:                         # sale de pérdida
            axc.plot([min(1, -a / b)], [0], "o", ms=6, color=col, zorder=4)
    axc.axhline(0, color=LEAK_COLOR, ls="--", lw=1.4)
    axc.text(0.02, 0.35, "línea roja = margen 0 (pérdida)", fontsize=7.6,
             color=LEAK_COLOR)
    axc.text(0.40, -1.35, "punto = φ que sale de pérdida", fontsize=7.6,
             color=MUTED)
    axc.set_xlim(0, 1.14); axc.tick_params(labelsize=8)
    axc.set_xlabel("Traspaso φ", fontsize=8.5)
    axc.set_ylabel("Margen (%)", fontsize=8.5)
    axc.set_title("Q4 · Curva: pendiente = exposición · punto = sale de pérdida",
                  fontsize=8.6, weight="bold", loc="left")
    fig.savefig(FIG_DIR / "diagrama_encoding.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Q1 scatter reutilizable (base de vista_general, caso_q1_pca y caso_knn)
# ---------------------------------------------------------------------------
def draw_q1(ax, cells, colors, quad_labels=True, alpha=0.9, lw_pt=0.5,
            axis_labels=True, fs_quad=8.0):
    xs = np.array([c["pca_x"] for c in cells])
    ys = np.array([c["pca_y"] for c in cells])
    ss = sizes_sqrt([c["volume"] for c in cells])
    for cl in sorted({c["cluster"] for c in cells}):
        m = [i for i, c in enumerate(cells) if c["cluster"] == cl]
        ax.scatter(xs[m], ys[m], s=ss[m], c=colors[cl],
                   marker=MARKERS[cl % len(MARKERS)], edgecolors="#222222",
                   linewidths=lw_pt, alpha=alpha, zorder=2)
    ax.axhline(0, color="#888888", lw=1.0, ls="--", zorder=1)
    ax.axvline(0, color="#888888", lw=1.0, ls="--", zorder=1)
    if quad_labels:
        ax.text(0.985, 0.975, "Arancel alto + Retraso alto\nVULNERABLE",
                transform=ax.transAxes, ha="right", va="top", fontsize=fs_quad,
                color=LEAK_COLOR, weight="bold")
        ax.text(0.015, 0.03, "Arancel bajo + Retraso bajo\nSANO",
                transform=ax.transAxes, ha="left", va="bottom",
                fontsize=fs_quad, color="#1e8449", weight="bold")
    if axis_labels:
        ax.set_xlabel("PC1 ≈ Arancel  (derecha = más)")
        ax.set_ylabel("PC2 ≈ Retraso  (arriba = más)")
    return xs, ys, ss


def rings(ax, xs, ys, ss, sel_idx, neigh_idx):
    for j in neigh_idx:
        ax.scatter(xs[j], ys[j], s=ss[j] * 3.2, facecolors="none",
                   edgecolors=KNN_COLOR, linewidths=2.0, zorder=4)
    ax.scatter(xs[sel_idx], ys[sel_idx], s=ss[sel_idx] * 4.5,
               facecolors="none", edgecolors=SEL_COLOR, linewidths=2.4,
               zorder=5)


def cluster_handles(clusters, colors):
    return [Line2D([], [], linestyle="", marker=MARKERS[c["cluster"] % 7],
                   markersize=8, markerfacecolor=colors[c["cluster"]],
                   markeredgecolor="#222222", markeredgewidth=0.5,
                   label=short_label(c)) for c in clusters]


# ---------------------------------------------------------------------------
# Fig. 4 — vista_general.png (composición 2x2 de las 4 vistas)
# ---------------------------------------------------------------------------
PROFILE_COLS = [("Arancel", "tariff", "%"), ("Retraso", "late_rate", "p"),
                ("Descuento", "discount", "p"), ("Volumen", "volume", "$"),
                ("Margen", "margin_pct", "%"), ("Erosión", "erosion_pct", "%")]


def fmt_feat(v, kind):
    if kind == "%":
        return f"{v:.1f}%"
    if kind == "p":
        return f"{v * 100:.0f}%"
    return f"${v / 1e3:.0f}K" if abs(v) >= 1e3 else f"${v:.0f}"


def fig_vista_general(cells, clusters, meta, colors, idx):
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.4))
    fig.subplots_adjust(top=0.855, bottom=0.075, left=0.06, right=0.985,
                        hspace=0.42, wspace=0.24)
    fig.suptitle(
        f"AMLLAP — {meta['n_cells']} celdas ({meta['n_products']} productos) · "
        f"PCA {meta['pca_var_sum'] * 100:.1f} % var · "
        f"silueta {meta['silhouette']:.3f} · k={meta['k']}",
        fontsize=13, weight="bold", y=0.985)
    fig.legend(handles=cluster_handles(clusters, colors), loc="upper center",
               bbox_to_anchor=(0.5, 0.955), ncol=4, fontsize=8.5,
               frameon=False)

    # ① Q1: espacio latente con seleccion + KNN
    ax = axes[0, 0]
    xs, ys, ss = draw_q1(ax, cells, colors, fs_quad=7.2)
    sel = find_cell(cells, "Nike Men's Fingertrap", "Europe")
    rings(ax, xs, ys, ss, sel, idx[sel][1:6])
    ax.set_title("Q1 · Espacio latente (PCA) — celda seleccionada y vecinos KNN",
                 fontsize=10, weight="bold", loc="left")

    # ② Q2: perfil de cluster (heatmap z-score, replica de renderClusterProfile)
    ax = axes[0, 1]; ax.grid(False)
    ids = [c["cluster"] for c in clusters]
    means = {}
    for co in clusters:
        cc = [c["volume"] for c in cells if c["cluster"] == co["cluster"]]
        means[co["cluster"]] = {"tariff": co["tariff"], "late_rate": co["late_rate"],
                                "discount": co["discount"], "volume": np.mean(cc),
                                "margin_pct": co["margin_pct"],
                                "erosion_pct": co["erosion_pct"]}
    Z = np.zeros((len(ids), len(PROFILE_COLS)))
    for j, (_, key, _) in enumerate(PROFILE_COLS):
        vals = np.array([means[i][key] for i in ids], dtype=float)
        Z[:, j] = (vals - vals.mean()) / (vals.std(ddof=1) or 1.0)
    ax.imshow(Z, cmap="RdBu_r", vmin=-2.2, vmax=2.2, aspect="auto")
    ax.set_xticks(range(len(PROFILE_COLS)),
                  [c[0] for c in PROFILE_COLS], fontsize=8.5)
    ax.set_yticks(range(len(ids)),
                  [f"{'(!) ' if c.get('is_leak') else ''}C{c['cluster']}"
                   for c in clusters], fontsize=9)
    for t, c in zip(ax.get_yticklabels(), clusters):
        t.set_color(colors[c["cluster"]]); t.set_weight("bold")
    for i, cid in enumerate(ids):
        for j, (_, key, kind) in enumerate(PROFILE_COLS):
            ax.text(j, i, fmt_feat(means[cid][key], kind), ha="center",
                    va="center", fontsize=7.8,
                    color="white" if abs(Z[i, j]) > 1.3 else INK)
    ax.set_title("Q2 · Perfil de clúster (firma; color = z-score, rojo = alto)",
                 fontsize=10, weight="bold", loc="left")

    # ③ Q3: poblacion por mercado
    ax = axes[1, 0]
    mk, cnt = np.unique([c["market"] for c in cells], return_counts=True)
    o = np.argsort(-cnt)
    ax.bar(mk[o], cnt[o], color=BAR_BLUE, width=0.62)
    for i, v in enumerate(cnt[o]):
        ax.text(i, v + 1.2, str(v), ha="center", fontsize=8.5, color=MUTED)
    ax.set_ylabel("nº de celdas producto×mercado")
    ax.tick_params(axis="x", labelsize=9)
    ax.set_title("Q3 · Población: celdas por mercado", fontsize=10,
                 weight="bold", loc="left")

    # ④ Q4: barras real vs phi=0.5 por mercado
    ax = axes[1, 1]
    segs = {}
    for c in cells:
        s = segs.setdefault(c["market"], [0.0, 0.0, 0.0])
        s[0] += c["gross_profit"]; s[1] += (c["tariff"] / 100) * c["volume"]
        s[2] += c["volume"]
    names = sorted(segs, key=lambda k: (segs[k][0] - segs[k][1]) / segs[k][2])
    real = [100 * (segs[k][0] - segs[k][1]) / segs[k][2] for k in names]
    PHI = 0.5
    mphi = [100 * (segs[k][0] - (1 - PHI) * segs[k][1]) / segs[k][2]
            for k in names]
    x = np.arange(len(names)); w = 0.38
    ax.bar(x - w / 2, real, w, color=GRAY_REAL, label="real (φ=0, absorción)")
    ax.bar(x + w / 2, mphi, w,
           color=[GREEN_PHI if v >= 0 else LEAK_COLOR for v in mphi],
           label=f"escenario φ={PHI:.0%}")
    ax.axhline(0, color=LEAK_COLOR, ls="--", lw=0.9, alpha=0.6)
    ax.set_xticks(x, names, fontsize=9)
    ax.set_ylabel("Margen (% de ventas)")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.set_title(f"Q4 · Traspaso φ: margen real vs. escenario φ={PHI:.0%}",
                 fontsize=10, weight="bold", loc="left")

    fig.savefig(FIG_DIR / "vista_general.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig. 6 — caso_q1_pca.png
# ---------------------------------------------------------------------------
def fig_caso_q1(cells, clusters, colors):
    fig, ax = plt.subplots(figsize=(8.6, 6.6))
    draw_q1(ax, cells, colors, fs_quad=9.5)
    n = {c["cluster"]: c["n_celdas"] for c in clusters}
    handles = [Line2D([], [], linestyle="", marker=MARKERS[c["cluster"] % 7],
                      markersize=8, markerfacecolor=colors[c["cluster"]],
                      markeredgecolor="#222222", markeredgewidth=0.5,
                      label=f"{short_label(c)} (n={n[c['cluster']]})")
               for c in clusters]
    ax.legend(handles=handles, loc="upper left", fontsize=8, frameon=True,
              framealpha=0.92)
    ax.set_title("Q1 · Espacio latente (PCA): el clúster de fuga de margen "
                 "domina el cuadrante vulnerable", fontsize=10.5,
                 weight="bold", loc="left")
    fig.savefig(FIG_DIR / "caso_q1_pca.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig. 7 — caso_q4_curva.png
# ---------------------------------------------------------------------------
def fig_caso_q4(cells):
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    segs = {}
    for c in cells:
        s = segs.setdefault(c["market"], [0.0, 0.0, 0.0])
        s[0] += c["gross_profit"]; s[1] += (c["tariff"] / 100) * c["volume"]
        s[2] += c["volume"]
    names = sorted(segs)                              # orden fijo (identidad)
    # a = margen a phi=0 (absorbe) ; a+b = margen a phi=1 (= bruto) ; b = pendiente
    ab = {k: (100 * (segs[k][0] - segs[k][1]) / segs[k][2],
              100 * segs[k][1] / segs[k][2]) for k in names}
    ph = np.linspace(0, 1, 11)
    for k, col in zip(names, PALETTE):
        a, b = ab[k]
        ax.plot(ph, a + b * ph, color=col, lw=2.2, zorder=2)
        ax.text(-0.025, a, f"{k}  {a:.1f}%", ha="right", va="center",
                fontsize=8.3, color=col, weight="bold")
        ax.plot([1.0], [a + b], "o", ms=6, color=col, zorder=4)   # margen bruto (phi=1)
        # punto de salida de perdida solo si el segmento arranca en perdida
        if a < 0 and b > 1e-9:
            ax.plot([min(1, -a / b)], [0], "o", ms=7, color=col, zorder=5)
    ax.axhline(0, color=LEAK_COLOR, ls="--", lw=1.6, zorder=1)
    ax.text(0.99, 0.3, "margen 0 (pérdida)", ha="right", fontsize=8.4,
            color=LEAK_COLOR)
    eu = ab["Europe"]
    ax.annotate("Europa: pendiente más pronunciada = más expuesta;\n"
                "a φ=1 recupera su arancel (margen bruto %.1f %%)" % (eu[0] + eu[1]),
                xy=(1.0, eu[0] + eu[1]), xytext=(0.30, 4.6), fontsize=8.4,
                color=INK, arrowprops=dict(arrowstyle="->", color=MUTED))
    ax.set_xlim(-0.32, 1.08); ax.set_ylim(-0.6, None)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0],
                  ["0 %", "25 %", "50 %", "75 %", "100 %"])
    ax.set_xlabel("Traspaso φ (fracción del arancel trasladada al precio)")
    ax.set_ylabel("Margen (% de ventas)")
    ax.set_title("Q4 · Curva de traspaso por mercado: pendiente = exposición al "
                 "arancel · a φ=1 el margen vuelve al bruto", fontsize=10.0,
                 weight="bold", loc="left")
    fig.savefig(FIG_DIR / "caso_q4_curva.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig. 8 — caso_knn.png
# ---------------------------------------------------------------------------
def fig_caso_knn(cells, clusters, colors, idx):
    fig = plt.figure(figsize=(11.5, 5.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1], wspace=0.06,
                          left=0.06, right=0.985, top=0.90, bottom=0.11)
    sel = find_cell(cells, "Nike Men's Free 5.0+", "LATAM")
    neigh = list(idx[sel][1:6])
    cell, cl = cells[sel], {c["cluster"]: c for c in clusters}

    ax = fig.add_subplot(gs[0, 0])
    xs, ys, ss = draw_q1(ax, cells, colors, quad_labels=False, alpha=0.55,
                         fs_quad=7.5)
    rings(ax, xs, ys, ss, sel, neigh)
    ax.annotate("Nike Free 5.0+ × LATAM", xy=(xs[sel], ys[sel]),
                xytext=(xs[sel] + 0.10, ys[sel] + 0.14), fontsize=9,
                weight="bold", arrowprops=dict(arrowstyle="->", color=INK))
    ax.set_title("Q1 · Espacio latente (PCA): celda seleccionada (anillo cian) "
                 "y sus 5 vecinos KNN (dorados)", fontsize=10, weight="bold",
                 loc="left")

    # ficha estilo Q2
    axr = fig.add_subplot(gs[0, 1]); axr.axis("off"); axr.grid(False)
    axr.set_xlim(0, 1); axr.set_ylim(0, 1)
    axr.add_patch(FancyBboxPatch((0.02, 0.02), 0.96, 0.96,
                                 boxstyle="round,pad=0.01", fc="#fafafa",
                                 ec="#bbbbbb", lw=1.0))
    own = cl[cell["cluster"]]
    lines = [
        ("Q2 · Ficha de detalle", 11, "bold", INK),
        (cell["product"], 10, "bold", INK),
        (f"Mercado: {cell['market']}", 9, "normal", INK),
        (f"Clúster: {short_label(own)}", 9, "bold", colors[cell["cluster"]]),
        (f"Margen: {cell['margin_pct']:.1f} %   ·   "
         f"Arancel AHS: {cell['tariff']:.2f} %", 9, "normal", INK),
        (f"(margen medio de su clúster: {own['margin_pct']:.1f} % · "
         f"erosión agregada {own['erosion_pct']:.1f} %)", 8, "normal", MUTED),
        ("Vecinos KNN (matriz 4D):", 9.5, "bold", INK),
    ]
    y = 0.92
    for text, fs, w, tc in lines:
        axr.text(0.07, y, text, fontsize=fs, weight=w, color=tc, va="top",
                 wrap=True)
        y -= 0.082 if fs >= 9 else 0.070
    for j in neigh:
        nb = cells[j]
        axr.scatter(0.095, y + 0.012, s=48, c=colors[nb["cluster"]],
                    marker=MARKERS[nb["cluster"] % 7], edgecolors="#222",
                    linewidths=0.5)
        prod = nb["product"][:30] + ("…" if len(nb["product"]) > 30 else "")
        axr.text(0.145, y, f"C{nb['cluster']} · {prod} · {nb['market']} · "
                 f"m {nb['margin_pct']:.1f} %", fontsize=7.9, va="center")
        y -= 0.074
    n_c0 = sum(1 for j in neigh if cells[j]["cluster"] == 0)
    axr.text(0.07, y - 0.01, f"{n_c0} de 5 vecinos pertenecen a C0 (sano):\n"
             "celda fronteriza; leer la etiqueta junto al vecindario.",
             fontsize=8.6, style="italic", color=INK, va="top")
    fig.savefig(FIG_DIR / "caso_knn.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
def run():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    cells, clusters, meta, colors = load_tool()
    idx = knn_indices()
    fig_preproc();  print("[1/8] diagrama_preprocesamiento.png")
    fig_pipeline(); print("[2/8] diagrama_pipeline.png")
    fig_modelo();   print("[3/8] diagrama_modelo.png")
    fig_vista_general(cells, clusters, meta, colors, idx)
    print("[4/8] vista_general.png")
    fig_encoding(cells, clusters, colors); print("[5/8] diagrama_encoding.png")
    fig_caso_q1(cells, clusters, colors); print("[6/8] caso_q1_pca.png")
    fig_caso_q4(cells);                   print("[7/8] caso_q4_curva.png")
    fig_caso_knn(cells, clusters, colors, idx); print("[8/8] caso_knn.png")
    print(f"OK -> {FIG_DIR}")


if __name__ == "__main__":
    run()
