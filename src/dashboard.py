"""
Dashboard de Resiliencia Financiera ante Aranceles AHS — DataCo Global.

Pagina unica, 4 cuadrantes, data linking total (Streamlit + Plotly):

  Q1 (sup-izq): Espacio Latente PCA por categoria (perfil logistico-arancelario).
  Q2 (sup-der): Ficha de detalle dinamica de la categoria seleccionada en Q1.
  Q3 (inf-izq): Distribucion global de la poblacion; click en barra -> resalta Q1.
  Q4 (inf-der): Simulador de impacto arancelario AHS (beneficio teorico vs neto).

Fuentes (generadas por src/export_dashboard_data.py):
  - data/processed/dataco_merged.csv   (transaccional, nivel orden)
  - data/processed/feature_matrix.csv  (categoria x features escaladas)
  - data/processed/embeddings_umap.csv (categoria x PCA + cluster)

Interactividad: se usa la API NATIVA de seleccion de Streamlit
(`st.plotly_chart(..., on_select="rerun")`, disponible desde 1.35) en lugar
del componente externo `streamlit-plotly-events`: misma capacidad de
data-linking, sin dependencia adicional y compatible con Streamlit 1.58.

Uso:
    streamlit run src/dashboard.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA

# Permite ejecutar con `streamlit run src/dashboard.py` (sin -m): agrega la
# raiz del proyecto al path para poder importar `src.config`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

# ---------------------------------------------------------------------------
# Tema visual consistente
# ---------------------------------------------------------------------------
BG_PAGE = "#0F1117"
BG_PLOT = "#1A1C2A"
GRID = "#2D2D3D"
ZEROLINE = "#4A4A6A"
FONT = dict(family="Arial", color="#E8E8E8", size=11)
BLUE = "#2E5FA3"
GREEN = "#27AE60"
ORANGE = "#F39C12"
RED = "#E74C3C"
GOLD = "#E8D44D"
GREY = "#95A5A6"
SYMBOLS = ["circle", "square", "diamond", "cross", "triangle-up", "star"]

st.set_page_config(
    page_title="DataCo | Resiliencia Arancelaria AHS",
    page_icon="🌐",
    layout="wide",
)


def style_fig(fig: go.Figure, height: int = 420) -> go.Figure:
    """Aplica el tema oscuro del proyecto a cualquier figura Plotly."""
    fig.update_layout(
        paper_bgcolor=BG_PAGE,
        plot_bgcolor=BG_PLOT,
        font=FONT,
        height=height,
        margin=dict(t=40, l=10, r=10, b=10),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=ZEROLINE)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=ZEROLINE)
    return fig


def q_title(text: str) -> None:
    """Titulo de cuadrante (HTML, azul del proyecto)."""
    st.markdown(
        f"<div style='color:{BLUE};font-weight:bold;font-size:14px;"
        f"margin-bottom:4px'>{text}</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Sincronizacion de estado entre cuadrantes
# ---------------------------------------------------------------------------
if "selected_categories" not in st.session_state:
    st.session_state["selected_categories"] = []
if "q3_filter_value" not in st.session_state:
    st.session_state["q3_filter_value"] = None
if "q3_filter_col" not in st.session_state:
    st.session_state["q3_filter_col"] = None


# ---------------------------------------------------------------------------
# Carga de datos (cacheada) + deteccion flexible de columnas
# ---------------------------------------------------------------------------
def find_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """Busca la primera columna que coincida (case-insensitive) con candidates."""
    lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    # Coincidencia parcial como ultimo recurso.
    for cand in candidates:
        for c in df.columns:
            if cand.lower() in c.lower():
                return c
    return None


@st.cache_data(ttl=3600)
def load_merged() -> pd.DataFrame:
    """Carga el transaccional con dtypes optimizados (categorias + float32)."""
    path = config.DATACO_MERGED_CSV
    head = pd.read_csv(path, nrows=200)
    dtypes: dict[str, str] = {}
    for c in head.columns:
        if pd.api.types.is_numeric_dtype(head[c]) and c not in ("order_year", "year"):
            dtypes[c] = "float32"
        else:
            dtypes[c] = "category"
    return pd.read_csv(path, dtype=dtypes)


@st.cache_data(ttl=3600)
def load_feature_matrix() -> pd.DataFrame:
    return pd.read_csv(config.FEATURE_MATRIX_CSV)


@st.cache_data(ttl=3600)
def load_embeddings() -> pd.DataFrame:
    return pd.read_csv(config.EMBEDDINGS_UMAP_CSV)


@st.cache_data(ttl=3600)
def compute_pca(feature_matrix: pd.DataFrame) -> tuple[pd.DataFrame, tuple]:
    """Calcula PCA(2) sobre las features escaladas de la matriz de categorias.

    ### MATEMATICA ### -- PCA (Principal Component Analysis):
    # Encuentra las direcciones ortogonales de maxima varianza del espacio
    # n-dimensional de features:
    #   X_centrado = X - mu  ;  Sigma = (1/n) X_centrado^T @ X_centrado
    #   Sigma v = lambda v   (eigendescomposicion)
    # PC1 = eigenvector de mayor lambda (mas varianza explicada); PC2 ortogonal
    # a PC1 con la segunda mayor. La distancia euclidiana en (PC1, PC2)
    # aproxima la similitud real entre categorias en el espacio original.
    """
    cols = [
        c for c in feature_matrix.columns
        if c.endswith(("_scaled", "_robust", "_log_scaled")) or c.startswith("region_")
    ]
    X = feature_matrix[cols].fillna(0.0).to_numpy()
    pca = PCA(n_components=2, random_state=config.RANDOM_STATE)
    coords = pca.fit_transform(X)
    out = feature_matrix[["product_category"]].copy()
    out["pca_x"] = coords[:, 0]
    out["pca_y"] = coords[:, 1]
    return out, tuple(pca.explained_variance_ratio_)


def minmax(series: pd.Series, lo: float, hi: float) -> np.ndarray:
    """Normaliza una serie al rango [lo, hi] (para el tamano de los puntos)."""
    s = series.to_numpy(dtype=float)
    rng = s.max() - s.min()
    if rng == 0:
        return np.full_like(s, (lo + hi) / 2)
    return lo + (s - s.min()) / rng * (hi - lo)


def get_selected_categories(event) -> list[str]:
    """Extrae los product_category de un evento de seleccion nativo de Plotly."""
    cats: list[str] = []
    if event and isinstance(event, dict):
        sel = event.get("selection") or {}
        for p in sel.get("points", []):
            cd = p.get("customdata")
            # Solo cuentan los puntos con customdata categórica (str): así las
            # trazas de texto/leyenda no contaminan la selección.
            if cd and isinstance(cd[0], str):
                cats.append(cd[0])
            elif not cd and isinstance(p.get("x"), str):
                cats.append(p["x"])
    # Preserva orden, elimina duplicados.
    return list(dict.fromkeys(cats))


# --- Carga con manejo de errores -------------------------------------------
missing = [
    p for p in (config.DATACO_MERGED_CSV, config.FEATURE_MATRIX_CSV, config.EMBEDDINGS_UMAP_CSV)
    if not Path(p).exists()
]
if missing:
    st.error(
        "Faltan archivos procesados para el dashboard:\n\n"
        + "\n".join(f"- `{p}`" for p in missing)
        + "\n\nEjecuta primero el puente de datos:\n\n"
        "```bash\npython -m src.export_dashboard_data\n```\n"
        "(requiere haber corrido `python -m src.run_all`)."
    )
    st.stop()

dataco = load_merged()
feature_matrix = load_feature_matrix()
embeddings = load_embeddings()

# Resolucion flexible de nombres de columna del transaccional.
COL = {
    "category": find_col(dataco, ["Category Name", "Product Category Name"]),
    "country": find_col(dataco, ["Order Country", "Customer Country"]),
    "market": find_col(dataco, ["Market", "Order Region"]),
    "year": find_col(dataco, ["order_year", "year"]),
    "profit": find_col(dataco, ["Order Profit Per Order", "Benefit per order"]),
    "neta": find_col(dataco, ["Ganancia_Neta", "Ganancia_Neta_Arancelaria"]),
    "ahs": find_col(dataco, ["ahs_rate", "Avg_Tariff_Rate"]),
    "ship_real": find_col(dataco, ["Days for shipping (real)"]),
    "ship_sched": find_col(dataco, ["Days for shipment (scheduled)", "Days for shipping (scheduled)"]),
    "late": find_col(dataco, ["Late_delivery_risk"]),
    "delivery_status": find_col(dataco, ["Delivery Status"]),
    "ship_mode": find_col(dataco, ["Shipping Mode"]),
    "price": find_col(dataco, ["Product Price"]),
    "qty": find_col(dataco, ["Order Item Quantity"]),
}
for key, val in COL.items():
    if val is None:
        st.warning(
            f"No se encontro la columna '{key}'. Columnas disponibles: "
            f"{list(dataco.columns)}"
        )

pca_coords, var_ratio = compute_pca(feature_matrix)
# Une las coordenadas PCA recalculadas con los agregados crudos del embedding.
emb = embeddings.merge(
    pca_coords, on="product_category", how="left", suffixes=("", "_calc")
)
if "pca_x_calc" in emb.columns:  # prioriza las coords recalculadas (con varianza)
    emb["pca_x"] = emb["pca_x_calc"]
    emb["pca_y"] = emb["pca_y_calc"]


# ===========================================================================
# BARRA SUPERIOR: titulo + filtros globales
# ===========================================================================
st.markdown(
    f"<h2 style='color:#E8E8E8;margin-bottom:0'>🌐 Resiliencia Financiera ante "
    f"Aranceles AHS — <span style='color:{BLUE}'>DataCo Global</span></h2>"
    f"<div style='color:#8A8A9A;font-size:12px'>Diagnostico de impacto "
    f"arancelario sobre {config.ORIGINAL_ORDER_COUNT:,} ordenes (2015–2018)</div>",
    unsafe_allow_html=True,
)

fc1, fc2, fc3, fc4 = st.columns(4)
years_all = sorted(int(y) for y in dataco[COL["year"]].dropna().unique())
regions_all = sorted(dataco[COL["market"]].dropna().unique().tolist())
modes_all = sorted(dataco[COL["ship_mode"]].dropna().unique().tolist())

with fc1:
    sel_years = st.multiselect("Año de orden", years_all, default=years_all, key="f_year")
with fc2:
    sel_regions = st.multiselect("Región de mercado", regions_all, default=regions_all, key="f_region")
with fc3:
    sel_modes = st.multiselect("Modo de envío", modes_all, default=modes_all, key="f_mode")

# Aplica filtros globales (afectan Q3 y Q4).
dataco_f = dataco[
    dataco[COL["year"]].astype(int).isin(sel_years if sel_years else years_all)
    & dataco[COL["market"]].isin(sel_regions if sel_regions else regions_all)
    & dataco[COL["ship_mode"]].isin(sel_modes if sel_modes else modes_all)
]

with fc4:
    if dataco_f.empty:
        st.info("Sin registros para los filtros actuales.")
    else:
        st.markdown(
            f"<div style='background:{BG_PLOT};border:1px solid {GRID};"
            f"border-radius:6px;padding:8px;font-size:12px'>"
            f"<b style='color:{GOLD}'>Registros activos:</b> "
            f"{len(dataco_f):,} de {config.ORIGINAL_ORDER_COUNT:,}<br>"
            f"<b style='color:{GOLD}'>Categorías:</b> {dataco_f[COL['category']].nunique()} | "
            f"<b style='color:{GOLD}'>Países:</b> {dataco_f[COL['country']].nunique()}"
            f"</div>",
            unsafe_allow_html=True,
        )

if dataco_f.empty:
    st.stop()

# Pérdida por arancel por categoria (para tamano/anotaciones de Q1).
emb["perdida_arancel"] = emb["ganancia_base_mean"] - emb["ganancia_neta_mean"]


# ---------------------------------------------------------------------------
# Linking inverso Q3 -> Q1: categorias a resaltar segun la barra clicada
# ---------------------------------------------------------------------------
### MATEMATICA ### -- Linking inverso (Q3 -> Q1):
# Va de la distribucion macro (nivel transaccional, 180K ordenes) hacia la
# estructura latente (nivel categoria). Logica: al seleccionar un segmento de
# la poblacion, se identifican las categorias que CONCENTRAN ese comportamiento
# y se localizan en el espacio PCA para ver si forman un cluster coherente
# (patron sistemico) o estan dispersas (idiosincratico).
def highlight_from_q3(var_label: str, value, emb_df: pd.DataFrame,
                      trans: pd.DataFrame) -> list[str]:
    if value is None:
        return []
    cat = COL["category"]
    if var_label == "Estado de Entrega":
        v = str(value).lower()
        if "late" in v or "tard" in v:
            return emb_df.loc[emb_df["late_delivery_rate_raw"] > 0.55, "product_category"].tolist()
        if "time" in v or "advance" in v or "tiempo" in v:
            return emb_df.loc[emb_df["late_delivery_rate_raw"] < 0.45, "product_category"].tolist()
        med = emb_df["late_delivery_rate_raw"].median()
        return emb_df.loc[emb_df["late_delivery_rate_raw"] > med, "product_category"].tolist()
    if var_label == "Región de Mercado":
        return emb_df.loc[emb_df["market_region_dominant"] == value, "product_category"].tolist()
    if var_label == "Modo de Envío":
        dom = trans.groupby(cat, observed=True)[COL["ship_mode"]].agg(
            lambda s: s.mode().iat[0] if not s.mode().empty else None)
        return [c for c, m in dom.items() if m == value]
    if var_label == "Año de Orden":
        modal_year = trans.groupby(cat, observed=True)[COL["year"]].agg(
            lambda s: s.mode().iat[0] if not s.mode().empty else None)
        return [c for c, y in modal_year.items() if str(int(y)) == str(value)]
    return []


q3_var_persisted = st.session_state.get("q3_var", "Estado de Entrega")
q3_event_persisted = st.session_state.get("q3_chart")
q3_value = None
if q3_event_persisted:
    picked = get_selected_categories(q3_event_persisted)
    q3_value = picked[0] if picked else None
highlight_categories = highlight_from_q3(q3_var_persisted, q3_value, emb, dataco_f)


# ===========================================================================
# FILA 1: Q1 (espacio latente) + Q2 (ficha de detalle)
# ===========================================================================
row1_col1, row1_col2 = st.columns(2)

# --------------------------- Q1 --------------------------------------------
with row1_col1:
    with st.container(border=True):
        q_title("① Espacio Latente PCA — Perfil Logístico-Arancelario por Categoría")

        sizes = minmax(emb["total_sales_volume_raw"], 10, 30)
        if highlight_categories:
            opac = np.where(emb["product_category"].isin(highlight_categories), 1.0, 0.15)
        else:
            opac = np.full(len(emb), 0.9)
        symbols = [SYMBOLS[int(c) % len(SYMBOLS)] for c in emb["cluster_km"]]
        customdata = np.column_stack([
            emb["product_category"], emb["cluster_km"],
            emb["late_delivery_rate_raw"] * 100, emb["avg_tariff_rate_raw"],
            emb["ganancia_neta_mean"], emb["ganancia_base_mean"], emb["perdida_arancel"],
        ])

        # Subconjunto a ETIQUETAR: 50 rótulos a la vez se solapan, y "top por
        # volumen" caen en el mismo cúmulo. Se rotulan con SEPARACIÓN ESPACIAL:
        # siempre las seleccionadas y las de mayor pérdida (rojo); el resto se
        # añade por importancia solo si está lo bastante lejos de las ya
        # rotuladas. La identidad completa está siempre en el hover.
        worst = list(emb.nlargest(3, "perdida_arancel")["product_category"])
        selected_now = st.session_state.get("selected_categories", [])
        forced = list(dict.fromkeys(list(selected_now) + worst))
        extra_pool = list(highlight_categories) + list(
            emb.sort_values("total_sales_volume_raw", ascending=False)["product_category"]
        )
        _xy = emb.set_index("product_category")[["pca_x", "pca_y"]]
        _min_sep = 0.10 * max(emb["pca_x"].max() - emb["pca_x"].min(),
                              emb["pca_y"].max() - emb["pca_y"].min())

        def _far_enough(cat: str, chosen: list[str]) -> bool:
            x, y = _xy.loc[cat]
            return all(
                (x - _xy.loc[c, "pca_x"]) ** 2 + (y - _xy.loc[c, "pca_y"]) ** 2
                >= _min_sep ** 2 for c in chosen
            )

        chosen_labels = list(dict.fromkeys(forced))
        for _cat in extra_pool:
            if len(chosen_labels) >= 9:
                break
            if _cat not in chosen_labels and _far_enough(_cat, chosen_labels):
                chosen_labels.append(_cat)
        lab = emb[emb["product_category"].isin(chosen_labels)].copy()
        worst_set = set(worst)
        lab_colors = [RED if c in worst_set else "#E8E8E8" for c in lab["product_category"]]

        fig1 = go.Figure()
        # Traza principal: SOLO marcadores. La identidad va en el tooltip.
        fig1.add_trace(go.Scatter(
            x=emb["pca_x"], y=emb["pca_y"], mode="markers",
            marker=dict(
                size=sizes, symbol=symbols, opacity=opac,
                color=emb["late_delivery_rate_raw"], colorscale="RdYlGn_r",
                cmin=0.3, cmax=0.75, line=dict(width=0.6, color="#0F1117"),
                colorbar=dict(
                    title=dict(text="Riesgo Logístico<br>(Entrega Tardía)", font=dict(size=10)),
                    thickness=12, len=0.72, y=0.40, yanchor="middle", tickfont=dict(size=9),
                ),
            ),
            customdata=customdata,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Clúster: %{customdata[1]}<br>"
                "Riesgo Entrega Tardía: %{customdata[2]:.1f}%<br>"
                "Arancel Promedio: %{customdata[3]:.2f}%<br>"
                "Ganancia Neta Media: $%{customdata[4]:.2f}<br>"
                "Ganancia Base Media: $%{customdata[5]:.2f}<br>"
                "Pérdida por Arancel: $%{customdata[6]:.2f}<extra></extra>"
            ),
            showlegend=False,
        ))
        # Traza de texto: solo el subconjunto rotulable (rojo = mayor pérdida).
        fig1.add_trace(go.Scatter(
            x=lab["pca_x"], y=lab["pca_y"], mode="text",
            text=lab["product_category"], textposition="top center",
            textfont=dict(size=10, color=lab_colors),
            hoverinfo="skip", showlegend=False,
        ))
        # Leyenda manual de símbolos por clúster (horizontal, arriba).
        for c in sorted(emb["cluster_km"].unique()):
            fig1.add_trace(go.Scatter(
                x=[None], y=[None], mode="markers", name=f"Clúster {c}",
                marker=dict(symbol=SYMBOLS[int(c) % len(SYMBOLS)], size=11,
                            color="#CBD5E1", line=dict(width=0.6, color="#0F1117")),
            ))
        # Varianza explicada (abajo-izquierda, lejos de la colorbar).
        fig1.add_annotation(
            xref="paper", yref="paper", x=0.01, y=0.01, xanchor="left", yanchor="bottom",
            text=(f"PC1 {var_ratio[0]*100:.1f}% · PC2 {var_ratio[1]*100:.1f}% · "
                  f"Total {sum(var_ratio)*100:.1f}%"),
            showarrow=False, font=dict(size=9, color="#9AA0B0"),
            bgcolor="rgba(15,17,23,0.75)", borderpad=3,
        )
        fig1.update_xaxes(title_text=f"PC1 ({var_ratio[0]*100:.1f}% varianza)")
        fig1.update_yaxes(title_text=f"PC2 ({var_ratio[1]*100:.1f}% varianza)")
        style_fig(fig1, height=500)
        fig1.update_layout(
            margin=dict(t=58, l=10, r=10, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.03, x=0, xanchor="left",
                        bgcolor="rgba(26,28,42,0.85)", bordercolor="#2D2D3D",
                        borderwidth=1, font=dict(size=11)),
        )

        event_q1 = st.plotly_chart(
            fig1, key="q1_chart", on_select="rerun", selection_mode=("points", "lasso", "box"),
            width="stretch",
        )
        clicked_q1 = get_selected_categories(event_q1)
        if clicked_q1:
            st.session_state["selected_categories"] = clicked_q1
        if highlight_categories:
            st.caption(
                f"🔗 Resaltando **{len(highlight_categories)} categorías** con alta "
                f"incidencia de «{q3_value}» (desde Q3) en el espacio latente."
            )
        else:
            st.caption(
                "🏷️ Se rotulan solo las categorías clave (mayor volumen y, en "
                "rojo, mayor pérdida arancelaria). **Pasa el cursor** sobre "
                "cualquier punto para ver su nombre y perfil completo."
            )

selected_categories = st.session_state["selected_categories"]

# --------------------------- Q2 --------------------------------------------
### MATEMATICA ### -- Linking directo (Q1 -> Q2):
# El linking funciona porque filtramos dataco_merged.csv (nivel transaccional,
# ~152K filas) por las categorias seleccionadas en el espacio latente (nivel
# agregado). Esto conecta la abstraccion matematica del PCA con los datos
# reales de cada pedido individual.
with row1_col2:
    with st.container(border=True):
        q_title("② Detalle de Selección — Perfil Individual vs. Promedio de Clúster")

        if not selected_categories:
            st.markdown(
                "<div style='text-align:center;color:#8A8A9A;padding:14px'>"
                "← Haz clic (o lazo) en un punto del Espacio Latente para ver "
                "su perfil detallado</div>", unsafe_allow_html=True)
            resumen = (
                emb.groupby("cluster_km")
                .agg(N_Categorías=("product_category", "count"),
                     Arancel_Medio=("avg_tariff_rate_raw", "mean"),
                     Ganancia_Neta_Media=("ganancia_neta_mean", "mean"),
                     Riesgo_Logístico=("late_delivery_rate_raw", "mean"))
                .reset_index().rename(columns={"cluster_km": "Clúster"})
            )
            st.dataframe(
                resumen.style.format({
                    "Arancel_Medio": "{:.2f}%", "Ganancia_Neta_Media": "${:,.2f}",
                    "Riesgo_Logístico": "{:.1%}"}),
                width="stretch", hide_index=True)
        else:
            cat_col = COL["category"]
            sub = dataco_f[dataco_f[cat_col].isin(selected_categories)]
            if sub.empty:  # las categorias pueden no estar en el subset filtrado
                sub = dataco[dataco[cat_col].isin(selected_categories)]
            cl = emb.loc[emb["product_category"].isin(selected_categories), "cluster_km"]
            cluster_id = int(cl.iat[0]) if len(cl) else -1
            cats_same_cluster = emb.loc[emb["cluster_km"] == cluster_id, "product_category"]
            clus_orders = dataco[dataco[cat_col].isin(cats_same_cluster)]

            st.markdown(
                f"<b style='color:{GOLD}'>Mostrando:</b> "
                f"{', '.join(selected_categories[:3])}"
                f"{'…' if len(selected_categories) > 3 else ''} | "
                f"<b>Clúster {cluster_id}</b>", unsafe_allow_html=True)

            # Muestra a maximo 10,000 registros para los histogramas.
            sub_plot = sub.sample(10000, random_state=config.RANDOM_STATE) if len(sub) > 10000 else sub

            h1, h2 = st.columns(2)
            with h1:
                prof_sel = sub[COL["profit"]].mean()
                prof_clus = clus_orders[COL["profit"]].mean()
                figh1 = go.Figure()
                figh1.add_trace(go.Histogram(
                    x=sub_plot[COL["profit"]], marker_color=BLUE, nbinsx=40, name="Seleccion"))
                figh1.add_vline(x=prof_clus, line=dict(color=RED, width=2),
                                annotation_text=f"Clúster {cluster_id}: ${prof_clus:,.0f}",
                                annotation_font_color=RED)
                figh1.add_vline(x=prof_sel, line=dict(color=GREEN, width=2),
                                annotation_text=f"Selección: ${prof_sel:,.0f}",
                                annotation_font_color=GREEN, annotation_position="bottom right")
                figh1.update_xaxes(title_text="Beneficio por Orden (USD)")
                figh1.update_layout(title_text="Ganancia Base (Sin Aduanas)", title_font_size=11)
                style_fig(figh1, height=240)
                st.plotly_chart(figh1, width="stretch", key="q2_h1")
            with h2:
                sched = sub[COL["ship_sched"]].mean()
                real = sub[COL["ship_real"]].mean()
                # Color por retraso: rojo si real>programado, verde si no.
                late_mask = sub_plot[COL["ship_real"]] > sub_plot[COL["ship_sched"]]
                figh2 = go.Figure()
                figh2.add_trace(go.Histogram(
                    x=sub_plot.loc[~late_mask, COL["ship_real"]], marker_color=GREEN,
                    nbinsx=20, name="A tiempo"))
                figh2.add_trace(go.Histogram(
                    x=sub_plot.loc[late_mask, COL["ship_real"]], marker_color=RED,
                    nbinsx=20, name="Tardía"))
                figh2.add_vline(x=sched, line=dict(color="#3498DB", width=2, dash="dot"),
                                annotation_text=f"Programado: {sched:.1f}d",
                                annotation_font_color="#3498DB")
                figh2.add_vline(x=real, line=dict(color=RED, width=2, dash="dot"),
                                annotation_text=f"Real: {real:.1f}d",
                                annotation_font_color=RED, annotation_position="bottom right")
                figh2.update_xaxes(title_text="Días de Envío")
                figh2.update_layout(title_text="Días de Envío — Prog. vs. Real",
                                    title_font_size=11, barmode="stack")
                style_fig(figh2, height=240)
                st.plotly_chart(figh2, width="stretch", key="q2_h2")

            base = sub[COL["profit"]].mean()
            neta = sub[COL["neta"]].mean()
            impacto = base - neta
            pct = (impacto / abs(base) * 100) if base != 0 else 0
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Registros", f"{len(sub):,}")
            m2.metric("% Tardías", f"{sub[COL['late']].mean()*100:.1f}%")
            m3.metric("Gan. c/Aranceles", f"${neta:,.2f}")
            m4.metric("Impacto Arancel", f"${impacto:,.2f}", f"-{pct:.1f}%",
                      delta_color="inverse")


# ===========================================================================
# FILA 2: Q3 (poblacion general) + Q4 (simulador arancelario)
# ===========================================================================
row2_col1, row2_col2 = st.columns(2)

# --------------------------- Q3 --------------------------------------------
with row2_col1:
    with st.container(border=True):
        q_title("③ Distribución Global — Selecciona una Barra para Resaltar en el Espacio Latente")

        var_label = st.radio(
            "Variable", ["Estado de Entrega", "Modo de Envío", "Región de Mercado", "Año de Orden"],
            horizontal=True, key="q3_var", label_visibility="collapsed")

        status_colors = {
            "shipping on time": GREEN, "on time": GREEN, "a tiempo": GREEN,
            "late delivery": RED, "tardía": RED, "advance shipping": "#3498DB",
            "shipping canceled": GREY,
        }
        if var_label == "Estado de Entrega":
            grp_col = COL["delivery_status"]
            counts = dataco_f[grp_col].value_counts()
            colors = [status_colors.get(str(k).lower(), BLUE) for k in counts.index]
        elif var_label == "Modo de Envío":
            grp_col = COL["ship_mode"]
            counts = dataco_f[grp_col].value_counts()
            blues = ["#1f3a5f", "#2E5FA3", "#4a7bc8", "#7ba3d9"]
            colors = [blues[i % len(blues)] for i in range(len(counts))]
        elif var_label == "Región de Mercado":
            grp_col = COL["market"]
            counts = dataco_f[grp_col].value_counts()
            set2 = ["#66c2a5", "#fc8d62", "#8da0cb", "#e78ac3", "#a6d854"]
            colors = [set2[i % len(set2)] for i in range(len(counts))]
        else:  # Año de Orden
            grp_col = COL["year"]
            counts = dataco_f[grp_col].astype(int).value_counts().sort_index()
            colors = ["#5a3d8a", "#7b52ab", "#9b6dcc", "#bb8ded"][: len(counts)]

        total = int(counts.sum())
        pcts = [f"{n:,}<br>{n/total*100:.1f}%" for n in counts.values]
        fig3 = go.Figure(go.Bar(
            x=[str(i) for i in counts.index], y=counts.values, marker_color=colors,
            text=pcts, textposition="outside",
            customdata=[[str(i)] for i in counts.index],
            hovertemplate="<b>%{x}</b><br>Órdenes: %{y:,}<extra></extra>",
        ))
        fig3.update_yaxes(title_text="Número de Órdenes")
        fig3.add_annotation(
            xref="paper", yref="paper", x=0.99, y=0.99, xanchor="right",
            text=f"Total mostrado: {total:,} (de {config.ORIGINAL_ORDER_COUNT:,})",
            showarrow=False, font=dict(size=9, color="#8A8A9A"))
        style_fig(fig3, height=340)
        st.plotly_chart(fig3, key="q3_chart", on_select="rerun",
                        selection_mode="points", width="stretch")

        if highlight_categories:
            st.caption(
                f"Mostrando **{len(highlight_categories)} categorías** con alta "
                f"«{q3_value}» en el Espacio Latente →")
        else:
            st.caption("💡 Haz clic en una barra para resaltar sus categorías en Q1 ↗")

# --------------------------- Q4 --------------------------------------------
with row2_col2:
    with st.container(border=True):
        q_title("④ Simulador de Impacto Arancelario AHS — Beneficio Teórico vs. Neto Real")

        ca1, ca2 = st.columns([1.3, 1])
        with ca1:
            agrupacion = st.radio(
                "Agrupar", ["Por Categoría de Producto", "Por País de Destino", "Por Región de Mercado"],
                horizontal=False, key="q4_group", label_visibility="collapsed")
        with ca2:
            pais_opts = ["Todos los países"] + sorted(dataco_f[COL["country"]].dropna().unique().tolist())
            pais_sel = st.selectbox(
                "Filtrar por país destino:", pais_opts,
                disabled=(agrupacion != "Por Categoría de Producto"), key="q4_country")
        cb1, cb2 = st.columns([1, 1.4])
        with cb1:
            top_n = st.slider("Top N (por volumen):", 5, 30, 15, key="q4_topn")
        with cb2:
            orden = st.radio("Ordenar por",
                             ["Mayor Pérdida por Arancel", "Mayor Volumen", "Mayor Arancel"],
                             horizontal=True, key="q4_sort", label_visibility="collapsed")

        ### MATEMATICA ### -- Formula del costo arancelario AHS:
        # Ganancia_Neta = Order_Profit_Per_Order - Costo_Arancelario
        #   Costo_Arancelario = Product_Price x Order_Item_Quantity x (ahs_rate/100)
        # ahs_rate = AHS Simple Average (%) de WITS/Banco Mundial: promedio de
        # los aranceles efectivamente aplicados sobre las exportaciones del pais.
        # Ej.: ahs_rate=5% sobre un producto de $100 con 3 unidades = $15 de costo
        # aduanero, que destruye el margen si la ganancia base era < $15.
        d4 = dataco_f
        if agrupacion == "Por Categoría de Producto":
            if pais_sel != "Todos los países":
                d4 = d4[d4[COL["country"]] == pais_sel]
            group_col = COL["category"]
        elif agrupacion == "Por País de Destino":
            group_col = COL["country"]
        else:
            group_col = COL["market"]

        agg = (
            d4.groupby(group_col, observed=True)
            .agg(ganancia_base_media=(COL["profit"], "mean"),
                 ganancia_neta_media=(COL["neta"], "mean"),
                 ahs_rate_media=(COL["ahs"], "mean"),
                 volumen=("Sales", "sum") if "Sales" in d4.columns else (COL["profit"], "size"),
                 n_ordenes=(COL["neta"], "size"))
            .reset_index()
        )
        neg_share = (
            d4.assign(_neg=d4[COL["neta"]] < 0)
            .groupby(group_col, observed=True)["_neg"].mean() * 100
        )
        agg["pct_ordenes_negativas"] = agg[group_col].map(neg_share).values
        agg["impacto_arancel"] = agg["ganancia_base_media"] - agg["ganancia_neta_media"]
        agg["pct_impacto"] = agg["impacto_arancel"] / agg["ganancia_base_media"].abs() * 100

        total_grupos = len(agg)
        sort_key = {"Mayor Pérdida por Arancel": "impacto_arancel",
                    "Mayor Volumen": "volumen", "Mayor Arancel": "ahs_rate_media"}[orden]
        top = agg.sort_values("volumen", ascending=False).head(top_n)
        top = top.sort_values(sort_key, ascending=False)

        # --- Grafico: barras agrupadas (eje izq) + linea AHS (eje der) ---
        def neta_color(base, neta):
            if neta < 0:
                return RED
            if neta >= base * 0.7:
                return GREEN
            return ORANGE

        base_colors = [RED if b < 0 else BLUE for b in top["ganancia_base_media"]]
        neta_colors = [neta_color(b, n) for b, n in
                       zip(top["ganancia_base_media"], top["ganancia_neta_media"])]
        labels = top[group_col].astype(str).tolist()
        cd4 = np.column_stack([
            top["ganancia_base_media"], top["ganancia_neta_media"], top["impacto_arancel"],
            top["pct_impacto"], top["ahs_rate_media"], top["n_ordenes"], top["pct_ordenes_negativas"],
        ])

        fig4 = make_subplots(specs=[[{"secondary_y": True}]])
        fig4.add_trace(go.Bar(
            x=labels, y=top["ganancia_base_media"], name="Beneficio Teórico (Sin Aranceles)",
            marker_color=base_colors, customdata=cd4,
            hovertemplate=(
                "<b>%{x}</b><br>Beneficio Teórico: $%{customdata[0]:.2f}<br>"
                "Beneficio Neto Real: $%{customdata[1]:.2f}<br>"
                "Pérdida por Arancel: $%{customdata[2]:.2f} (%{customdata[3]:.1f}%)<br>"
                "Tasa AHS Promedio: %{customdata[4]:.2f}%<br>"
                "Órdenes Analizadas: %{customdata[5]:,.0f}<br>"
                "% Órdenes en Pérdida: %{customdata[6]:.1f}%<extra></extra>")),
            secondary_y=False)
        fig4.add_trace(go.Bar(
            x=labels, y=top["ganancia_neta_media"], name="Beneficio Neto Real (Con AHS)",
            marker_color=neta_colors, customdata=cd4,
            hovertemplate=(
                "<b>%{x}</b><br>Beneficio Teórico: $%{customdata[0]:.2f}<br>"
                "Beneficio Neto Real: $%{customdata[1]:.2f}<br>"
                "Pérdida por Arancel: $%{customdata[2]:.2f} (%{customdata[3]:.1f}%)<br>"
                "Tasa AHS Promedio: %{customdata[4]:.2f}%<br>"
                "Órdenes Analizadas: %{customdata[5]:,.0f}<br>"
                "% Órdenes en Pérdida: %{customdata[6]:.1f}%<extra></extra>")),
            secondary_y=False)
        fig4.add_trace(go.Scatter(
            x=labels, y=top["ahs_rate_media"], name="Arancel AHS Promedio (%)",
            mode="lines+markers+text", line=dict(color=GOLD, width=2, dash="dash"),
            marker=dict(size=8, color=GOLD),
            text=[f"{r:.2f}%" for r in top["ahs_rate_media"]], textposition="top center",
            textfont=dict(size=8, color=GOLD), hoverinfo="skip"), secondary_y=True)

        # Anotacion "PÉRDIDA ⚠" sobre barras netas negativas.
        for lbl, n in zip(labels, top["ganancia_neta_media"]):
            if n < 0:
                fig4.add_annotation(x=lbl, y=n, text="PÉRDIDA ⚠", showarrow=False,
                                    yshift=-12, font=dict(color=RED, size=8))
        # Umbral de rentabilidad + zona sombreada bajo y=0.
        fig4.add_hline(y=0, line=dict(color="rgba(231,76,60,0.5)", width=2, dash="longdash"),
                       annotation_text="Umbral de Rentabilidad", annotation_font_color=RED,
                       secondary_y=False)
        ymin = min(top["ganancia_neta_media"].min(), 0)
        if ymin < 0:
            fig4.add_hrect(y0=ymin * 1.15, y1=0, fillcolor="rgba(231,76,60,0.05)",
                           line_width=0, secondary_y=False)
        fig4.update_yaxes(title_text="Ganancia Media por Orden (USD)", secondary_y=False)
        fig4.update_yaxes(title_text="Tasa AHS Promedio (%)", secondary_y=True, showgrid=False)
        fig4.update_xaxes(tickangle=-40)
        fig4.update_layout(barmode="group", legend=dict(orientation="h", y=1.12, x=0))
        style_fig(fig4, height=360)
        st.plotly_chart(fig4, width="stretch", key="q4_chart")

        # --- Panel de alertas dinamicas ---
        n_perdida = int((agg["ganancia_neta_media"] < 0).sum())
        impacto_total = agg["impacto_arancel"].mul(agg["n_ordenes"]).sum()
        prom_impacto = agg["impacto_arancel"].mean()
        peor = agg.loc[agg["impacto_arancel"].abs().idxmax()]

        def money(v):
            for unit, div in (("M", 1e6), ("K", 1e3)):
                if abs(v) >= div:
                    return f"${v/div:,.1f}{unit}"
            return f"${v:,.0f}"

        a1, a2, a3 = st.columns(3)
        a1.metric("Grupos en Pérdida", f"{n_perdida}", f"de {total_grupos} analizados",
                  delta_color="inverse")
        a2.metric("Impacto Arancelario Total", money(impacto_total),
                  f"promedio: ${prom_impacto:.2f}/orden", delta_color="inverse")
        a3.metric("Más Afectada", str(peor[group_col])[:18],
                  f"-${peor['impacto_arancel']:.2f}/orden | AHS {peor['ahs_rate_media']:.2f}%",
                  delta_color="off")

        ### INSIGHT ACCIONABLE PARA GERENCIA ###
        # La tabla permite identificar que combinacion (producto x pais destino)
        # deja de ser rentable bajo la politica arancelaria vigente. Un gerente
        # puede agrupar "Por País de Destino" y ver que categorias generan
        # perdida neta, justificando renegociar precios, cambiar el origen de
        # manufactura o abandonar el mercado de destino.
        with st.expander("Ver tabla completa de datos arancelarios"):
            tabla = agg.sort_values("impacto_arancel", ascending=False).rename(columns={
                group_col: "Grupo", "n_ordenes": "N Órdenes", "ahs_rate_media": "Arancel AHS",
                "ganancia_base_media": "Ganancia Base", "ganancia_neta_media": "Ganancia Neta",
                "impacto_arancel": "Impacto $", "pct_impacto": "Impacto %",
                "pct_ordenes_negativas": "% Órdenes Pérdida"})
            cols_show = ["Grupo", "N Órdenes", "Arancel AHS", "Ganancia Base", "Ganancia Neta",
                         "Impacto $", "Impacto %", "% Órdenes Pérdida"]

            def hl_neg(row):
                bad = row["Ganancia Neta"] < 0
                return ["background-color:#FFE0E0;color:#111" if bad else "" for _ in row]

            st.dataframe(
                tabla[cols_show].style.apply(hl_neg, axis=1).format({
                    "N Órdenes": "{:,.0f}", "Arancel AHS": "{:.2f}%",
                    "Ganancia Base": "${:,.2f}", "Ganancia Neta": "${:,.2f}",
                    "Impacto $": "${:,.2f}", "Impacto %": "{:.1f}%",
                    "% Órdenes Pérdida": "{:.1f}%"}),
                width="stretch", hide_index=True)
            st.download_button(
                "⬇ Descargar CSV", tabla[cols_show].to_csv(index=False).encode("utf-8"),
                file_name="impacto_arancelario.csv", mime="text/csv")
