"""
Dashboard interactivo de segmentacion arancelaria (DataCo Supply Chain).

Inspirado en la herramienta de analitica visual para decisiones de cadena de
suministro sensibles a aranceles de Nuttah et al. (2025, IEEE IEEM).

Parte de data/processed/master_labeled.parquet (pipeline CRISP-DM):
  1. Scatter interactivo PCA/UMAP coloreado por segmento (hover: producto).
  2. Filtros por mercado dominante y por segmento.
  3. Tabla de perfil de clusters.
  4. Simulador arancelario what-if (slider de tasa AHS uniforme).

Lanzamiento:
    streamlit run app.py
"""

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src import config
from src.visualize import assign_business_labels, compute_profiles

TARGET_COL = "Ganancia_Neta_Arancelaria"
PALETTE = px.colors.qualitative.Set2

st.set_page_config(
    page_title="DataCo | Segmentacion arancelaria",
    page_icon="🌍",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Datos (cacheados)
# ---------------------------------------------------------------------------
@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, dict[int, str], int]:
    master = pd.read_parquet(config.MASTER_LABELED)
    profiles = compute_profiles(master)
    labels, leak = assign_business_labels(profiles)
    master["Segmento"] = master["cluster"].map(
        lambda c: f"C{c} - {labels[c]}"
    )
    master["Margen_Pct"] = (
        100.0 * master[TARGET_COL] / master["Total_Sales_Volume"]
    )
    return master, profiles, labels, leak


master, profiles, labels, leak = load_data()
SEGMENTOS = [f"C{c} - {labels[c]}" for c in sorted(labels)]


# ---------------------------------------------------------------------------
# Sidebar: controles y filtros
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🌍 DataCo")
    st.caption(
        "Segmentacion de productos bajo presion arancelaria — "
        "pipeline CRISP-DM reproducible (`python -m src.run_all`)."
    )

    proyeccion = st.radio(
        "Proyeccion 2D", ["UMAP", "PCA"], horizontal=True,
        help="UMAP preserva vecindades locales (no lineal); "
             "PCA es la referencia lineal.",
    )

    mercados = st.multiselect(
        "Mercado dominante",
        options=sorted(master["Market_Region_Dominant"].unique()),
        default=sorted(master["Market_Region_Dominant"].unique()),
    )
    segmentos_sel = st.multiselect(
        "Segmento (cluster)", options=SEGMENTOS, default=SEGMENTOS,
    )

    escala_tamano = st.checkbox("Tamano ∝ log(ventas)", value=True)

    st.divider()
    st.caption(
        "Inspirado en Nuttah, Holomsha, Algabroun & Linhares (2025): "
        "*Visual Analytics for Global Supply Chain Decision-Making: "
        "A Tariff-Responsive Tool*, IEEE IEEM."
    )

df = master[
    master["Market_Region_Dominant"].isin(mercados)
    & master["Segmento"].isin(segmentos_sel)
]

st.title("Segmentacion de productos bajo presion arancelaria")

if df.empty:
    st.warning("Ningun producto cumple los filtros seleccionados.")
    st.stop()

# ---------------------------------------------------------------------------
# KPIs de la seleccion
# ---------------------------------------------------------------------------
ventas = df["Total_Sales_Volume"].sum()
ganancia = df[TARGET_COL].sum()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Productos", f"{len(df)} / {len(master)}")
c2.metric("Ventas", f"{ventas/1e6:,.2f} M USD")
c3.metric("Ganancia neta arancelaria", f"{ganancia/1e3:,.1f} K USD")
c4.metric("Margen neto", f"{100*ganancia/ventas:.2f} %")

# ---------------------------------------------------------------------------
# 1. Scatter interactivo PCA / UMAP
# ---------------------------------------------------------------------------
st.subheader(f"Mapa de productos ({proyeccion})")

x_col, y_col = (f"{proyeccion}1", f"{proyeccion}2")
size = np.log10(df["Total_Sales_Volume"]) if escala_tamano else None
fig = px.scatter(
    df,
    x=x_col,
    y=y_col,
    color="Segmento",
    category_orders={"Segmento": SEGMENTOS},
    color_discrete_sequence=PALETTE,
    size=size,
    size_max=22,
    hover_name="Product Name",
    hover_data={
        x_col: False, y_col: False, "Segmento": False,
        "Market_Region_Dominant": True,
        "Total_Sales_Volume": ":,.0f",
        "Avg_Tariff_Rate": ":.2f",
        "Late_Delivery_Rate": ":.1%",
        TARGET_COL: ":,.0f",
        "Margen_Pct": ":.1f",
    },
    labels={
        "Market_Region_Dominant": "Mercado",
        "Total_Sales_Volume": "Ventas (USD)",
        "Avg_Tariff_Rate": "Arancel AHS (%)",
        "Late_Delivery_Rate": "Tasa de retraso",
        TARGET_COL: "Ganancia neta (USD)",
        "Margen_Pct": "Margen (%)",
    },
    height=520,
)
fig.update_layout(
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    margin=dict(t=10, l=10, r=10, b=10),
)
fig.update_traces(marker=dict(line=dict(width=0.6, color="black")))
st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------------------
# 3. Perfil de clusters
# ---------------------------------------------------------------------------
st.subheader("Perfil de segmentos (medias por cluster)")

prof_view = profiles.copy()
prof_view["Erosion_Pct"] = 100.0 * (
    1.0
    - master.groupby("cluster")[TARGET_COL].sum()
    / master.groupby("cluster")["Gross_Profit_Total"].sum()
)
prof_view.insert(0, "Segmento", [labels[c] for c in prof_view.index])
prof_view = prof_view.drop(columns=["Mercado_Dominante"])
st.dataframe(
    prof_view.style.format(
        {
            "Total_Sales_Volume": "{:,.0f}",
            "Avg_Tariff_Rate": "{:.2f} %",
            "Late_Delivery_Rate": "{:.1%}",
            "Avg_Discount_Percent": "{:.1%}",
            TARGET_COL: "{:,.0f}",
            "Margen_Pct": "{:.2f} %",
            "Erosion_Pct": "{:.1f} %",
        }
    ).background_gradient(subset=["Erosion_Pct"], cmap="Reds"),
    width="stretch",
)
st.caption(
    f"⚠️ **C{leak} - {labels[leak]}**: segmento de fuga de margen "
    "(mayor % del beneficio bruto perdido en aranceles)."
)

# ---------------------------------------------------------------------------
# 4. Simulador arancelario (what-if)
# ---------------------------------------------------------------------------
st.subheader("Simulador arancelario (what-if)")
st.caption(
    "Aplica una tasa AHS **uniforme** a la seleccion actual y recalcula "
    "`Ganancia = Beneficio bruto − (tasa/100) × Ventas`. "
    "La realidad usa la tasa de cada (pais, anio); esto es un escenario "
    "contrafactual de sensibilidad."
)

tasa_real = (
    (df["Avg_Tariff_Rate"] * df["Total_Sales_Volume"]).sum() / ventas
)
rate = st.slider(
    "Tasa arancelaria AHS simulada (%)",
    min_value=0.0, max_value=10.0, step=0.1,
    value=float(round(tasa_real, 1)),
    help=f"Tasa media ponderada actual de la seleccion: {tasa_real:.2f} %",
)

sim_gan_prod = df["Gross_Profit_Total"] - (rate / 100.0) * df["Total_Sales_Volume"]
sim_gan = sim_gan_prod.sum()
sim_margen = 100.0 * sim_gan / ventas
margen_real = 100.0 * ganancia / ventas
neg_real = int((df[TARGET_COL] < 0).sum())
neg_sim = int((sim_gan_prod < 0).sum())

m1, m2, m3 = st.columns(3)
m1.metric(
    "Margen agregado simulado",
    f"{sim_margen:.2f} %",
    delta=f"{sim_margen - margen_real:+.2f} pp vs real",
)
m2.metric(
    "Ganancia neta simulada",
    f"{sim_gan/1e3:,.1f} K USD",
    delta=f"{(sim_gan - ganancia)/1e3:+,.1f} K USD",
)
m3.metric(
    "Productos en perdida",
    f"{neg_sim}",
    delta=f"{neg_sim - neg_real:+d} vs real",
    delta_color="inverse",
)

# Margen real vs simulado por segmento
comp = (
    df.assign(sim=sim_gan_prod)
    .groupby("Segmento")
    .agg(ventas=("Total_Sales_Volume", "sum"),
         real=(TARGET_COL, "sum"),
         sim=("sim", "sum"))
)
comp = pd.DataFrame(
    {
        "Segmento": np.repeat(comp.index, 2),
        "Escenario": ["Real", "Simulado"] * len(comp),
        "Margen (%)": np.column_stack(
            [100 * comp["real"] / comp["ventas"],
             100 * comp["sim"] / comp["ventas"]]
        ).ravel(),
    }
)
fig_sim = px.bar(
    comp, x="Segmento", y="Margen (%)", color="Escenario", barmode="group",
    color_discrete_sequence=["#94a3b8", "#e76f51"], height=380,
)
fig_sim.update_layout(
    margin=dict(t=20, l=10, r=10, b=10), xaxis_title="",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
)
st.plotly_chart(fig_sim, width="stretch")
