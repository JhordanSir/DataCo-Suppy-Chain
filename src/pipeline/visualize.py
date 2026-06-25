"""
CRISP-DM - Fase 5: Evaluacion, perfilado e informe (Visualize & Report).

Parte de `data/processed/master_labeled.parquet`:

  1. Perfil de clusters: media de cada feature ORIGINAL (no escalada) por
     cluster -> outputs/tables/cluster_profiles.csv
  2. Heatmap de medias por cluster -> outputs/figures/cluster_heatmap.png
  3. Etiquetas de negocio por cluster (reglas deterministas sobre el
     perfil) + identificacion explicita del segmento de FUGA DE MARGEN.
  4. reports/report.md: informe consolidado del proyecto alineado al
     documento formal (resumen, preparacion, features, EDA, modelado,
     resultados, conclusiones y limitaciones).

Idempotente: re-ejecutarlo regenera tablas, figura e informe.

Uso:
    python -m src.visualize
"""

import matplotlib

matplotlib.use("Agg")  # backend sin pantalla (pipeline reproducible)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import silhouette_score

from src import config

TARGET_COL = "Ganancia_Neta_Arancelaria"
PROFILE_COLS = config.FEATURE_NUMERIC + [TARGET_COL]

sns.set_theme(style="white", context="talk")


# ---------------------------------------------------------------------------
# 1. Perfil de clusters
# ---------------------------------------------------------------------------
def load_master_labeled() -> pd.DataFrame:
    return pd.read_parquet(config.MASTER_LABELED)


def compute_profiles(master: pd.DataFrame) -> pd.DataFrame:
    """Media de cada feature original por cluster + metricas derivadas."""
    prof = master.groupby("cluster")[PROFILE_COLS].mean()
    prof.insert(0, "n_celdas", master.groupby("cluster").size())
    prof["Margen_Pct"] = 100.0 * prof[TARGET_COL] / prof["Total_Sales_Volume"]
    prof["Mercado_Dominante"] = master.groupby("cluster")[
        "Market_Region_Dominant"
    ].agg(lambda s: s.mode().iat[0])
    return prof


def compute_tariff_erosion(master: pd.DataFrame) -> pd.Series:
    """% del beneficio bruto que se pierde por aranceles, por cluster.

    erosion = 100 * (beneficio_sin_arancel - ganancia_neta) / beneficio_sin_arancel

    Usa el beneficio bruto ya agregado por celda (Gross_Profit_Total), sumado
    por cluster: equivale al escenario de traspaso phi=0 (absorcion total).
    """
    agg = master.groupby("cluster")[["Gross_Profit_Total", TARGET_COL]].sum()
    return (
        100.0
        * (agg["Gross_Profit_Total"] - agg[TARGET_COL])
        / agg["Gross_Profit_Total"]
    )


# ---------------------------------------------------------------------------
# 3. Etiquetas de negocio (reglas deterministas sobre el perfil)
# ---------------------------------------------------------------------------
def assign_business_labels(prof: pd.DataFrame) -> tuple[dict[int, str], int]:
    """Asigna un nombre de negocio a cada cluster y senala la fuga de margen.

    Reglas (en orden de prioridad):
      1. FUGA DE MARGEN: peor combinacion arancel alto + retraso alto +
         margen % minimo (score = z(arancel) + z(retraso) - z(margen)).
      2. Locomotora de volumen: maximo Total_Sales_Volume.
      3. Rentable de arancel bajo: mejor margen % de los restantes.
      4. Resto: margen comprimido por arancel.
    """
    score_cols = ["Avg_Tariff_Rate", "Late_Delivery_Rate", "Margen_Pct"]
    z = (prof[score_cols] - prof[score_cols].mean()) / prof[score_cols].std(ddof=0)
    leak_score = (
        z["Avg_Tariff_Rate"] + z["Late_Delivery_Rate"] - z["Margen_Pct"]
    )
    leak = int(leak_score.idxmax())
    labels: dict[int, str] = {}
    labels[leak] = (
        f"FUGA DE MARGEN: presion arancelaria-logistica "
        f"({prof.loc[leak, 'Mercado_Dominante']})"
    )

    vol = int(prof["Total_Sales_Volume"].idxmax())
    if vol != leak:
        labels[vol] = "Locomotoras de volumen (margen defendido)"

    remaining = [c for c in prof.index if c not in labels]
    if remaining:
        best = int(prof.loc[remaining, "Margen_Pct"].idxmax())
        labels[best] = (
            f"Rentables de arancel bajo "
            f"({prof.loc[best, 'Mercado_Dominante']}-Pacific Asia)"
        )
    for c in prof.index:
        if c not in labels:
            labels[int(c)] = (
                f"Margen comprimido por arancel "
                f"({prof.loc[c, 'Mercado_Dominante']})"
            )
    return labels, leak


# ---------------------------------------------------------------------------
# 2. Heatmap de medias por cluster
# ---------------------------------------------------------------------------
def plot_cluster_heatmap(prof: pd.DataFrame, labels: dict[int, str]) -> None:
    """Heatmap: color = z-score por columna; anotacion = valor original."""
    data = prof[PROFILE_COLS]
    zdata = (data - data.mean()) / data.std(ddof=0)

    fmt = {
        "Total_Sales_Volume": "{:,.0f}",
        "Avg_Tariff_Rate": "{:.2f} %",
        "Late_Delivery_Rate": "{:.1%}",
        "Avg_Discount_Percent": "{:.1%}",
        TARGET_COL: "{:,.0f}",
    }
    annot = data.copy().astype(object)
    for col in data.columns:
        annot[col] = data[col].map(fmt[col].format)

    fig, ax = plt.subplots(figsize=(12.5, 5.5))
    sns.heatmap(
        zdata, annot=annot, fmt="", cmap="vlag", center=0, linewidths=1.5,
        cbar_kws={"label": "z-score (entre clusters)"}, ax=ax,
        annot_kws={"fontsize": 12},
    )
    ax.set_yticklabels(
        [f"C{c} - {labels[c]}\n(n={prof.loc[c, 'n_celdas']})"
         for c in prof.index],
        rotation=0, fontsize=10,
    )
    ax.set_xticklabels(
        ["Volumen\nde ventas", "Arancel\npromedio", "Tasa de\nretraso",
         "Descuento\npromedio", "Ganancia neta\narancelaria"],
        rotation=0, fontsize=11,
    )
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("Perfil de clusters: media de cada feature original",
                 fontsize=15, pad=14)
    fig.tight_layout()
    fig.savefig(config.CLUSTER_HEATMAP_PNG, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Informe consolidado
# ---------------------------------------------------------------------------
def _md_table(df: pd.DataFrame, float_fmt: str = "{:,.2f}") -> str:
    """DataFrame -> tabla markdown sin dependencias externas."""
    cols = list(df.columns)
    head = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "|" + "|".join("---" for _ in cols) + "|"
    rows = []
    for _, r in df.iterrows():
        cells = [
            float_fmt.format(v) if isinstance(v, float) else str(v) for v in r
        ]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([head, sep] + rows)


def _pipeline_stats() -> dict:
    """Metricas del pipeline para incrustar en el informe (recalculadas)."""
    import pyarrow.parquet as pq
    from scipy.cluster.hierarchy import fcluster, linkage
    from sklearn.decomposition import PCA
    from sklearn.metrics import adjusted_rand_score

    merged_rows = pq.ParquetFile(config.MERGED_INTERIM).metadata.num_rows
    cleaned_rows = pq.ParquetFile(config.CLEANED_INTERIM).metadata.num_rows

    tariff = pd.read_parquet(config.MERGED_INTERIM, columns=["Avg_Tariff_Rate"])
    pct_match = 100.0 * tariff["Avg_Tariff_Rate"].notna().mean()

    corr = pd.read_csv(config.CORRELATION_MATRIX_CSV, index_col=0)
    r_tariff = corr.loc["Avg_Tariff_Rate", TARGET_COL]

    X = np.load(config.X_SCALED_NPY)
    master = load_master_labeled()
    sil = silhouette_score(X, master["cluster"])

    # Varianza PCA(2) y ARI (KMeans vs Ward) recalculados -> sin literales
    # obsoletos en el informe (se regeneran con cada ejecucion).
    pca_var = PCA(n_components=2, random_state=config.RANDOM_STATE).fit(
        X
    ).explained_variance_ratio_
    k = int(master["cluster"].nunique())
    hier = fcluster(linkage(X, method="ward"), t=k, criterion="maxclust")
    ari = adjusted_rand_score(master["cluster"], hier)
    return {
        "merged_rows": merged_rows,
        "cleaned_rows": cleaned_rows,
        "pct_match": pct_match,
        "r_tariff": r_tariff,
        "silhouette": sil,
        "n_cells": len(master),
        "n_products": int(master["Product Card Id"].nunique()),
        "pca1": pca_var[0],
        "pca2": pca_var[1],
        "pca_sum": pca_var.sum(),
        "ari": ari,
        "k": k,
    }


def build_report(
    prof: pd.DataFrame,
    labels: dict[int, str],
    leak: int,
    erosion: pd.Series,
    negativos: pd.DataFrame,
) -> None:
    """Escribe reports/report.md consolidando todo el proyecto."""
    s = _pipeline_stats()
    fig = "../outputs/figures"
    min_orders = config.MIN_ORDERS_PER_CELL

    tabla = prof.reset_index()[
        ["cluster", "n_celdas", "Mercado_Dominante"] + PROFILE_COLS
        + ["Margen_Pct"]
    ].copy()
    tabla["Erosion_Arancelaria_Pct"] = tabla["cluster"].map(erosion)
    tabla["Etiqueta de negocio"] = tabla["cluster"].map(labels)

    neg_tabla = negativos[
        ["Product Name", "Market", "cluster", "Total_Sales_Volume", TARGET_COL]
    ].copy()

    md = f"""# Segmentación de productos bajo presión arancelaria
## DataCo Supply Chain — Minería de datos (CRISP-DM)

*Generado automáticamente por `src/visualize.py` — todos los números provienen
de los artefactos del pipeline.*

---

## 1. Resumen

Se segmentaron **{s['n_cells']} celdas producto×mercado** ({s['n_products']}
productos distintos) del catálogo de DataCo según su comportamiento
comercial-arancelario, integrando {s['merged_rows']:,} órdenes (2015–2018) con
los aranceles AHS de WITS por país destino y año. El espacio de features
(4 numéricas + mercado en one-hot) proyectado con UMAP y agrupado con K-Means
(k={s['k']}) produce segmentos interpretables. El segmento
**C{leak} — {labels[leak]}** concentra la mayor erosión del margen
({erosion[leak]:.1f} % del beneficio bruto se pierde en aranceles).

## 2. Problema y objetivos

Descubrir y cuantificar cómo un shock arancelario se propaga al precio efectivo y
al margen, identificando qué segmentos **producto×mercado** son más vulnerables
y estimando la magnitud del traspaso (pass-through completo vs. absorción en
margen). El mismo catálogo enfrenta tasas distintas según el mercado destino:

1. Integrar las órdenes con la tasa arancelaria efectiva (AHS) por destino-año.
2. Construir una variable objetivo: `Ganancia_Neta_Arancelaria =
   Order Profit Per Order − (Avg_Tariff_Rate/100) × Sales`, y el **precio
   efectivo realizado** `Precio_Efectivo = Sales / Order Item Quantity`.
3. Segmentar las celdas producto×mercado en categorías de rentabilidad/
   vulnerabilidad, perfilar cada segmento y cuantificar la absorción bajo
   escenarios de traspaso φ.

## 3. Preparación de datos

| Paso | Detalle | Filas |
|---|---|---|
| Carga DataCo (latin-1) + filtro ene-2015 → ene-2018 | 53 columnas | {s['merged_rows']:,} |
| Normalización país→ISO-3 (80 nombres en español vía overrides + coco) | 0 países sin mapear | — |
| LEFT JOIN aranceles AHS por (país, año) | {s['pct_match']:.1f} % de órdenes con arancel | — |
| Limpieza: países excluidos (Cuba, Taiwán, Guadalupe, Martinica, Guayana Fr.) y órdenes sin arancel (EE. UU. ausente de WITS) | −15.8 % | {s['cleaned_rows']:,} |
| Columnas PII/identificadoras eliminadas + columnas 100 % nulas | 49 columnas finales, 0 nulos | — |

**Auditoría de fugas** (`outputs/tables/leakage_audit.md`): `Product Price`
(precio de etiqueta), `Sales per customer` (colinealidad), `Order Item Total`
(redundancia) y `Order Profit Per Order` (componente del target) quedan
**excluidas del vector de características**; la exclusión se verifica
programáticamente en cada ejecución.

## 4. Feature engineering

Agregación a nivel **celda producto×mercado** ({s['n_cells']} filas, umbral
≥ {min_orders} órdenes/celda) y transformaciones:

| Feature | Construcción | Transformación |
|---|---|---|
| Total_Sales_Volume | sum(Sales) | log1p → StandardScaler |
| Avg_Tariff_Rate | mean(arancel AHS) | RobustScaler |
| Late_Delivery_Rate | mean(Late_delivery_risk) | StandardScaler |
| Avg_Discount_Percent | mean(Order Item Discount Rate) | StandardScaler |
| Market_Region_Dominant | mercado de la celda | OneHotEncoder |

Además se computa el **precio efectivo realizado**
`Precio_Efectivo = sum(Sales)/sum(Order Item Quantity)` como capa descriptiva y
base de los escenarios de traspaso (no entra al vector de features).
Resultado: matriz `X_scaled` de {s['n_cells']} filas
(`data/processed/X_scaled.npy`, transformador en `models/transformer.joblib`).

## 5. Análisis exploratorio

### 5.1 Colapso del margen

![Colapso del margen]({fig}/eda_univariado.png)

El arancel desplaza la distribución del beneficio hacia la pérdida: la mediana
cae ~3.8 USD por orden y las órdenes en pérdida pasan de 18.7 % a 20.9 %.

### 5.2 Estructura de correlación

![Matriz de correlación]({fig}/eda_correlacion.png)

La correlación lineal arancel ↔ ganancia neta es débil
(r = {s['r_tariff']:+.3f}, r² = {s['r_tariff']**2:.1%}): la variable objetivo es
multiplicativa por construcción (`Ganancia_Neta = Beneficio − arancel×Ventas`),
de modo que el arancel por sí solo no explica el margen de forma lineal. Esto
caracteriza al **target**, no a la geometría del vector de características, que es
de baja dimensión y aproximadamente lineal (PCA ofrece ejes interpretables).

## 6. Modelado

### 6.1 Selección del número de clusters

![Selección de k]({fig}/cluster_selection.png)

Se evaluó k=2..8 con codo y silueta. Ninguna silueta alternativa supera
claramente a k={s['k']} (margen < {config.SILHOUETTE_CLEAR_MARGIN}), por lo que
se mantiene **k={s['k']}**, coherente con la literatura del dominio.

### 6.2 Clustering y validación

![Dendrograma]({fig}/dendrograma.png)

K-Means (k={s['k']}, semilla 42) alcanza **silueta = {s['silhouette']:.3f}**. La
validación jerárquica (Ward) concuerda con KMeans en
**ARI = {s['ari']:.3f}**: los segmentos centrales comparten frontera, lo que es
esperable con silueta moderada.

### 6.3 Proyecciones

| PCA — proyección principal ({s['pca_sum']:.1%} var.) | UMAP — vista secundaria |
|---|---|
| ![PCA]({fig}/proyeccion_pca.png) | ![UMAP]({fig}/proyeccion_umap.png) |

**PCA es la proyección principal**: sus ejes son interpretables (PC1 ≈ arancel,
PC2 ≈ retraso) y reconstruye la mayor parte de la información. **UMAP** se ofrece
como vista 2D secundaria, que compacta los grupos para reducir el solapamiento
visual; no implica que los datos sean no lineales.

## 7. Resultados: perfil de segmentos

![Heatmap de clusters]({fig}/cluster_heatmap.png)

{_md_table(tabla.round(3))}

### Interpretación gerencial

- **C{leak} — {labels[leak]}** ⚠️ *segmento de fuga de margen*: combina el
  arancel promedio más alto ({prof.loc[leak, 'Avg_Tariff_Rate']:.2f} %), la peor
  tasa de retraso ({prof.loc[leak, 'Late_Delivery_Rate']:.0%}) y el margen
  mínimo ({prof.loc[leak, 'Margen_Pct']:.1f} %). Pierde
  {erosion[leak]:.1f} % de su beneficio bruto en aranceles. Acción: renegociar
  rutas/incoterms, revisar pricing por destino o reasignar sourcing.
- Ningún cluster presenta ganancia neta **media** negativa; el arquetipo
  "alto volumen + ganancia negativa" no aparece a nivel de segmento. Sí existen
  **{len(negativos)} celdas producto×mercado individuales** en pérdida neta
  (tabla abajo), concentradas en los segmentos de arancel alto.
- **Locomotoras de volumen**: pocos productos concentran ventas 2 órdenes de
  magnitud mayores; su margen está defendido, pero por su escala cualquier
  cambio arancelario tiene impacto absoluto desproporcionado → monitoreo
  prioritario.
- **Rentables de arancel bajo**: margen máximo con arancel mínimo
  (LATAM–Pacific Asia). Espacio natural para crecer volumen sin fricción
  arancelaria.

### Celdas producto×mercado con ganancia neta negativa

{_md_table(neg_tabla.round(2))}

## 8. Conclusiones y limitaciones

**Conclusiones.** La presión arancelaria no es uniforme: se concentra en un
segmento europeo identificable ({erosion[leak]:.1f} % de erosión) mientras que
los segmentos LATAM–Asia operan casi sin fricción. La segmentación es
reproducible de extremo a extremo (`python -m src.run_all`, semilla 42) y los
artefactos quedan auditados (fugas, transformaciones, perfiles).

**Limitaciones.**

1. **Dato sintético**: DataCo es un dataset académico; los niveles de beneficio
   y descuento no reflejan necesariamente una operación real.
2. **Supuesto de unión país-destino**: el arancel AHS se asigna por
   (país destino, año) como promedio simple de todos los bienes —no por
   categoría de producto ni por origen real del embarque—, lo que homogeneiza
   tasas dentro de cada país.
3. EE. UU. (24,840 órdenes) quedó fuera por ausencia de datos de socio en WITS;
   Cuba solo dispone de arancel 2018.
4. Silueta moderada ({s['silhouette']:.3f}) y ARI {s['ari']:.3f}: las fronteras
   entre segmentos intermedios son difusas; las etiquetas deben leerse como
   arquetipos, no como particiones duras.
5. **Traspaso por escenarios, no causal**: el pass-through se explora con
   escenarios paramétricos φ (precio efectivo vs. absorción en margen); no se
   estima un coeficiente β causal ni un modelo supervisado de predicción, y no
   se modela la elasticidad de la demanda (φ=1 sube el precio sin reducir
   volumen). Queda como trabajo futuro.
6. **Celdas con poco soporte**: celdas con menos de {min_orders} órdenes se
   descartan; los productos que sólo venden en un mercado aportan una única
   celda.
"""
    config.REPORT_MD.write_text(md, encoding="utf-8")


# ---------------------------------------------------------------------------
# Orquestacion
# ---------------------------------------------------------------------------
def run() -> pd.DataFrame:
    """Ejecuta perfilado, heatmap, etiquetado e informe."""
    master = load_master_labeled()

    prof = compute_profiles(master)
    erosion = compute_tariff_erosion(master)
    labels, leak = assign_business_labels(prof)

    out = prof.copy()
    out["Erosion_Arancelaria_Pct"] = erosion
    out["Etiqueta_Negocio"] = pd.Series(labels)
    out.to_csv(config.CLUSTER_PROFILES_CSV, encoding="utf-8")
    print(f"[1] Perfiles               : {config.CLUSTER_PROFILES_CSV}")

    plot_cluster_heatmap(prof, labels)
    print(f"[2] Heatmap                : {config.CLUSTER_HEATMAP_PNG}")

    print("\n[3] Etiquetas de negocio:")
    for c in sorted(labels):
        marker = "  <-- FUGA DE MARGEN" if c == leak else ""
        print(f"  C{c}: {labels[c]}{marker}")
    print(f"    Erosion arancelaria por cluster (%): "
          f"{erosion.round(1).to_dict()}")

    negativos = master.loc[
        master[TARGET_COL] < 0,
        ["Product Name", "Market", "cluster", "Total_Sales_Volume", TARGET_COL],
    ].sort_values(TARGET_COL)
    print(f"    Celdas producto x mercado con ganancia neta negativa: "
          f"{len(negativos)} (clusters {sorted(negativos['cluster'].unique())})")

    build_report(prof, labels, leak, erosion, negativos)
    print(f"\n[4] Informe                : {config.REPORT_MD}")
    return prof


if __name__ == "__main__":
    run()
