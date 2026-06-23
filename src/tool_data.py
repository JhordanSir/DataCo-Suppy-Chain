"""
Capa de datos de la herramienta D3.js (back-end FastAPI).

Construye el artefacto que consume la API (`src/api.py`) a nivel CELDA
producto x mercado, con la **doble normalizacion** del proyecto:

  - El pipeline analitico (`src/features.py`, `src/modeling.py`) usa
    StandardScaler/RobustScaler (justificado por outliers / cola larga).
  - ESTA herramienta usa **MinMaxScaler [0, 1]** sobre el mismo vector de
    features (4 numericas + mercado one-hot), cumpliendo el requisito del
    rubro ("escalar todos los valores a 0-1"). Sobre esa matriz 0-1 se calcula
    el espacio latente (PCA 2D), el clustering (KMeans) y la base de vecinos
    para KNN.

Reutiliza la agregacion producto x mercado de `features.build_master_table` y
el perfilado/etiquetado de `visualize`. Persiste `data/processed/tool/latent.json`.

Idempotente: misma semilla (config.RANDOM_STATE) -> mismo artefacto.

Uso:
    python -m src.tool_data
"""

import json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from umap import UMAP

from src import config
from src.pipeline import features, visualize

ID_COL = "Product Card Id"
NAME_COL = "Product Name"
MARKET_COL = "Market"
TARGET_COL = "Ganancia_Neta_Arancelaria"


# ---------------------------------------------------------------------------
# Carga del master producto x mercado
# ---------------------------------------------------------------------------
def load_master() -> pd.DataFrame:
    """Master producto x mercado: usa master_table.parquet si existe; si no,
    lo construye desde cleaned.parquet (misma logica del pipeline)."""
    if config.MASTER_TABLE.exists():
        return pd.read_parquet(config.MASTER_TABLE)
    if config.CLEANED_INTERIM.exists():
        df = pd.read_parquet(config.CLEANED_INTERIM)
        master = features.build_master_table(df)
        features.validate_master_table(master)
        return master
    raise FileNotFoundError(
        "No hay master_table.parquet ni cleaned.parquet. "
        "Ejecuta primero `python -m src.run_all`."
    )


# ---------------------------------------------------------------------------
# Normalizacion MinMax 0-1 (matriz de la herramienta)
# ---------------------------------------------------------------------------
def build_minmax_matrix(master: pd.DataFrame):
    """ColumnTransformer 0-1: MinMaxScaler para numericas (+ one-hot mercado).

    Resultado: matriz puramente en [0, 1] (one-hot ya es 0/1). NO incluye
    coordenadas geograficas. Si config.TOOL_INCLUDE_MARKET es False (por
    defecto) se EXCLUYE tambien el one-hot de mercado, para que el mapa refleje
    comportamiento (arancel/retraso/...) y no geografia; el mercado sigue
    disponible como etiqueta fuera del vector.
    """
    transformers = [("num", MinMaxScaler(), config.FEATURE_NUMERIC)]
    if config.TOOL_INCLUDE_MARKET:
        transformers.append(
            ("market", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             config.FEATURE_CATEGORICAL))
    transformer = ColumnTransformer(
        transformers, remainder="drop", verbose_feature_names_out=False)
    X = transformer.fit_transform(master)
    names = list(transformer.get_feature_names_out())
    return X, transformer, names


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def _safe_erosion(gross: float, net: float) -> float:
    """% del beneficio bruto perdido por aranceles (vulnerabilidad)."""
    if gross is None or gross == 0:
        return 0.0
    return float(100.0 * (gross - net) / gross)


def _buckets(series: pd.Series, cell_ids: list[str], n: int = 4,
             fmt: str = "{:.1f}") -> list[dict]:
    """Agrupa una serie numerica en n bins (cuantiles) -> [{label, count, cell_ids}]."""
    s = series.reset_index(drop=True)
    try:
        cats = pd.qcut(s, q=n, duplicates="drop")
    except ValueError:
        cats = pd.cut(s, bins=min(n, max(1, s.nunique())))
    out = []
    for interval in cats.cat.categories:
        mask = cats == interval
        ids = [cell_ids[i] for i in np.where(mask.to_numpy())[0]]
        if not ids:
            continue
        label = f"{fmt.format(interval.left)}–{fmt.format(interval.right)}"
        out.append({"label": label, "count": len(ids), "cell_ids": ids})
    return out


def _categorical_pop(values: pd.Series, cell_ids: list[str]) -> list[dict]:
    """Distribucion por categoria -> [{label, count, cell_ids}] (desc)."""
    vals = values.reset_index(drop=True).astype(str)
    out = []
    for label, idxs in vals.groupby(vals).groups.items():
        ids = [cell_ids[i] for i in idxs]
        out.append({"label": str(label), "count": len(ids), "cell_ids": ids})
    return sorted(out, key=lambda d: d["count"], reverse=True)


# ---------------------------------------------------------------------------
# Construccion del artefacto del tool
# ---------------------------------------------------------------------------
def build_tool(master: pd.DataFrame) -> dict:
    """Calcula espacio latente (MinMax 0-1 + PCA), clusters y poblacion."""
    master = master.reset_index(drop=True).copy()

    X, _transformer, feature_names = build_minmax_matrix(master)

    # Espacio latente: DOS proyecciones 2D sobre la MISMA matriz 0-1, para
    # comparar PCA (lineal; tiende a solapar puntos cuando la varianza de PC1+PC2
    # es baja) vs UMAP (no lineal; preserva vecindades locales y separa mejor).
    pca = PCA(n_components=2, random_state=config.RANDOM_STATE)
    coords = pca.fit_transform(X)
    pca_var = [float(v) for v in pca.explained_variance_ratio_]

    # Cargas (loadings) del PCA: que feature domina cada eje. Permite rotular el
    # mapa de forma data-driven ("PC1 ~ arancel", "PC2 ~ retraso") y anotar los
    # cuadrantes en el front-end.
    comp = pca.components_  # (2, n_features)
    pca_loadings = [
        {"feature": feature_names[j], "pc1": float(comp[0, j]), "pc2": float(comp[1, j])}
        for j in range(len(feature_names))
    ]
    ix1, ix2 = int(np.argmax(np.abs(comp[0]))), int(np.argmax(np.abs(comp[1])))
    pca_axis = {
        "x": feature_names[ix1], "x_sign": int(np.sign(comp[0, ix1]) or 1),
        "y": feature_names[ix2], "y_sign": int(np.sign(comp[1, ix2]) or 1),
    }

    n_neighbors = int(min(15, max(2, len(master) - 1)))
    umap_coords = UMAP(n_components=2, n_neighbors=n_neighbors,
                       random_state=config.RANDOM_STATE).fit_transform(X)

    # Clustering (KMeans) sobre el MISMO espacio 0-1.
    k = int(min(config.N_CLUSTERS, max(2, len(master) - 1)))
    km = KMeans(n_clusters=k, random_state=config.RANDOM_STATE, n_init=10).fit(X)
    master["cluster"] = km.labels_
    sil = float(silhouette_score(X, km.labels_)) if k < len(master) else float("nan")

    # Separacion 2D por proyeccion (silueta de los clusters en cada vista):
    # cuanto mayor, menos solapados estan los puntos en esa proyeccion.
    def _sil2d(c):
        return float(silhouette_score(c, km.labels_)) if k < len(master) else float("nan")
    sil2d_pca = _sil2d(coords)
    sil2d_umap = _sil2d(umap_coords)

    # Perfiles / etiquetas de negocio (reutiliza visualize).
    prof = visualize.compute_profiles(master)
    labels, leak = visualize.assign_business_labels(prof)
    erosion = visualize.compute_tariff_erosion(master)

    # Registros por celda (incluye el vector 0-1 para KNN server-side).
    cell_ids = [f"{int(p)}|{m}" for p, m in zip(master[ID_COL], master[MARKET_COL])]
    cells = []
    for i, row in master.iterrows():
        gross = float(row["Gross_Profit_Total"])
        net = float(row[TARGET_COL])
        vol = float(row["Total_Sales_Volume"])
        cells.append({
            "cell_id": cell_ids[i],
            "product": str(row[NAME_COL]),
            "product_id": int(row[ID_COL]),
            "market": str(row[MARKET_COL]),
            "pca_x": float(coords[i, 0]),
            "pca_y": float(coords[i, 1]),
            "umap_x": float(umap_coords[i, 0]),
            "umap_y": float(umap_coords[i, 1]),
            "cluster": int(row["cluster"]),
            "tariff": float(row["Avg_Tariff_Rate"]),
            "late_rate": float(row["Late_Delivery_Rate"]),
            "discount": float(row["Avg_Discount_Percent"]),
            "volume": vol,
            "effective_price": (None if pd.isna(row["Precio_Efectivo"])
                                else float(row["Precio_Efectivo"])),
            "net_gain": net,
            "gross_profit": gross,
            "margin_pct": (0.0 if vol == 0 else float(100.0 * net / vol)),
            "vulnerability": _safe_erosion(gross, net),
            "n_orders": int(row["N_Ordenes"]),
            "vec": [float(v) for v in X[i]],
        })

    # Perfiles de cluster.
    clusters = []
    for c in prof.index:
        clusters.append({
            "cluster": int(c),
            "label": labels[int(c)],
            "is_leak": bool(int(c) == leak),
            "n_celdas": int(prof.loc[c, "n_celdas"]),
            "tariff": float(prof.loc[c, "Avg_Tariff_Rate"]),
            "late_rate": float(prof.loc[c, "Late_Delivery_Rate"]),
            "discount": float(prof.loc[c, "Avg_Discount_Percent"]),
            "margin_pct": float(prof.loc[c, "Margen_Pct"]),
            "net_gain_mean": float(prof.loc[c, TARGET_COL]),
            "erosion_pct": float(erosion.loc[c]),
            "market_dominant": str(prof.loc[c, "Mercado_Dominante"]),
        })

    # Poblacion general (para el linqueo inverso Q3 -> Q1).
    population = {
        "market": _categorical_pop(master[MARKET_COL], cell_ids),
        "cluster": _categorical_pop(
            master["cluster"].map(lambda c: f"C{c}"), cell_ids),
        "tariff": _buckets(master["Avg_Tariff_Rate"], cell_ids, fmt="{:.1f}%"),
        "vulnerability": _buckets(
            pd.Series([c["vulnerability"] for c in cells]), cell_ids, fmt="{:.0f}%"),
    }

    return {
        "meta": {
            "pca_var": pca_var,
            "pca_var_sum": float(sum(pca_var)),
            "pca_loadings": pca_loadings,
            "pca_axis": pca_axis,
            "silhouette": sil,
            "sil2d_pca": sil2d_pca,
            "sil2d_umap": sil2d_umap,
            "umap_neighbors": n_neighbors,
            "k": k,
            "n_cells": int(len(master)),
            "n_products": int(master[ID_COL].nunique()),
            "feature_names": feature_names,
            "min_orders_per_cell": int(config.MIN_ORDERS_PER_CELL),
            "leak_cluster": int(leak),
            "include_market": bool(config.TOOL_INCLUDE_MARKET),
        },
        "cells": cells,
        "clusters": clusters,
        "population": population,
    }


def save_tool(artifact: dict) -> None:
    config.TOOL_LATENT_JSON.write_text(
        json.dumps(artifact, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# Orquestacion
# ---------------------------------------------------------------------------
def run() -> dict:
    master = load_master()
    artifact = build_tool(master)
    save_tool(artifact)
    m = artifact["meta"]
    print(f"Celdas producto x mercado  : {m['n_cells']:,} "
          f"(productos={m['n_products']:,})")
    print(f"Varianza PCA (MinMax 0-1)  : PC1 {m['pca_var'][0]:.1%} + "
          f"PC2 {m['pca_var'][1]:.1%} = {m['pca_var_sum']:.1%}")
    print(f"Silhouette KMeans (k={m['k']})  : {m['silhouette']:.3f}")
    print(f"Separacion 2D (silueta)    : PCA {m['sil2d_pca']:.3f}  vs  "
          f"UMAP {m['sil2d_umap']:.3f}  (mayor = menos solapamiento)")
    print(f"Guardado                   : {config.TOOL_LATENT_JSON}")
    return artifact


if __name__ == "__main__":
    run()
