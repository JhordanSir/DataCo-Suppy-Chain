"""
Puente de datos para el dashboard de 4 cuadrantes (src/dashboard.py).

El dashboard espera tres CSV a nivel CATEGORIA de producto que el pipeline
CRISP-DM (orientado a producto) no genera directamente. Este modulo los
deriva de `data/interim/cleaned.parquet` (151,951 ordenes con arancel
emparejado) y los escribe en `data/processed/`:

  1. dataco_merged.csv   : transaccional (nivel orden), columnas que el
     dashboard busca, con alias `order_year`, `Ganancia_Neta`, `ahs_rate`.
  2. feature_matrix.csv  : 50 categorias x features escaladas + crudas.
  3. embeddings_umap.csv : 50 categorias x (pca_x, pca_y, cluster_km) +
     agregados crudos para los tooltips.

El escalado y el modelado replican la metodologia del pipeline (log1p+
StandardScaler para ventas, RobustScaler para arancel, StandardScaler para
el resto, KMeans con config.RANDOM_STATE), pero a nivel categoria.

Idempotente: re-ejecutarlo regenera los tres CSV.

Uso:
    python -m src.export_dashboard_data
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler, StandardScaler

from src import config

CATEGORY_COL = "Category Name"

# Columnas transaccionales que el dashboard necesita (slim: evita exportar
# las 49 columnas de cleaned.parquet y mantiene el CSV manejable).
MERGED_KEEP = [
    CATEGORY_COL,
    "Order Country",
    "Market",
    "Order Region",
    "year",
    "Order Profit Per Order",
    "Ganancia_Neta_Arancelaria",
    "Avg_Tariff_Rate",
    "Days for shipping (real)",
    "Days for shipment (scheduled)",
    "Late_delivery_risk",
    "Delivery Status",
    "Shipping Mode",
    "Product Price",
    "Order Item Quantity",
    "Sales",
    "Order Item Discount Rate",
]

# Alias que el dashboard busca (nombre destino <- nombre del pipeline).
MERGED_ALIASES = {
    "year": "order_year",
    "Ganancia_Neta_Arancelaria": "Ganancia_Neta",
    "Avg_Tariff_Rate": "ahs_rate",
}


# ---------------------------------------------------------------------------
# 1. dataco_merged.csv (transaccional)
# ---------------------------------------------------------------------------
def export_merged(orders: pd.DataFrame) -> pd.DataFrame:
    """Exporta el transaccional slim con los alias que el dashboard busca."""
    merged = orders[MERGED_KEEP].copy()
    # Conserva el nombre original Y agrega el alias (busqueda flexible del
    # dashboard encontrara cualquiera de los dos).
    for src_col, alias in MERGED_ALIASES.items():
        merged[alias] = merged[src_col]
    merged.to_csv(config.DATACO_MERGED_CSV, index=False, encoding="utf-8")
    return merged


# ---------------------------------------------------------------------------
# 2. feature_matrix.csv (categoria x features)
# ---------------------------------------------------------------------------
def aggregate_categories(orders: pd.DataFrame) -> pd.DataFrame:
    """Agrega el transaccional a nivel categoria con metricas crudas."""
    agg = (
        orders.groupby(CATEGORY_COL)
        .agg(
            total_sales_volume_raw=("Sales", "sum"),
            avg_tariff_rate_raw=("Avg_Tariff_Rate", "mean"),
            late_delivery_rate_raw=("Late_delivery_risk", "mean"),
            avg_discount_raw=("Order Item Discount Rate", "mean"),
            ganancia_neta_mean=("Ganancia_Neta_Arancelaria", "mean"),
            ganancia_base_mean=("Order Profit Per Order", "mean"),
            market_region_dominant=("Market", lambda s: s.mode().iat[0]),
            n_ordenes=("Sales", "size"),
        )
        .reset_index()
        .rename(columns={CATEGORY_COL: "product_category"})
    )
    return agg


def build_feature_matrix(agg: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Escala las features (misma metodologia del pipeline) + one-hot region.

    Devuelve (feature_matrix, columnas_modelo) donde columnas_modelo son las
    que alimentan PCA/KMeans.
    """
    fm = agg.copy()

    ### MATEMATICA ### -- Escalado y su efecto en las distancias:
    # Cada feature se lleva a una escala comparable para que ninguna domine
    # la distancia euclidiana del PCA/KMeans:
    #   - Ventas: log1p (comprime la cola larga de 3 ordenes de magnitud) y
    #     luego StandardScaler (media 0, desv 1).
    #   - Arancel: RobustScaler (mediana / IQR), resistente a outliers.
    #   - Retraso y descuento: StandardScaler (proporciones [0,1]).
    fm["total_sales_log_scaled"] = StandardScaler().fit_transform(
        np.log1p(fm[["total_sales_volume_raw"]])
    )
    fm["avg_tariff_robust"] = RobustScaler().fit_transform(
        fm[["avg_tariff_rate_raw"]]
    )
    fm["late_delivery_scaled"] = StandardScaler().fit_transform(
        fm[["late_delivery_rate_raw"]]
    )
    fm["avg_discount_scaled"] = StandardScaler().fit_transform(
        fm[["avg_discount_raw"]]
    )

    ### MATEMATICA ### -- One-Hot de la region dominante:
    # La region es categorica nominal (sin orden). One-hot crea una columna
    # binaria por region: dos categorias de regiones distintas quedan a
    # distancia fija sqrt(2) en esas dimensiones (no se inventa jerarquia).
    region_dummies = pd.get_dummies(
        fm["market_region_dominant"], prefix="region"
    ).astype(float)
    fm = pd.concat([fm, region_dummies], axis=1)

    model_cols = [
        "total_sales_log_scaled",
        "avg_tariff_robust",
        "late_delivery_scaled",
        "avg_discount_scaled",
    ] + list(region_dummies.columns)

    fm.to_csv(config.FEATURE_MATRIX_CSV, index=False, encoding="utf-8")
    return fm, model_cols


# ---------------------------------------------------------------------------
# 3. embeddings_umap.csv (categoria x proyeccion + clusters)
# ---------------------------------------------------------------------------
def build_embeddings(fm: pd.DataFrame, model_cols: list[str]) -> pd.DataFrame:
    """PCA(2) + KMeans(k) sobre las features escaladas a nivel categoria."""
    X = fm[model_cols].fillna(0.0).to_numpy()

    ### MATEMATICA ### -- PCA (Analisis de Componentes Principales):
    # Busca las direcciones ortogonales de maxima varianza:
    #   X_centrado = X - mu ; Sigma = (1/n) X_centrado^T X_centrado
    #   Sigma v = lambda v  (eigendescomposicion)
    # PC1 = eigenvector de mayor lambda (mas varianza); PC2 ortogonal a PC1.
    # La distancia euclidiana en (PC1, PC2) aproxima la similitud real.
    pca = PCA(n_components=2, random_state=config.RANDOM_STATE)
    coords = pca.fit_transform(X)

    ### MATEMATICA ### -- KMeans (agrupamiento por particion):
    # Minimiza la inercia intra-cluster sum_i min_c ||x_i - mu_c||^2 sobre el
    # MISMO espacio escalado (no sobre las 2D del PCA): cada categoria se
    # asigna al centroide mas cercano; los centroides se recalculan iterando.
    km = KMeans(
        n_clusters=config.N_CLUSTERS, random_state=config.RANDOM_STATE, n_init=10
    )
    clusters = km.fit_predict(X)

    emb = pd.DataFrame(
        {
            "product_category": fm["product_category"],
            "pca_x": coords[:, 0],
            "pca_y": coords[:, 1],
            "cluster_km": clusters,
            "ganancia_neta_mean": fm["ganancia_neta_mean"],
            "ganancia_base_mean": fm["ganancia_base_mean"],
            "avg_tariff_rate_raw": fm["avg_tariff_rate_raw"],
            "late_delivery_rate_raw": fm["late_delivery_rate_raw"],
            "total_sales_volume_raw": fm["total_sales_volume_raw"],
            "market_region_dominant": fm["market_region_dominant"],
        }
    )
    # Guarda la varianza explicada en el atributo .attrs y como comentario en
    # la primera fila del CSV no es trivial; el dashboard la recalcula desde
    # feature_matrix. Aqui solo la reportamos por consola.
    emb.to_csv(config.EMBEDDINGS_UMAP_CSV, index=False, encoding="utf-8")
    return emb, pca.explained_variance_ratio_


# ---------------------------------------------------------------------------
# Orquestacion
# ---------------------------------------------------------------------------
def run() -> None:
    """Genera los tres CSV del dashboard desde cleaned.parquet."""
    orders = pd.read_parquet(config.CLEANED_INTERIM, columns=MERGED_KEEP)
    print(f"Ordenes (con arancel)      : {len(orders):,} "
          f"(de {config.ORIGINAL_ORDER_COUNT:,} originales)")

    merged = export_merged(orders)
    print(f"[1] dataco_merged.csv      : {merged.shape} -> {config.DATACO_MERGED_CSV}")

    agg = aggregate_categories(orders)
    fm, model_cols = build_feature_matrix(agg)
    print(f"[2] feature_matrix.csv     : {fm.shape} ({len(model_cols)} cols modelo) "
          f"-> {config.FEATURE_MATRIX_CSV}")

    emb, var = build_embeddings(fm, model_cols)
    print(f"[3] embeddings_umap.csv    : {emb.shape} -> {config.EMBEDDINGS_UMAP_CSV}")
    print(f"    PCA varianza explicada : PC1 {var[0]:.1%} + PC2 {var[1]:.1%} "
          f"= {var.sum():.1%}")
    print(f"    Clusters (tamano)      : "
          f"{emb['cluster_km'].value_counts().sort_index().to_dict()}")


if __name__ == "__main__":
    run()
