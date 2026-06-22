"""
CRISP-DM - Fase 4: Modelado (Modeling).

Parte de `data/processed/X_scaled.npy` + `master_table.parquet`:

  1. Proyecciones 2D: PCA (base lineal determinista) y UMAP (no lineal).
  2. Seleccion de k para KMeans: codo (inertia) + coeficiente de silueta
     para k=2..8 -> cluster_selection.png. k=4 por defecto (literatura del
     dominio), salvo que la silueta sugiera CLARAMENTE otro.
  3. KMeans(k, random_state=RANDOM_STATE) sobre X_scaled -> etiqueta 'cluster'.
  4. Validacion jerarquica: AgglomerativeClustering (ward) + dendrograma
     (scipy) -> dendrograma.png; concordancia via Adjusted Rand Index.
  5. Proyecciones coloreadas por cluster -> proyeccion_pca.png /
     proyeccion_umap.png.
  6. data/processed/master_labeled.parquet (master + cluster + coordenadas).

Idempotente: misma semilla (config.RANDOM_STATE) -> mismos resultados.

Uso:
    python -m src.modeling
"""

import matplotlib

matplotlib.use("Agg")  # backend sin pantalla (pipeline reproducible)

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from umap import UMAP

from src import config

K_RANGE = range(2, 9)  # k = 2..8

sns.set_theme(style="whitegrid", context="talk")
CLUSTER_PALETTE = "Set2"


# ---------------------------------------------------------------------------
# Carga
# ---------------------------------------------------------------------------
def load_inputs() -> tuple[np.ndarray, pd.DataFrame]:
    """Carga la matriz escalada y la tabla maestra; valida su alineacion."""
    X = np.load(config.X_SCALED_NPY)
    master = pd.read_parquet(config.MASTER_TABLE)
    if len(X) != len(master):
        raise ValueError(
            f"X_scaled ({len(X)}) y master_table ({len(master)}) desalineados; "
            "re-ejecuta src.features."
        )
    return X, master


# ---------------------------------------------------------------------------
# 1. Proyecciones 2D
# ---------------------------------------------------------------------------
def project_pca(X: np.ndarray) -> tuple[np.ndarray, PCA]:
    """PCA 2D: base lineal y determinista de referencia."""
    pca = PCA(n_components=2, random_state=config.RANDOM_STATE)
    return pca.fit_transform(X), pca


def project_umap(X: np.ndarray) -> np.ndarray:
    """UMAP 2D reproducible (random_state fija y desactiva el paralelismo)."""
    reducer = UMAP(n_components=2, random_state=config.RANDOM_STATE)
    return reducer.fit_transform(X)


# ---------------------------------------------------------------------------
# 2. Seleccion de k
# ---------------------------------------------------------------------------
def kmeans_for(k: int, X: np.ndarray) -> KMeans:
    """KMeans reproducible con la configuracion del proyecto."""
    return KMeans(n_clusters=k, random_state=config.RANDOM_STATE, n_init=10).fit(X)


def selection_metrics(X: np.ndarray) -> pd.DataFrame:
    """Inertia (codo) y silueta media para cada k en K_RANGE."""
    rows = []
    for k in K_RANGE:
        km = kmeans_for(k, X)
        rows.append(
            {
                "k": k,
                "inertia": km.inertia_,
                "silhouette": silhouette_score(X, km.labels_),
            }
        )
    return pd.DataFrame(rows)


def choose_k(metrics: pd.DataFrame) -> int:
    """k=N_CLUSTERS por defecto, salvo silueta CLARAMENTE superior en otro k."""
    sil_default = metrics.loc[metrics["k"] == config.N_CLUSTERS, "silhouette"].iat[0]
    best = metrics.loc[metrics["silhouette"].idxmax()]
    margin = best["silhouette"] - sil_default
    if int(best["k"]) != config.N_CLUSTERS and margin > config.SILHOUETTE_CLEAR_MARGIN:
        print(
            f"[seleccion k] silueta de k={int(best['k'])} "
            f"({best['silhouette']:.3f}) supera claramente a k={config.N_CLUSTERS} "
            f"({sil_default:.3f}, margen {margin:.3f} > "
            f"{config.SILHOUETTE_CLEAR_MARGIN}); se usa k={int(best['k'])}."
        )
        return int(best["k"])
    print(
        f"[seleccion k] se mantiene k={config.N_CLUSTERS} (silueta "
        f"{sil_default:.3f}; mejor alternativa k={int(best['k'])} con "
        f"{best['silhouette']:.3f}, margen {margin:.3f} <= "
        f"{config.SILHOUETTE_CLEAR_MARGIN})."
    )
    return config.N_CLUSTERS


def plot_selection(metrics: pd.DataFrame, chosen_k: int) -> None:
    """Codo + silueta lado a lado -> cluster_selection.png."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    axes[0].plot(metrics["k"], metrics["inertia"], "o-", color="#264653")
    axes[0].set_title("Metodo del codo")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("Inertia (WCSS)")

    axes[1].plot(metrics["k"], metrics["silhouette"], "o-", color="#2a9d8f")
    axes[1].set_title("Coeficiente de silueta")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("Silueta media")

    for ax in axes:
        ax.axvline(chosen_k, color="#e76f51", linestyle="--", linewidth=2,
                   label=f"k elegido = {chosen_k}")
        ax.legend(fontsize=11)
    fig.suptitle("Seleccion del numero de clusters (KMeans, k=2..8)", y=1.03)
    fig.tight_layout()
    fig.savefig(config.CLUSTER_SELECTION_PNG, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Validacion jerarquica
# ---------------------------------------------------------------------------
def hierarchical_validation(X: np.ndarray, kmeans_labels: np.ndarray, k: int) -> float:
    """Dendrograma (ward) + concordancia jerarquico vs KMeans (ARI).

    Usa scipy.linkage para el dendrograma y corta el arbol en k clusters
    (equivalente a AgglomerativeClustering(linkage='ward')).
    """
    Z = linkage(X, method="ward")
    hier_labels = fcluster(Z, t=k, criterion="maxclust")
    ari = adjusted_rand_score(kmeans_labels, hier_labels)

    fig, ax = plt.subplots(figsize=(14, 6))
    # Umbral de color que muestra exactamente k ramas.
    threshold = Z[-(k - 1), 2]
    dendrogram(Z, ax=ax, no_labels=True, color_threshold=threshold,
               above_threshold_color="#9aa0a6")
    ax.axhline(threshold, color="#e76f51", linestyle="--", linewidth=1.5,
               label=f"corte en k={k}")
    ax.set_title(
        f"Validacion jerarquica (Ward): dendrograma de {len(kmeans_labels)} "
        f"celdas producto x mercado\n"
        f"Concordancia con KMeans (ARI): {ari:.3f}"
    )
    ax.set_ylabel("Distancia de Ward")
    ax.set_xlabel("Celdas producto x mercado")
    ax.legend(fontsize=11)
    fig.tight_layout()
    fig.savefig(config.DENDROGRAMA_PNG, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return ari


# ---------------------------------------------------------------------------
# 5. Proyecciones coloreadas por cluster
# ---------------------------------------------------------------------------
def plot_projection(
    coords: np.ndarray, labels: np.ndarray, title: str,
    xlabel: str, ylabel: str, path,
) -> None:
    """Scatter 2D coloreado por cluster."""
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.scatterplot(
        x=coords[:, 0], y=coords[:, 1], hue=labels.astype(str),
        palette=CLUSTER_PALETTE, s=90, edgecolor="black", linewidth=0.4, ax=ax,
        hue_order=sorted(np.unique(labels).astype(str)),
    )
    ax.set_title(title, fontsize=15)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(title="Cluster", fontsize=11, title_fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Orquestacion
# ---------------------------------------------------------------------------
def run() -> pd.DataFrame:
    """Ejecuta el modelado completo y persiste figuras, modelo y etiquetas."""
    X, master = load_inputs()

    # -- 1. Proyecciones --------------------------------------------------
    pca_coords, pca = project_pca(X)
    umap_coords = project_umap(X)
    master[["PCA1", "PCA2"]] = pca_coords
    master[["UMAP1", "UMAP2"]] = umap_coords
    var = pca.explained_variance_ratio_
    print(f"[1] PCA varianza explicada : PC1 {var[0]:.1%} + PC2 {var[1]:.1%} "
          f"= {var.sum():.1%}")

    # -- 2. Seleccion de k -------------------------------------------------
    metrics = selection_metrics(X)
    print("\n[2] Seleccion de k (codo + silueta):")
    print(metrics.to_string(index=False, float_format=lambda v: f"{v:,.3f}"))
    k = choose_k(metrics)
    plot_selection(metrics, k)
    print(f"    Figura: {config.CLUSTER_SELECTION_PNG}")

    # -- 3. KMeans final ----------------------------------------------------
    km = kmeans_for(k, X)
    master["cluster"] = km.labels_
    joblib.dump(km, config.KMEANS_JOBLIB)
    sil_final = silhouette_score(X, km.labels_)

    # -- 4. Validacion jerarquica --------------------------------------------
    ari = hierarchical_validation(X, km.labels_, k)
    print(f"\n[4] Validacion jerarquica  : ARI KMeans vs Ward = {ari:.3f}")
    print(f"    Dendrograma: {config.DENDROGRAMA_PNG}")

    # -- 5. Proyecciones coloreadas -------------------------------------------
    plot_projection(
        pca_coords, km.labels_,
        f"Proyeccion PCA coloreada por cluster (k={k})",
        f"PC1 ({var[0]:.1%} var.)", f"PC2 ({var[1]:.1%} var.)",
        config.PROYECCION_PCA_PNG,
    )
    plot_projection(
        umap_coords, km.labels_,
        f"Proyeccion UMAP coloreada por cluster (k={k})",
        "UMAP1", "UMAP2",
        config.PROYECCION_UMAP_PNG,
    )
    print(f"\n[5] Proyecciones           : {config.PROYECCION_PCA_PNG}")
    print(f"                             {config.PROYECCION_UMAP_PNG}")

    # -- 6. Persistencia y resumen ----------------------------------------------
    master.to_parquet(config.MASTER_LABELED, index=False)
    print(f"\n[6] Guardado               : {config.MASTER_LABELED}")
    print(f"                             {config.KMEANS_JOBLIB}")
    print("\n========== RESUMEN ==========")
    print(f"k final                    : {k}")
    print(f"Silhouette score final     : {sil_final:.3f}")
    print("Tamano de cada cluster:")
    for c, n in master["cluster"].value_counts().sort_index().items():
        print(f"  cluster {c}: {n} celdas producto x mercado")
    return master


if __name__ == "__main__":
    run()
