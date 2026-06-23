"""
CRISP-DM - Fase 2 (iterada): Analisis exploratorio del dataset analitico.

Parte de `data/interim/cleaned.parquet` (nivel orden) y
`data/processed/master_table.parquet` (nivel producto x mercado):

  1. UNIVARIADO ("colapso del margen"): histogramas+KDE lado a lado del
     beneficio sin aranceles vs con aranceles -> eda_univariado.png
  2. BIVARIADO: matriz de correlacion de Pearson de las variables del
     dataset analitico -> eda_correlacion.png + correlation_matrix.csv
  3. Reporta la correlacion arancel vs ganancia neta y argumenta por que
     una relacion lineal debil justifica un espacio latente NO lineal (UMAP).

Idempotente: re-ejecutarlo regenera las mismas figuras/tablas.

Uso:
    python -m src.eda
"""

import matplotlib

matplotlib.use("Agg")  # backend sin pantalla (pipeline reproducible)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr

from src import config

PROFIT_COL = "Order Profit Per Order"
TARGET_COL = "Ganancia_Neta_Arancelaria"

# Variables del analisis bivariado (nivel producto x mercado).
CORR_COLS = config.FEATURE_NUMERIC + [TARGET_COL]

sns.set_theme(style="whitegrid", context="talk")


# ---------------------------------------------------------------------------
# Carga
# ---------------------------------------------------------------------------
def load_orders() -> pd.DataFrame:
    """Ordenes limpias (nivel orden): para el analisis univariado."""
    return pd.read_parquet(
        config.CLEANED_INTERIM, columns=[PROFIT_COL, TARGET_COL]
    )


def load_master() -> pd.DataFrame:
    """Tabla maestra (nivel producto x mercado): para el analisis bivariado."""
    return pd.read_parquet(config.MASTER_TABLE)


# ---------------------------------------------------------------------------
# 1. Univariado: colapso del margen
# ---------------------------------------------------------------------------
def plot_margin_collapse(orders: pd.DataFrame) -> None:
    """Dos histogramas (con KDE) comparando el beneficio sin/con aranceles.

    Misma escala en ambos paneles para que el desplazamiento hacia valores
    negativos sea visualmente honesto.
    """
    sin = orders[PROFIT_COL]
    con = orders[TARGET_COL]

    # Rango comun (percentiles 0.5-99.5 de ambas series) para ejes honestos.
    lo = min(sin.quantile(0.005), con.quantile(0.005))
    hi = max(sin.quantile(0.995), con.quantile(0.995))

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), sharey=True)

    panels = [
        (axes[0], sin, "A) Sin aranceles\n(Order Profit Per Order)", "#2a9d8f"),
        (axes[1], con, "B) Con aranceles\n(Ganancia Neta Arancelaria)", "#e76f51"),
    ]
    for ax, serie, titulo, color in panels:
        sns.histplot(
            x=serie, bins=60, binrange=(lo, hi), kde=True, color=color,
            edgecolor="white", linewidth=0.3, ax=ax,
        )
        pct_neg = 100.0 * (serie < 0).mean()
        mediana = serie.median()
        ax.axvline(0, color="black", linestyle="--", linewidth=1.2)
        ax.axvline(mediana, color=color, linestyle="-", linewidth=2,
                   label=f"Mediana: {mediana:,.1f} USD")
        ax.plot([], [], " ", label=f"Ordenes en perdida: {pct_neg:.1f} %")
        ax.set_title(titulo, fontsize=15)
        ax.set_xlabel("USD por orden")
        ax.set_xlim(lo, hi)
        ax.legend(loc="upper left", fontsize=11, frameon=True)
    axes[0].set_ylabel("Numero de ordenes")

    delta = con.median() - sin.median()
    fig.suptitle(
        "Colapso del margen: el arancel desplaza la distribucion hacia la perdida\n"
        f"(la mediana cae {abs(delta):,.1f} USD por orden al aplicar aranceles)",
        fontsize=17, y=1.02,
    )
    fig.tight_layout()
    fig.savefig(config.EDA_UNIVARIADO_PNG, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Bivariado: matriz de correlacion
# ---------------------------------------------------------------------------
def correlation_matrix(master: pd.DataFrame) -> pd.DataFrame:
    """Matriz de Pearson entre las variables del dataset analitico."""
    return master[CORR_COLS].corr(method="pearson")


def plot_correlation(corr: pd.DataFrame) -> None:
    """Heatmap de la matriz de correlacion -> eda_correlacion.png."""
    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)  # solo triangulo inferior
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="vlag", center=0,
        vmin=-1, vmax=1, square=True, linewidths=0.8,
        cbar_kws={"label": "r de Pearson"}, ax=ax,
        annot_kws={"fontsize": 12},
    )
    ax.set_title("Correlacion lineal entre variables (nivel producto x mercado)",
                 fontsize=15, pad=14)
    ax.tick_params(labelsize=11)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    fig.tight_layout()
    fig.savefig(config.EDA_CORRELACION_PNG, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Argumento: correlacion lineal debil -> espacio latente no lineal
# ---------------------------------------------------------------------------
def report_tariff_correlation(master: pd.DataFrame) -> float:
    """Imprime r (Pearson) y rho (Spearman) arancel vs ganancia y el argumento."""
    pearson_r = master["Avg_Tariff_Rate"].corr(master[TARGET_COL])
    rho, _ = spearmanr(master["Avg_Tariff_Rate"], master[TARGET_COL])

    print(f"\nCorrelacion Avg_Tariff_Rate vs {TARGET_COL}:")
    print(f"  r de Pearson  : {pearson_r:+.3f}")
    print(f"  rho de Spearman: {rho:+.3f}")
    print(f"  varianza explicada por la relacion lineal: r^2 = {pearson_r**2:.1%}")
    print(
        "\nPor que esto justifica un espacio latente NO LINEAL (UMAP):\n"
        f"  1. La relacion lineal marginal es debil: el arancel por si solo\n"
        f"     explica ~{pearson_r**2:.0%} de la varianza de la ganancia neta. Un metodo\n"
        "     lineal (PCA, correlaciones) apenas veria estructura aqui.\n"
        "  2. Pero el target es MULTIPLICATIVO por construccion:\n"
        "     ganancia = beneficio - (arancel/100) x ventas. El efecto del\n"
        "     arancel esta condicionado al volumen y al mercado dominante:\n"
        "     interacciones que Pearson (relacion marginal y global) no captura.\n"
        "  3. UMAP preserva vecindades LOCALES en el espacio completo de\n"
        "     features (7 dimensiones tras OHE): puede separar segmentos de\n"
        "     productos definidos por combinaciones no lineales (p. ej.\n"
        "     'alto volumen + arancel alto + LATAM') aunque ninguna variable\n"
        "     individual correlacione fuerte con el margen.\n"
    )
    return pearson_r


# ---------------------------------------------------------------------------
# Orquestacion
# ---------------------------------------------------------------------------
def run() -> None:
    """Ejecuta el EDA completo y persiste figuras y tablas."""
    orders = load_orders()
    master = load_master()

    plot_margin_collapse(orders)
    print(f"[1] Univariado guardado    : {config.EDA_UNIVARIADO_PNG}")

    corr = correlation_matrix(master)
    corr.to_csv(config.CORRELATION_MATRIX_CSV, encoding="utf-8")
    plot_correlation(corr)
    print(f"[2] Heatmap guardado       : {config.EDA_CORRELACION_PNG}")
    print(f"    Matriz CSV             : {config.CORRELATION_MATRIX_CSV}")

    report_tariff_correlation(master)


if __name__ == "__main__":
    run()
