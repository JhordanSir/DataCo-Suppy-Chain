"""
CRISP-DM - Fase 3 (parte 2): Ingenieria de features (Feature Engineering).

Parte de `data/interim/cleaned.parquet` (nivel orden) y produce el dataset
analitico a nivel CELDA PRODUCTO x MERCADO (Product Card Id x Market):

  - data/processed/master_table.parquet : tabla agregada legible (1 fila
    por celda producto x mercado, con etiquetas, precio efectivo y target
    para EDA/evaluacion).
  - data/processed/X_scaled.npy         : matriz de features escalada.
  - models/transformer.joblib           : ColumnTransformer ajustado.

El mismo producto enfrenta tasas arancelarias distintas segun el mercado, por
lo que la unidad de analisis es la celda producto x mercado. Las celdas con
menos de config.MIN_ORDERS_PER_CELL ordenes se descartan (soporte insuficiente).

Las transformaciones por variable estan documentadas en config.TRANSFORMS;
este modulo las implementa de forma EXACTA.

Idempotente: re-ejecutarlo regenera los tres artefactos desde cleaned.parquet.

Uso:
    python -m src.features
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    RobustScaler,
    StandardScaler,
)

from src import config

ID_COL = "Product Card Id"
NAME_COL = "Product Name"
MARKET_COL = "Market"
TARGET_COL = "Ganancia_Neta_Arancelaria"


# ---------------------------------------------------------------------------
# Agregacion a nivel celda producto x mercado
# ---------------------------------------------------------------------------
def build_master_table(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega las ordenes a nivel celda producto x mercado.

    Una fila por (Product Card Id x Market). Calcula el precio efectivo
    realizado (Sales/Quantity) como capa descriptiva y filtra las celdas con
    menos de config.MIN_ORDERS_PER_CELL ordenes (soporte insuficiente).
    """
    master = (
        df.groupby([ID_COL, MARKET_COL])
        .agg(
            **{
                NAME_COL: (NAME_COL, "first"),
                "Total_Sales_Volume": ("Sales", "sum"),
                "Total_Quantity": ("Order Item Quantity", "sum"),
                "Avg_Tariff_Rate": ("Avg_Tariff_Rate", "mean"),
                "Late_Delivery_Rate": ("Late_delivery_risk", "mean"),
                "Avg_Discount_Percent": ("Order Item Discount Rate", "mean"),
                TARGET_COL: (TARGET_COL, "sum"),  # solo para EDA/evaluacion
                # Beneficio bruto (sin aranceles): base de los escenarios de
                # traspaso phi del simulador. NO es feature.
                "Gross_Profit_Total": ("Order Profit Per Order", "sum"),
                "N_Ordenes": ("Sales", "size"),
            }
        )
        .reset_index()
    )
    # A nivel celda el mercado dominante es el propio mercado de la celda.
    master["Market_Region_Dominant"] = master[MARKET_COL]
    # Precio efectivo realizado (descriptivo / escenarios; NO feature).
    master["Precio_Efectivo"] = (
        master["Total_Sales_Volume"]
        / master["Total_Quantity"].replace(0, np.nan)
    )
    # Umbral de soporte: descarta celdas con muy pocas ordenes.
    master = master.loc[
        master["N_Ordenes"] >= config.MIN_ORDERS_PER_CELL
    ].reset_index(drop=True)
    return master


def validate_master_table(master: pd.DataFrame) -> None:
    """Garantiza el contrato de la tabla maestra antes de transformar."""
    expected = (
        config.LABEL_COLS
        + config.FEATURE_NUMERIC
        + config.FEATURE_CATEGORICAL
        + [TARGET_COL]
    )
    missing = [c for c in expected if c not in master.columns]
    if missing:
        raise ValueError(f"master_table sin columnas esperadas: {missing}")
    if master[[ID_COL, MARKET_COL]].duplicated().any():
        raise ValueError("master_table con celdas producto x mercado duplicadas.")
    if master.empty:
        raise ValueError(
            "master_table vacia: MIN_ORDERS_PER_CELL "
            f"({config.MIN_ORDERS_PER_CELL}) descarta todas las celdas; bajalo."
        )
    feature_cols = config.FEATURE_NUMERIC + config.FEATURE_CATEGORICAL
    if master[feature_cols].isna().any().any():
        raise ValueError("master_table con nulos en columnas de features.")


# ---------------------------------------------------------------------------
# Transformador (las transformaciones EXACTAS de config.TRANSFORMS)
# ---------------------------------------------------------------------------
def build_transformer() -> ColumnTransformer:
    """ColumnTransformer con la transformacion exacta de cada feature.

    - Total_Sales_Volume   : log1p -> StandardScaler (cola larga)
    - Avg_Tariff_Rate      : RobustScaler (outliers de aranceles extremos)
    - Late_Delivery_Rate   : StandardScaler
    - Avg_Discount_Percent : StandardScaler
    - Market_Region_Dominant: OneHotEncoder(handle_unknown='ignore')
    """
    log_standard = Pipeline(
        [
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("sales", log_standard, ["Total_Sales_Volume"]),
            ("tariff", RobustScaler(), ["Avg_Tariff_Rate"]),
            ("late", StandardScaler(), ["Late_Delivery_Rate"]),
            ("discount", StandardScaler(), ["Avg_Discount_Percent"]),
            (
                "market",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ["Market_Region_Dominant"],
            ),
        ],
        remainder="drop",  # etiquetas y target NUNCA entran a la matriz
        verbose_feature_names_out=False,
    )


def fit_transform_features(
    master: pd.DataFrame,
) -> tuple[np.ndarray, ColumnTransformer, list[str]]:
    """Ajusta el transformador y devuelve (X_scaled, transformer, nombres)."""
    transformer = build_transformer()
    X = transformer.fit_transform(master)
    feature_names = list(transformer.get_feature_names_out())
    return X, transformer, feature_names


# ---------------------------------------------------------------------------
# Persistencia
# ---------------------------------------------------------------------------
def save_artifacts(
    master: pd.DataFrame, X: np.ndarray, transformer: ColumnTransformer
) -> None:
    """Guarda tabla maestra, matriz escalada y transformador (sobrescribe)."""
    master.to_parquet(config.MASTER_TABLE, index=False)
    np.save(config.X_SCALED_NPY, X)
    joblib.dump(transformer, config.TRANSFORMER_JOBLIB)


# ---------------------------------------------------------------------------
# Orquestacion
# ---------------------------------------------------------------------------
def run() -> pd.DataFrame:
    """Ejecuta la ingenieria de features completa y reporta el resultado."""
    df = pd.read_parquet(config.CLEANED_INTERIM)

    master = build_master_table(df)
    validate_master_table(master)

    X, transformer, feature_names = fit_transform_features(master)
    save_artifacts(master, X, transformer)

    print(f"Celdas producto x mercado  : {len(master):,} "
          f"(umbral >= {config.MIN_ORDERS_PER_CELL} ordenes/celda)")
    print(f"Productos distintos        : {master[ID_COL].nunique():,}")
    print(f"Shape de X_scaled          : {X.shape}")
    print(f"Columnas tras transformar  : {len(feature_names)}")
    for name in feature_names:
        print(f"  - {name}")
    print(f"Guardado                   : {config.MASTER_TABLE}")
    print(f"                             {config.X_SCALED_NPY}")
    print(f"                             {config.TRANSFORMER_JOBLIB}")
    return master


if __name__ == "__main__":
    run()
