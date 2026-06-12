"""
CRISP-DM - Fase 3 (parte 2): Ingenieria de features (Feature Engineering).

Parte de `data/interim/cleaned.parquet` (nivel orden) y produce el dataset
analitico a nivel PRODUCTO:

  - data/processed/master_table.parquet : tabla agregada legible (1 fila
    por producto, con etiquetas y target para EDA/evaluacion).
  - data/processed/X_scaled.npy         : matriz de features escalada.
  - models/transformer.joblib           : ColumnTransformer ajustado.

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
TARGET_COL = "Ganancia_Neta_Arancelaria"


# ---------------------------------------------------------------------------
# Agregacion a nivel producto
# ---------------------------------------------------------------------------
def _mode(series: pd.Series) -> object:
    """Moda determinista: ante empate, pd.Series.mode() ordena los valores."""
    return series.mode().iat[0]


def build_master_table(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega el dataset de ordenes a nivel producto (1 fila por producto)."""
    master = (
        df.groupby(ID_COL)
        .agg(
            **{
                NAME_COL: (NAME_COL, "first"),
                "Total_Sales_Volume": ("Sales", "sum"),
                "Avg_Tariff_Rate": ("Avg_Tariff_Rate", "mean"),
                "Late_Delivery_Rate": ("Late_delivery_risk", "mean"),
                "Avg_Discount_Percent": ("Order Item Discount Rate", "mean"),
                "Market_Region_Dominant": ("Market", _mode),
                TARGET_COL: (TARGET_COL, "sum"),  # solo para EDA/evaluacion
                # Beneficio bruto (sin aranceles): necesario para el
                # simulador what-if del dashboard. NO es feature.
                "Gross_Profit_Total": ("Order Profit Per Order", "sum"),
            }
        )
        .reset_index()
    )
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
    if master[ID_COL].duplicated().any():
        raise ValueError("master_table con productos duplicados.")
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

    print(f"Productos (filas master)   : {len(master):,}")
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
