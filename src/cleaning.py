"""
CRISP-DM - Fase 3 (parte 1): Limpieza de datos (Cleaning).

Parte de `data/interim/merged.parquet` y produce
`data/interim/cleaned.parquet`:

  1. Elimina filas de paises excluidos (DROP_COUNTRIES) y filas sin
     arancel tras el merge (Avg_Tariff_Rate nulo).
  2. Elimina columnas identificadoras irrelevantes (DROP_ID_COLS).
  3. Elimina columnas 100% nulas y filas con nulos en las columnas
     requeridas por el feature engineering (CLEAN_REQUIRED_COLS).
  4. AUDITORIA DE FUGAS: genera outputs/tables/leakage_audit.md y
     verifica programaticamente que LEAKAGE_COLS no aparezca en la
     definicion de features.

Idempotente: re-ejecutarlo regenera el mismo parquet desde merged.parquet.

Uso:
    python -m src.cleaning
"""

import country_converter as coco
import pandas as pd

from src import config

COUNTRY_COL = "Order Country"


# ---------------------------------------------------------------------------
# Funciones pequenas y testeables
# ---------------------------------------------------------------------------
def load_merged() -> pd.DataFrame:
    """Carga el dataset integrado producido por data_acquisition."""
    return pd.read_parquet(config.MERGED_INTERIM)


def drop_countries_iso3() -> list[str]:
    """Convierte DROP_COUNTRIES (nombres en ingles) a codigos ISO-3."""
    codes = coco.convert(config.DROP_COUNTRIES, to="ISO3", not_found=None)
    if isinstance(codes, str):
        codes = [codes]
    bad = [n for n, c in zip(config.DROP_COUNTRIES, codes) if not isinstance(c, str)]
    if bad:
        raise ValueError(f"DROP_COUNTRIES sin conversion ISO-3: {bad}")
    return codes


def drop_excluded_countries(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Elimina filas cuyo destino esta en DROP_COUNTRIES (via ISO-3).

    Devuelve (df_filtrado, conteo_por_pais_eliminado).
    """
    iso3 = drop_countries_iso3()
    mask = df["country_iso3"].isin(iso3)
    removed_by_country = df.loc[mask, COUNTRY_COL].value_counts()
    return df.loc[~mask].reset_index(drop=True), removed_by_country


def drop_null_tariff(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Elimina filas sin arancel tras el merge (Avg_Tariff_Rate nulo).

    Devuelve (df_filtrado, conteo_por_pais_eliminado).
    """
    mask = df["Avg_Tariff_Rate"].isna()
    removed_by_country = df.loc[mask, COUNTRY_COL].value_counts()
    return df.loc[~mask].reset_index(drop=True), removed_by_country


def drop_identifier_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Elimina las columnas identificadoras de DROP_ID_COLS si existen."""
    present = [c for c in config.DROP_ID_COLS if c in df.columns]
    return df.drop(columns=present), present


def drop_all_null_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Elimina columnas 100% nulas (no aportan informacion)."""
    all_null = [c for c in df.columns if df[c].isna().all()]
    return df.drop(columns=all_null), all_null


def drop_rows_with_null_required(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Elimina filas con nulos en las columnas requeridas para features."""
    required = [c for c in config.CLEAN_REQUIRED_COLS if c in df.columns]
    before = len(df)
    out = df.dropna(subset=required).reset_index(drop=True)
    return out, before - len(out)


def audit_leakage(df: pd.DataFrame) -> None:
    """Auditoria de fugas: verifica y documenta la exclusion de LEAKAGE_COLS.

    - Verifica que ninguna columna de LEAKAGE_COLS este declarada como
      feature en config (fallaria el pipeline si alguien la agrega).
    - Genera outputs/tables/leakage_audit.md con la razon de cada exclusion.
    """
    feature_cols = set(config.FEATURE_NUMERIC) | set(config.FEATURE_CATEGORICAL)
    overlap = feature_cols & set(config.LEAKAGE_COLS)
    if overlap:
        raise ValueError(
            f"LEAKAGE_COLS dentro de la definicion de features: {overlap}"
        )

    lines = [
        "# Auditoria de fugas de informacion (data leakage)",
        "",
        "Las siguientes columnas estan **excluidas del vector de "
        "caracteristicas** (`FEATURE_NUMERIC` / `FEATURE_CATEGORICAL`). "
        "Permanecen en `cleaned.parquet` solo para trazabilidad, EDA e "
        "interpretacion de resultados; el modelado **no** debe consumirlas.",
        "",
        "| Columna | Presente en cleaned.parquet | Razon de exclusion |",
        "|---|---|---|",
    ]
    for col in config.LEAKAGE_COLS:
        present = "si" if col in df.columns else "no"
        reason = config.LEAKAGE_REASONS.get(col, "(sin razon documentada)")
        lines.append(f"| `{col}` | {present} | {reason} |")

    lines += [
        "",
        "## Vector de caracteristicas autorizado",
        "",
        "Definido en `src/config.py` (unica fuente de verdad):",
        "",
        f"- Numericas: {', '.join(f'`{c}`' for c in config.FEATURE_NUMERIC)}",
        f"- Categoricas: {', '.join(f'`{c}`' for c in config.FEATURE_CATEGORICAL)}",
        f"- Etiquetas (no-features): {', '.join(f'`{c}`' for c in config.LABEL_COLS)}",
        "",
        "Verificacion programatica: `audit_leakage()` falla si alguna "
        "columna de `LEAKAGE_COLS` aparece declarada como feature.",
        "",
    ]
    config.LEAKAGE_AUDIT_MD.write_text("\n".join(lines), encoding="utf-8")


def save_cleaned(df: pd.DataFrame) -> None:
    """Guarda el dataset limpio en data/interim/cleaned.parquet (sobrescribe)."""
    df.to_parquet(config.CLEANED_INTERIM, index=False)


# ---------------------------------------------------------------------------
# Orquestacion
# ---------------------------------------------------------------------------
def run() -> pd.DataFrame:
    """Ejecuta la limpieza completa y reporta cada decision en consola."""
    df = load_merged()
    n0 = len(df)
    print(f"Filas de entrada           : {n0:,}")

    # -- 1a. Paises excluidos ------------------------------------------------
    df, by_country = drop_excluded_countries(df)
    print(f"\n[1a] Paises DROP_COUNTRIES : -{by_country.sum():,} filas")
    print("     Motivo: territorios sin datos arancelarios fiables en WITS / "
          "representacion marginal.")
    for pais, n in by_country.items():
        print(f"       - {pais}: {n:,}")

    # -- 1b. Sin arancel tras el merge ---------------------------------------
    df, by_country = drop_null_tariff(df)
    print(f"\n[1b] Avg_Tariff_Rate nulo  : -{by_country.sum():,} filas")
    print("     Motivo: sin match (country_iso3, year) en tariffs_ahs.csv; "
          "la variable objetivo es incalculable para estas ordenes.")
    for pais, n in by_country.head(10).items():
        print(f"       - {pais}: {n:,}")
    if len(by_country) > 10:
        print(f"       ... y {len(by_country) - 10} paises mas")

    # -- 2. Columnas identificadoras -----------------------------------------
    df, dropped_ids = drop_identifier_columns(df)
    print(f"\n[2]  Columnas ID eliminadas: {len(dropped_ids)} -> {dropped_ids}")

    # -- 3a. Columnas 100% nulas ----------------------------------------------
    df, all_null_cols = drop_all_null_columns(df)
    print(f"\n[3a] Columnas 100% nulas   : {len(all_null_cols)} -> {all_null_cols}")

    # -- 3b. Filas con nulos en columnas requeridas ---------------------------
    df, n_null_rows = drop_rows_with_null_required(df)
    print(f"\n[3b] Filas con nulos en columnas requeridas: -{n_null_rows:,}")

    # -- 4. Auditoria de fugas -------------------------------------------------
    audit_leakage(df)
    print(f"\n[4]  Auditoria de fugas    : LEAKAGE_COLS fuera del vector de "
          f"features (verificado).")
    print(f"     Reporte: {config.LEAKAGE_AUDIT_MD}")

    # -- 5. Persistencia --------------------------------------------------------
    save_cleaned(df)

    # -- 6. Resumen --------------------------------------------------------------
    required = [c for c in config.CLEAN_REQUIRED_COLS if c in df.columns]
    nulls_required = int(df[required].isna().sum().sum())
    nulls_total = int(df.isna().sum().sum())
    print("\n========== RESUMEN ==========")
    print(f"Filas finales              : {len(df):,}  (de {n0:,}, "
          f"-{100 * (1 - len(df) / n0):.2f} %)")
    print(f"Columnas finales           : {df.shape[1]}")
    print(f"Nulos en columnas de interes: {nulls_required}  (esperado: 0)")
    print(f"Nulos totales en el frame  : {nulls_total}")
    print(f"Guardado                   : {config.CLEANED_INTERIM}")
    return df


if __name__ == "__main__":
    run()
