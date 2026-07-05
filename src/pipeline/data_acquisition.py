"""
CRISP-DM - Adquisicion e integracion de datos (Data Acquisition).

Carga el dataset crudo de DataCo, normaliza el pais destino a ISO-3,
integra los aranceles AHS por (pais, anio) y construye la variable
objetivo `Ganancia_Neta_Arancelaria`. Persiste el resultado en
`data/interim/merged.parquet`.

El proceso es idempotente: re-ejecutarlo regenera el mismo parquet a
partir de los datos crudos (no hay estado acumulado).

Uso:
    python -m src.data_acquisition
"""

import logging

import country_converter as coco
import pandas as pd

from src import config, db

# Silencia los WARNING de country_converter: los no-mapeados se capturan
# explicitamente via `not_found=None` y se reportan al final.
logging.getLogger("country_converter").setLevel(logging.ERROR)

DATE_COL = "order date (DateOrders)"
COUNTRY_COL = "Order Country"


# ---------------------------------------------------------------------------
# Funciones pequenas y testeables
# ---------------------------------------------------------------------------
def load_dataco() -> pd.DataFrame:
    """Carga el dataset crudo de DataCo desde la BD (tabla `orders`).

    Fuente principal: PostgreSQL. Si la base no responde, cae al CSV local
    (`config.DATACO_RAW`) con un aviso, para no dejar el pipeline sin datos.
    """
    try:
        return db.read_table("orders")
    except Exception as e:  # conexion caida, tabla ausente, etc.
        print(f"[aviso] no se pudo leer 'orders' de la BD ({e}); "
              f"uso el CSV local {config.DATACO_RAW.name}.")
        return pd.read_csv(config.DATACO_RAW, encoding=config.DATACO_ENCODING)


def parse_order_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Parsea la fecha de orden a datetime y agrega la columna 'year'."""
    out = df.copy()
    out[DATE_COL] = pd.to_datetime(
        out[DATE_COL], format="%m/%d/%Y %H:%M", errors="coerce"
    )
    out["year"] = out[DATE_COL].dt.year
    return out


def filter_date_range(df: pd.DataFrame) -> pd.DataFrame:
    """Filtra las ordenes a la ventana [DATE_START, DATE_END_EXCLUSIVE)."""
    mask = (df[DATE_COL] >= config.DATE_START) & (
        df[DATE_COL] < config.DATE_END_EXCLUSIVE
    )
    return df.loc[mask].reset_index(drop=True)


# Centinela para detectar nombres no convertidos por coco. (Con
# `not_found=None` coco devuelve el nombre ORIGINAL, no None, lo que
# enmascara los fallos en nombres en espanol.)
_NOT_FOUND = "__NOT_FOUND__"


def build_iso3_mapping(countries: pd.Series) -> tuple[dict[str, str], list[str]]:
    """Mapea nombres de pais (en espanol) a ISO-3 sobre los valores unicos.

    Estrategia en dos niveles:
      1. `config.SPANISH_ISO3_OVERRIDES`: mapeo directo de los nombres en
         espanol que coco no reconoce.
      2. coco (country_converter) para el resto: nombres compartidos entre
         espanol e ingles (Argentina, India, Colombia, ...).

    Devuelve (mapping, no_mapeados). Convertir solo los unicos (~160) en vez
    de las ~180k filas hace el proceso rapido y determinista.
    """
    unique_names = sorted(countries.dropna().unique())
    mapping: dict[str, str] = {}
    pending: list[str] = []
    for name in unique_names:
        if name in config.SPANISH_ISO3_OVERRIDES:
            mapping[name] = config.SPANISH_ISO3_OVERRIDES[name]
        else:
            pending.append(name)

    unmatched: list[str] = []
    if pending:
        converter = coco.CountryConverter()
        iso3_codes = converter.convert(pending, to="ISO3", not_found=_NOT_FOUND)
        # coco devuelve un escalar si recibe un solo nombre; normalizamos.
        if isinstance(iso3_codes, str):
            iso3_codes = [iso3_codes]
        for name, code in zip(pending, iso3_codes):
            # Solo se aceptan codigos ISO-3 inequivocos (str de 3 letras);
            # un match ambiguo de coco llega como lista -> no mapeado.
            if isinstance(code, str) and code != _NOT_FOUND and len(code) == 3:
                mapping[name] = code
            else:
                unmatched.append(name)
    return mapping, unmatched


def add_country_iso3(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Agrega la columna 'country_iso3' a partir de 'Order Country'."""
    mapping, unmatched = build_iso3_mapping(df[COUNTRY_COL])
    out = df.copy()
    out["country_iso3"] = out[COUNTRY_COL].map(mapping)
    return out, unmatched


def load_tariffs() -> pd.DataFrame:
    """Carga la tabla de aranceles AHS (partner_iso3, year, ahs_simple_average).

    Normaliza los codigos legacy de WITS (ROM, ZAR, SUD, MNT, SER) a ISO-3
    estandar para que el join con 'country_iso3' funcione.
    """
    try:
        tariffs = db.read_table("tariffs")
    except Exception as e:
        print(f"[aviso] no se pudo leer 'tariffs' de la BD ({e}); "
              f"uso el CSV local {config.TARIFFS_RAW.name}.")
        tariffs = pd.read_csv(config.TARIFFS_RAW)
    expected = {"partner_name", "partner_iso3", "year", "ahs_simple_average"}
    missing = expected - set(tariffs.columns)
    if missing:
        raise ValueError(f"tariffs_ahs.csv sin columnas esperadas: {missing}")
    tariffs["partner_iso3"] = tariffs["partner_iso3"].replace(config.WITS_ISO3_FIXES)
    return tariffs


def merge_tariffs(df: pd.DataFrame, tariffs: pd.DataFrame) -> pd.DataFrame:
    """LEFT JOIN de DataCo con aranceles sobre (country_iso3, year).

    El arancel AHS promedio queda en la columna 'Avg_Tariff_Rate'
    (porcentaje, p. ej. 1.41 = 1.41 %).
    """
    tariff_lookup = tariffs[["partner_iso3", "year", "ahs_simple_average"]].rename(
        columns={"partner_iso3": "country_iso3", "ahs_simple_average": "Avg_Tariff_Rate"}
    )
    # drop_duplicates: garantiza unicidad de la clave y que el LEFT JOIN no
    # multiplique filas (idempotencia del nº de filas).
    tariff_lookup = tariff_lookup.drop_duplicates(subset=["country_iso3", "year"])
    return df.merge(tariff_lookup, on=["country_iso3", "year"], how="left")


def compute_target(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula la variable objetivo Ganancia_Neta_Arancelaria.

    Ganancia_Neta_Arancelaria = Order Profit Per Order
                                - (Avg_Tariff_Rate / 100) * Sales

    Si la orden no tiene arancel (sin match en el join), el objetivo queda
    NaN: la decision de imputar/excluir se toma en data_preparation.
    """
    out = df.copy()
    out["Ganancia_Neta_Arancelaria"] = (
        out["Order Profit Per Order"] - (out["Avg_Tariff_Rate"] / 100.0) * out["Sales"]
    )
    return out


def save_interim(df: pd.DataFrame) -> None:
    """Guarda el dataset integrado en data/interim/merged.parquet (sobrescribe)."""
    df.to_parquet(config.MERGED_INTERIM, index=False)


# ---------------------------------------------------------------------------
# Orquestacion
# ---------------------------------------------------------------------------
def run() -> pd.DataFrame:
    """Ejecuta la adquisicion completa y reporta metricas del proceso."""
    df = load_dataco()
    n_raw = len(df)

    df = parse_order_dates(df)
    df = filter_date_range(df)
    n_filtered = len(df)

    df, unmatched_names = add_country_iso3(df)

    tariffs = load_tariffs()
    df = merge_tariffs(df, tariffs)
    df = compute_target(df)

    save_interim(df)

    # ---- Reporte ----
    has_tariff = df["Avg_Tariff_Rate"].notna()
    pct_tariff = 100.0 * has_tariff.mean() if len(df) else 0.0
    countries_no_tariff = sorted(
        df.loc[df["country_iso3"].notna() & ~has_tariff, COUNTRY_COL].unique()
    )

    print(f"Filas crudas               : {n_raw:,}")
    print(f"Filas tras filtro de fechas: {n_filtered:,} "
          f"({config.DATE_START} a {config.DATE_END_EXCLUSIVE} exclusivo)")
    print(f"Paises sin mapeo a ISO-3   : {len(unmatched_names)}"
          + (f" -> {unmatched_names}" if unmatched_names else ""))
    print(f"Ordenes con arancel        : {pct_tariff:.2f} %")
    print(f"Paises sin match de arancel: {len(countries_no_tariff)}"
          + (f" -> {countries_no_tariff}" if countries_no_tariff else ""))
    print(f"Guardado                   : {config.MERGED_INTERIM}")
    return df


if __name__ == "__main__":
    run()
