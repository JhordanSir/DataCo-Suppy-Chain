"""
Carga los CSV del proyecto a PostgreSQL (base `amllap`) vía COPY.

- Reintenta la codificación (utf-8 -> latin-1: el CSV de DataCo es latin-1).
- Usa COPY FROM STDIN (rápido) con NaN -> NULL correcto.
- if_exists='replace': recrea cada tabla (idempotente).
- NO carga tokenized_access_logs.csv (logs de acceso web, ajenos al análisis
  arancelario; ver README/guia).

Uso:
    python scripts/load_to_postgres.py
"""

import csv
import math
from io import StringIO
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text

DB_URL = "postgresql+psycopg2://postgres:ibencita@2.25.157.100:5440/amllap"
ROOT = Path(__file__).resolve().parents[1]

# (ruta relativa, nombre de tabla, rol)
JOBS = [
    ("data/raw/DataCoSupplyChainDataset.csv", "orders", "fuente"),
    ("data/raw/DescriptionDataCoSupplyChain.csv", "data_dictionary", "fuente"),
    ("data/raw/tariffs_ahs.csv", "tariffs", "fuente"),
    ("data/processed/dataco_merged.csv", "dataco_merged", "derivada"),
    ("data/processed/feature_matrix.csv", "feature_matrix", "derivada"),
    ("data/processed/embeddings_umap.csv", "embeddings_umap", "derivada"),
    ("outputs/tables/cluster_profiles.csv", "cluster_profiles", "derivada"),
    ("outputs/tables/correlation_matrix.csv", "correlation_matrix", "derivada"),
]


def read_csv_any(path: Path) -> pd.DataFrame:
    for enc in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, encoding="latin-1", low_memory=False,
                       encoding_errors="replace")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    # descarta columnas de índice sin nombre (Unnamed: 0, ...)
    return df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]


def copy_method(table, conn, keys, data_iter):
    """method= de to_sql: COPY FROM STDIN, con NaN -> '' (=> NULL en CSV)."""
    dbapi = conn.connection
    with dbapi.cursor() as cur:
        buf = StringIO()
        writer = csv.writer(buf)
        for row in data_iter:
            writer.writerow(
                ["" if (isinstance(v, float) and math.isnan(v)) else v for v in row]
            )
        buf.seek(0)
        cols = ", ".join(f'"{k}"' for k in keys)
        cur.copy_expert(
            f'COPY "{table.name}" ({cols}) FROM STDIN WITH (FORMAT CSV)', buf
        )


def main() -> None:
    engine = create_engine(DB_URL)
    print(f"Conectando a {DB_URL.split('@')[1]} ...")
    results = []
    for rel, table, role in JOBS:
        path = ROOT / rel
        if not path.exists():
            print(f"  [omitido] {rel} (no existe)")
            continue
        df = clean(read_csv_any(path))
        df.to_sql(table, engine, if_exists="replace", index=False,
                  method=copy_method, chunksize=50000)
        results.append((table, role, len(df), len(df.columns)))
        print(f"  [{role:8}] {table:20} {len(df):>7} filas · {len(df.columns)} cols")

    # verificacion: conteo real desde la base
    print("\nVerificación (COUNT(*) en la base):")
    with engine.connect() as c:
        for table, role, n, _ in results:
            db_n = c.execute(text(f'SELECT COUNT(*) FROM "{table}"')).scalar()
            flag = "OK" if db_n == n else f"DISCREPANCIA (csv={n})"
            print(f"  {table:20} {db_n:>7}  {flag}")
    print(f"\nListo: {len(results)} tablas en amllap. "
          "NO se cargó tokenized_access_logs.csv (ajeno al análisis).")


if __name__ == "__main__":
    main()
