"""
Conexion a la base de datos PostgreSQL del proyecto (base `amllap`).

Fuente unica de la URL de conexion: la variable de entorno `AMLLAP_DB_URL`,
cargada desde un archivo `.env` en la raiz del proyecto (no versionado).
Ver `.env.example` para el formato.

    AMLLAP_DB_URL=postgresql+psycopg2://usuario:clave@host:puerto/amllap

Uso:
    from src import db
    df = db.read_table("orders")
"""

import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

# .env vive en la raiz del proyecto (src/db.py -> parents[1]).
_ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(_ENV_PATH)

DB_URL: str | None = os.environ.get("AMLLAP_DB_URL")

_engine = None


def get_engine():
    """Engine SQLAlchemy cacheado. Lanza si falta `AMLLAP_DB_URL`."""
    global _engine
    if _engine is None:
        if not DB_URL:
            raise RuntimeError(
                "Falta AMLLAP_DB_URL. Crea un archivo .env en la raiz "
                "(ver .env.example) con la URL de conexion a Postgres."
            )
        _engine = create_engine(DB_URL, pool_pre_ping=True)
    return _engine


def read_table(name: str) -> pd.DataFrame:
    """Lee una tabla completa de la base como DataFrame (SELECT *)."""
    return pd.read_sql(text(f'SELECT * FROM "{name}"'), get_engine())


def ping() -> bool:
    """Devuelve True si la base responde; util para diagnostico."""
    try:
        with get_engine().connect() as c:
            c.execute(text("SELECT 1"))
        return True
    except Exception:
        return False
