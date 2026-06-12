"""
CRISP-DM - Fase 3: Preparacion de los datos (Data Preparation).

Limpieza (DROP_COUNTRIES), eliminacion de fugas (LEAKAGE_COLS), agregacion
por producto y construccion de las features definidas en `config`. Produce
el dataset analitico en `data/processed/`.

NOTA: logica aun no implementada.
"""

from src import config


def run() -> None:
    """Ejecuta la fase de preparacion de los datos."""
    # TODO: limpiar, agregar y construir FEATURE_NUMERIC / FEATURE_CATEGORICAL.
    raise NotImplementedError("Fase 'data_preparation' aun no implementada.")


if __name__ == "__main__":
    run()
