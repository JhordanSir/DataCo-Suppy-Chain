"""
Orquestador del pipeline CRISP-DM.

Invoca cada fase en orden. La logica de cada fase vive en su propio modulo;
aqui solo se define la secuencia de ejecucion.

Uso:
    python -m src.run_all
"""

from src import config
from src.pipeline import data_acquisition
from src.pipeline import cleaning
from src.pipeline import features
from src.pipeline import eda
from src.pipeline import modeling
from src.pipeline import visualize

# Secuencia de fases del pipeline (orden CRISP-DM).
# Nota: la fase 1 (Business Understanding) es documental -> README.md.
# La fase 3 (Data Preparation) se compone de limpieza (3a) + features (3b).
# El EDA (fase 2, iterada) corre tras la preparacion porque analiza el
# dataset analitico ya integrado (CRISP-DM es iterativo, no estrictamente
# secuencial).
PIPELINE = [
    ("Fase 2a - Adquisicion e integracion de datos", data_acquisition.run),
    ("Fase 3a - Limpieza de datos", cleaning.run),
    ("Fase 3b - Ingenieria de features", features.run),
    ("Fase 2b - EDA del dataset analitico", eda.run),
    ("Fase 4 - Modelado", modeling.run),
    ("Fase 5 - Evaluacion y reporte", visualize.run),
]


def main() -> None:
    """Ejecuta todas las fases del pipeline en orden."""
    for nombre, fase in PIPELINE:
        print(f"==> {nombre}")
        fase()
        print(f"<== {nombre} completada\n")


if __name__ == "__main__":
    main()
