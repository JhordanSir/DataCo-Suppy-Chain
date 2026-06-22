"""
Datos SINTETICOS de demostracion para correr la herramienta D3 sin los CSV
crudos (que no se versionan).

NO son datos reales de DataCo: generan ordenes ficticias con estructura
(arquetipos de producto + arancel dependiente del mercado) para poder lanzar la
API y el front-end y validar el linqueo/KNN/escenarios phi. Para datos reales:
`python -m src.run_all && python -m src.tool_data`.

Uso:
    python -m src.demo_data        # escribe data/processed/tool/latent.json
"""

import json

import numpy as np
import pandas as pd

from src import config, tool_data
from src.pipeline import features

MARKETS = ["LATAM", "Europe", "Pacific Asia", "USCA", "Africa"]
# Arancel medio por mercado (%) — Europe/Africa mas altos.
MARKET_TARIFF = {"LATAM": 1.8, "Europe": 3.4, "Pacific Asia": 2.3,
                 "USCA": 1.2, "Africa": 3.8}
# Arquetipos de producto: (margen_base, riesgo_retraso, escala_ventas).
ARCHETYPES = [
    (0.16, 0.35, 1200),   # rentable, baja logistica
    (0.10, 0.55, 800),    # medio
    (0.05, 0.62, 600),    # margen comprimido
    (0.12, 0.50, 5000),   # locomotora de volumen
]


def generate_orders(n_products: int = 30, seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for pid in range(n_products):
        margin, late_p, scale = ARCHETYPES[pid % len(ARCHETYPES)]
        # Cada producto vende en 3-5 mercados.
        markets = rng.choice(MARKETS, size=int(rng.integers(3, 6)), replace=False)
        for mkt in markets:
            tariff = float(max(0.2, rng.normal(MARKET_TARIFF[mkt], 0.4)))
            n_ord = int(rng.integers(35, 75))
            for _ in range(n_ord):
                sales = float(max(10.0, rng.normal(scale, scale * 0.4)))
                qty = int(rng.integers(1, 6))
                profit = float(rng.normal(sales * margin, sales * 0.04))
                rows.append({
                    "Product Card Id": pid,
                    "Product Name": f"Producto {pid:02d}",
                    "Sales": sales,
                    "Order Item Quantity": qty,
                    "Order Item Discount Rate": float(np.clip(rng.normal(0.12, 0.06), 0, 0.6)),
                    "Late_delivery_risk": int(rng.random() < late_p),
                    "Market": mkt,
                    "Order Region": "Demo",
                    "Avg_Tariff_Rate": tariff,
                    "Order Profit Per Order": profit,
                    "Ganancia_Neta_Arancelaria": profit - (tariff / 100.0) * sales,
                })
    return pd.DataFrame(rows)


def run() -> dict:
    orders = generate_orders()
    master = features.build_master_table(orders)
    features.validate_master_table(master)
    artifact = tool_data.build_tool(master)
    artifact["meta"]["synthetic_demo"] = True
    config.TOOL_LATENT_JSON.write_text(
        json.dumps(artifact, ensure_ascii=False), encoding="utf-8")
    m = artifact["meta"]
    print("=== DATOS SINTETICOS DE DEMOSTRACION (no son DataCo real) ===")
    print(f"Ordenes generadas          : {len(orders):,}")
    print(f"Celdas producto x mercado  : {m['n_cells']:,} (productos={m['n_products']})")
    print(f"Varianza PCA (MinMax 0-1)  : {m['pca_var_sum']:.1%}")
    print(f"Silhouette KMeans (k={m['k']})  : {m['silhouette']:.3f}")
    print(f"Guardado                   : {config.TOOL_LATENT_JSON}")
    return artifact


if __name__ == "__main__":
    run()
