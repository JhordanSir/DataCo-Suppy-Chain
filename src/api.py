"""
Back-end FastAPI de la herramienta de analitica visual (pass-through arancelario).

Separa el BACK-END (modelos/algoritmos/datos en Python) del FRONT-END (D3.js).
Sirve, como JSON, el espacio latente producto x mercado, los perfiles de
cluster y la distribucion de poblacion; y calcula **bajo demanda** los vecinos
KNN y los escenarios de traspaso phi. Tambien sirve el front-end estatico.

Datos: `data/processed/tool/latent.json` (generado por `src/tool_data.py`).

Lanzamiento:
    uvicorn src.api:app --host 0.0.0.0 --port 8000
    # -> http://localhost:8000
"""

import json

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sklearn.neighbors import NearestNeighbors

from src import config

app = FastAPI(title="AMLLAP — Pass-through arancelario", version="1.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

# Estado cacheado (se carga en el primer request: import barato y testeable).
_STATE: dict | None = None


def get_state() -> dict:
    """Carga latent.json una vez y ajusta el modelo KNN (sobre la matriz 0-1)."""
    global _STATE
    if _STATE is None:
        if not config.TOOL_LATENT_JSON.exists():
            raise HTTPException(
                status_code=503,
                detail="Falta data/processed/tool/latent.json. "
                       "Ejecuta `python -m src.tool_data`.",
            )
        artifact = json.loads(config.TOOL_LATENT_JSON.read_text(encoding="utf-8"))
        cells = artifact["cells"]
        vecs = np.array([c["vec"] for c in cells], dtype=float)
        index = {c["cell_id"]: i for i, c in enumerate(cells)}
        nn = NearestNeighbors(n_neighbors=min(11, len(cells))).fit(vecs)
        _STATE = {"artifact": artifact, "cells": cells, "vecs": vecs,
                  "index": index, "nn": nn}
    return _STATE


def _public_cell(c: dict) -> dict:
    """Celda sin el vector interno (no se expone al front)."""
    return {k: v for k, v in c.items() if k != "vec"}


@app.get("/api/meta")
def meta() -> dict:
    return get_state()["artifact"]["meta"]


@app.get("/api/latent")
def latent() -> JSONResponse:
    cells = [_public_cell(c) for c in get_state()["cells"]]
    return JSONResponse(cells)


@app.get("/api/clusters")
def clusters() -> JSONResponse:
    return JSONResponse(get_state()["artifact"]["clusters"])


@app.get("/api/population")
def population(var: str = Query("market")) -> JSONResponse:
    pop = get_state()["artifact"]["population"]
    if var not in pop:
        raise HTTPException(404, f"variable '{var}' no disponible: {list(pop)}")
    return JSONResponse({"var": var, "bins": pop[var]})


@app.get("/api/knn")
def knn(cell_id: str, k: int = Query(5, ge=1, le=20)) -> JSONResponse:
    """k celdas mas similares en la matriz 0-1 (valida el espacio latente)."""
    st = get_state()
    if cell_id not in st["index"]:
        raise HTTPException(404, f"cell_id desconocido: {cell_id}")
    i = st["index"][cell_id]
    n_query = min(k + 1, len(st["cells"]))
    dist, idx = st["nn"].kneighbors(st["vecs"][i:i + 1], n_neighbors=n_query)
    out = []
    for d, j in zip(dist[0], idx[0]):
        if j == i:
            continue
        out.append({"cell_id": st["cells"][j]["cell_id"], "distance": float(d)})
    return JSONResponse({"cell_id": cell_id, "neighbors": out[:k]})


@app.get("/api/border")
def border(k: int = Query(5, ge=1, le=20)) -> JSONResponse:
    """Celdas fronterizas / anomalias (T3): la mayoria de sus k vecinos KNN
    (matriz 0-1) pertenecen a un cluster distinto al suyo, de modo que su
    etiqueta de segmento contradice su vecindario. Reutiliza el mismo modelo
    KNN que /api/knn."""
    st = get_state()
    cells = st["cells"]
    n_query = min(k + 1, len(cells))
    _, idx = st["nn"].kneighbors(st["vecs"], n_neighbors=n_query)
    ids = []
    for i, c in enumerate(cells):
        same = seen = 0
        for j in idx[i]:
            if j == i:
                continue
            if seen >= k:
                break
            if cells[j]["cluster"] == c["cluster"]:
                same += 1
            seen += 1
        if same <= (k - 1) // 2:   # mayoria de vecinos en otro cluster
            ids.append(c["cell_id"])
    return JSONResponse({"k": k, "cell_ids": ids})


@app.get("/api/scenario")
def scenario(
    phi: float = Query(0.0, ge=0.0, le=1.0),
    rate: float | None = Query(None, ge=0.0, le=100.0),
    group: str = Query("market"),
) -> JSONResponse:
    """Escenario de traspaso phi por segmento.

    Margen(phi) = Gross - (1-phi) * t * Volumen, con t = rate/100 (si se da una
    tasa uniforme) o el arancel propio de cada celda. phi=0 = absorcion total;
    phi=1 = pass-through completo (el precio sube, el margen no cae).
    Precio al comprador = Precio_Efectivo * (1 + phi * t).
    """
    cells = get_state()["cells"]
    keyers = {
        "market": lambda c: c["market"],
        "cluster": lambda c: f"C{c['cluster']}",
        "product": lambda c: c["product"],
        "all": lambda c: "Total",
    }
    if group not in keyers:
        raise HTTPException(404, f"group '{group}' no valido: {list(keyers)}")
    key = keyers[group]

    groups: dict[str, dict] = {}
    for c in cells:
        t = (rate if rate is not None else c["tariff"]) / 100.0
        vol = c["volume"]
        margin_phi = c["gross_profit"] - (1.0 - phi) * t * vol
        g = groups.setdefault(key(c), {
            "segment": key(c), "n_cells": 0, "volume": 0.0, "gross": 0.0,
            "net_real": 0.0, "margin_phi": 0.0, "tariff_wsum": 0.0,
            "eff_price_sum": 0.0, "eff_price_n": 0, "n_negative": 0})
        g["n_cells"] += 1
        g["volume"] += vol
        g["gross"] += c["gross_profit"]
        g["net_real"] += c["net_gain"]
        g["margin_phi"] += margin_phi
        g["tariff_wsum"] += c["tariff"] * vol
        if c["effective_price"] is not None:
            g["eff_price_sum"] += c["effective_price"]
            g["eff_price_n"] += 1
        if margin_phi < 0:
            g["n_negative"] += 1

    segments = []
    for g in groups.values():
        vol = g["volume"] or 1.0
        mean_tariff = g["tariff_wsum"] / vol
        eff_price = (g["eff_price_sum"] / g["eff_price_n"]
                     if g["eff_price_n"] else None)
        rate_used = rate if rate is not None else mean_tariff
        segments.append({
            "segment": g["segment"],
            "n_cells": g["n_cells"],
            "volume": g["volume"],
            "margin_pct_real": 100.0 * g["net_real"] / vol,
            "margin_pct_phi": 100.0 * g["margin_phi"] / vol,
            "margin_phi": g["margin_phi"],
            "mean_tariff": mean_tariff,
            "effective_price": eff_price,
            "buyer_price": (None if eff_price is None
                            else eff_price * (1.0 + phi * rate_used / 100.0)),
            "buyer_price_increase_pct": phi * rate_used,
            "n_negative": g["n_negative"],
        })
    segments.sort(key=lambda s: s["margin_pct_phi"])
    return JSONResponse({"phi": phi, "rate": rate, "group": group,
                         "segments": segments})


# El front-end estatico se monta al FINAL (las rutas /api/* tienen prioridad).
if config.FRONTEND_DIR.exists():
    from fastapi.staticfiles import StaticFiles

    app.mount("/", StaticFiles(directory=str(config.FRONTEND_DIR), html=True),
              name="frontend")
