# AMLLAP — Aplicación de Modelos para Localizar Limitaciones Arancelarias en Productos (DataCo Global)

Proyecto de **minería de datos** sobre el dataset *DataCo Smart Supply Chain*
(**180 519 órdenes**, 2015–2018) que integra la tasa arancelaria **AHS**
(*Effectively Applied Tariff — Simple Average*, WITS / Banco Mundial) de cada
país de destino para medir cuánto margen destruye el arancel y **segmentar los
productos según su resiliencia financiera**.

El proyecto sigue la metodología **CRISP-DM** de extremo a extremo, es
**reproducible** (`python -m src.run_all`, semilla fija) y entrega una
herramienta interactiva de analítica visual con **back-end FastAPI** y
**front-end D3.js**.

---

## Tabla de contenidos

1. [Objetivo](#objetivo)
2. [Metodología CRISP-DM](#metodología-crisp-dm)
3. [Estructura del proyecto](#estructura-del-proyecto)
4. [Instalación](#instalación)
5. [Ejecución del pipeline](#ejecución-del-pipeline)
6. [Vector de características y transformaciones](#vector-de-características-y-transformaciones)
7. [Resultados principales](#resultados-principales)
8. [Herramienta de analítica visual (FastAPI + D3.js)](#herramienta-de-analítica-visual-back-end-fastapi--front-end-d3js)
9. [Datos de entrada](#datos-de-entrada)
10. [Reproducibilidad y artefactos](#reproducibilidad-y-artefactos)
11. [Solución de problemas](#solución-de-problemas)
12. [Referencias](#referencias)

---

## Objetivo

Los aranceles erosionan el margen de forma **desigual** entre productos: el
mismo catálogo enfrenta tasas distintas según el país de destino. El proyecto:

1. **Integra** cada orden con su tasa arancelaria AHS efectiva por
   `(país destino, año)`.
2. **Construye la variable objetivo**:

   ```
   Ganancia_Neta_Arancelaria = Order Profit Per Order − (Avg_Tariff_Rate / 100) × Sales
   ```

3. **Segmenta** las celdas **producto×mercado** en un espacio latente y
   **perfila** cada segmento para priorizar decisiones de *pricing*, *sourcing*
   y logística, identificando explícitamente el segmento de **fuga de margen**.
4. **Cuantifica el traspaso** mediante el **precio efectivo** y escenarios de
   pass-through (φ): absorción total en margen (φ=0) vs. traslado al precio
   del comprador (φ=1).

---

## Metodología CRISP-DM

El pipeline está dividido en módulos dentro de [`src/`](src/), cada uno
correspondiente a una fase. El orquestador [`src/run_all.py`](src/run_all.py)
los ejecuta en orden.

| # | Fase CRISP-DM | Módulo | Entrada → Salida |
|---|---|---|---|
| 1 | *Business Understanding* | (este README) | Definición del objetivo |
| 2a | *Data Acquisition* | [`data_acquisition.py`](src/pipeline/data_acquisition.py) | CSV crudos → `data/interim/merged.parquet` |
| 3a | *Data Preparation* — Limpieza | [`cleaning.py`](src/pipeline/cleaning.py) | `merged.parquet` → `data/interim/cleaned.parquet` |
| 3b | *Data Preparation* — Features | [`features.py`](src/pipeline/features.py) | `cleaned.parquet` → `master_table.parquet`, `X_scaled.npy`, `transformer.joblib` |
| 2b | *Data Understanding* — EDA | [`eda.py`](src/pipeline/eda.py) | → figuras + `correlation_matrix.csv` |
| 4 | *Modeling* | [`modeling.py`](src/pipeline/modeling.py) | `X_scaled.npy` → `master_labeled.parquet`, `kmeans.joblib`, proyecciones |
| 5 | *Evaluation* + Reporte | [`visualize.py`](src/pipeline/visualize.py) | → `cluster_profiles.csv`, `cluster_heatmap.png`, `reports/report.md` |

> El EDA (fase 2) corre **después** de la preparación porque analiza el dataset
> analítico ya integrado: CRISP-DM es **iterativo**, no estrictamente secuencial.

Toda la configuración (rutas, semilla, listas de columnas, transformaciones)
está centralizada en [`src/config.py`](src/config.py) como **única fuente de
verdad**: ningún otro módulo redefine constantes, las importan desde ahí.

### Flujo de datos

```
data/raw/DataCoSupplyChainDataset.csv ─┐
                                       ├─► [2a] ─► merged.parquet (180 519)
data/raw/tariffs_ahs.csv ──────────────┘
                                            │
                          [3a] limpieza ◄───┘
                                            ▼
                          cleaned.parquet (151 951, sin nulos)
                                            │
                          [3b] features ◄───┘
                                            ▼
         master_table.parquet (1 fila por celda producto×mercado) + X_scaled.npy
                                            │
              [2b] EDA  ◄──────────────────┤
              [4] modeling ◄───────────────┘
                                            ▼
              master_labeled.parquet (+ cluster + PCA/UMAP)
                                            │
              [5] evaluación ◄──────────────┘
                                            ▼
              reports/report.md + outputs/{figures,tables}/
```

---

## Estructura del proyecto

```
Dataco-Supply-Chain/
├── data/
│   ├── raw/          # CSV originales (NO versionados)
│   ├── interim/      # merged.parquet, cleaned.parquet (NO versionados)
│   └── processed/    # master_table, X_scaled, master_labeled + tool/latent.json
├── models/           # transformer.joblib, kmeans.joblib (NO versionados)
├── outputs/
│   ├── figures/      # PNG (EDA, selección k, dendrograma, proyecciones, heatmap)
│   └── tables/       # leakage_audit.md, correlation_matrix.csv, cluster_profiles.csv
├── reports/
│   └── report.md     # Informe consolidado (autogenerado)
├── frontend/         # Front-end D3.js (index.html, app.js, style.css)
├── docs/             # instrucciones.md, PDFs del curso
├── src/
│   ├── config.py        # Única fuente de verdad (rutas, semilla, features)
│   ├── run_all.py       # Orquestador del pipeline   → python -m src.run_all
│   ├── tool_data.py     # Datos del tool D3 (MinMax 0–1 + PCA/UMAP + KMeans + KNN)
│   ├── demo_data.py     # Datos sintéticos de demo   → python -m src.demo_data
│   ├── api.py           # Back-end FastAPI           → uvicorn src.api:app
│   └── pipeline/        # Fases CRISP-DM (orquestadas por run_all)
│       ├── data_acquisition.py   # 2a — integración órdenes + aranceles
│       ├── cleaning.py           # 3a — limpieza + auditoría de fugas
│       ├── features.py           # 3b — agregación producto×mercado + features
│       ├── eda.py                # 2b — análisis exploratorio
│       ├── modeling.py           # 4  — PCA/UMAP + KMeans + validación
│       └── visualize.py          # 5  — perfilado + informe
├── Dockerfile · docker-compose.yml · requirements.txt · README.md
```

---

## Instalación

Requiere **Python 3.11+**.

```bash
# 1. Crear y activar un entorno virtual
python -m venv .venv
.\.venv\Scripts\Activate.ps1      # Windows (PowerShell)
# source .venv/bin/activate       # Linux / macOS

# 2. Instalar dependencias
pip install -r requirements.txt
```

### Dependencias ([`requirements.txt`](requirements.txt))

| Paquete | Uso | Versión probada |
|---|---|---|
| `pandas`, `numpy` | Manipulación de datos | 3.0.3 |
| `scikit-learn` | Escalado, PCA, KMeans, métricas | 1.9.0 |
| `umap-learn` | Reducción de dimensionalidad no lineal | 0.5.12 |
| `matplotlib`, `seaborn` | Figuras estáticas del pipeline | — |
| `country_converter` | Normalización país → ISO-3 | — |
| `joblib` | Serialización de modelos | — |
| `pyarrow` | Lectura/escritura Parquet | — |
| `fastapi`, `uvicorn` | Back-end de la herramienta D3.js (API) | — |

---

## Ejecución del pipeline

Coloca los CSV crudos en `data/raw/` (ver [Datos de entrada](#datos-de-entrada))
y ejecuta **todo el pipeline** desde la raíz:

```bash
python -m src.run_all
```

Esto produce, en orden, todos los artefactos intermedios, procesados, figuras,
tablas y el informe final. Cada fase también puede ejecutarse de forma aislada:

```bash
python -m src.data_acquisition   # 2a
python -m src.cleaning           # 3a
python -m src.features           # 3b
python -m src.eda                # 2b
python -m src.modeling           # 4
python -m src.visualize          # 5
```

---

## Vector de características y transformaciones

La unidad de análisis es la **celda producto×mercado**
(`Product Card Id × Market`): se agregan las órdenes limpias a **una fila por
celda**, descartando las celdas con menos de `MIN_ORDERS_PER_CELL` órdenes
(soporte insuficiente). El vector tiene 4 variables numéricas + el mercado en
one-hot. Además se computa el **precio efectivo realizado**
(`Sales / Order Item Quantity`) como capa descriptiva y base de los escenarios
de traspaso φ — **no entra al vector** (deriva de `Sales`).

| Característica | Construcción | Transformación | Justificación |
|---|---|---|---|
| `Total_Sales_Volume` | `sum(Sales)` | `log1p` + StandardScaler | Cola larga de 3 órdenes de magnitud; sin log dominaría toda distancia |
| `Avg_Tariff_Rate` | `mean(arancel AHS)` | RobustScaler | Outliers de países con aranceles extremos |
| `Late_Delivery_Rate` | `mean(Late_delivery_risk)` | StandardScaler | Proporción [0,1] |
| `Avg_Discount_Percent` | `mean(Order Item Discount Rate)` | StandardScaler | Proporción [0,1] |
| `Market_Region_Dominant` | mercado de la celda | OneHotEncoder | Nominal sin orden natural |

### Auditoría de fugas (*data leakage*)

Cuatro columnas se **excluyen del vector** porque filtran información del
objetivo. La exclusión se **verifica programáticamente** en cada ejecución
(`cleaning.py::audit_leakage` falla si alguna aparece como feature) y se
documenta en [`outputs/tables/leakage_audit.md`](outputs/tables/leakage_audit.md):

| Columna | Razón |
|---|---|
| `Product Price` | Precio de etiqueta (revela el nivel de precio a descubrir) |
| `Sales per customer` | Colinealidad con el volumen de ventas |
| `Order Item Total` | Redundancia (combinación lineal de columnas existentes) |
| `Order Profit Per Order` | Componente directo de la variable objetivo |

---

## Resultados principales

> **Nota:** las cifras de esta sección (118 productos, perfiles C0–C3, silueta,
> varianza PCA) corresponden a la corrida previa a **nivel producto**. Tras
> migrar la unidad de análisis a **producto×mercado**, se regeneran al ejecutar
> `python -m src.run_all` con los datos en `data/raw/`; el informe
> [`reports/report.md`](reports/report.md) reporta los valores actualizados.

### Colapso del margen

![Colapso del margen](outputs/figures/eda_univariado.png)

Al aplicar aranceles, la mediana del beneficio por orden **cae ~3.8 USD** y las
órdenes en pérdida pasan de **18.7 % a 20.9 %**.

### Correlación débil = target multiplicativo (no datos no lineales)

La correlación lineal arancel ↔ ganancia neta es **débil** (r = −0.16,
r² = 2.6 %), pero esto refleja que la **variable objetivo es multiplicativa por
construcción** (`Ganancia_Neta = Beneficio − arancel×Ventas`), **no** que la
geometría de los datos sea no lineal. El vector de características es de baja
dimensión y aproximadamente lineal: **PCA es la proyección principal** (ejes
interpretables ≈ arancel/retraso) y **UMAP** se usa como **vista 2D secundaria**.

| Selección de *k* | Proyección UMAP por clúster |
|---|---|
| ![Selección k](outputs/figures/cluster_selection.png) | ![UMAP](outputs/figures/proyeccion_umap.png) |

### Cuatro segmentos de producto

KMeans (k = 4, silueta = **0.286**) sobre los 118 productos:

![Heatmap de clusters](outputs/figures/cluster_heatmap.png)

| Clúster | n | Ventas (mediana) | Arancel | Retraso | Etiqueta de negocio |
|---|---|---|---|---|---|
| C0 | 14 | 2.05 M USD | 2.78 % | 55 % | Locomotoras de volumen (margen defendido) |
| C1 | 54 | 21.8 K | **2.27 %** | 56 % | Rentables de arancel bajo (LATAM–Pacific Asia) |
| C2 | 27 | 11.0 K | 3.06 % | 50 % | Margen comprimido por arancel (Europe) |
| **C3** | 23 | 12.8 K | **3.25 %** | **60 %** | ⚠️ **FUGA DE MARGEN** (Europe): erosión 32.5 % |

El segmento **C3** combina el arancel más alto, la peor tasa de retraso y el
margen mínimo, perdiendo **32.5 %** de su beneficio bruto en aranceles. El
informe completo —con interpretación gerencial y los 6 productos individuales en
pérdida neta— se autogenera en [`reports/report.md`](reports/report.md).

---

## Herramienta de analítica visual (Back-end FastAPI + Front-end D3.js)

Herramienta principal: **arquitectura separada** Back-end (Python) ↔ Front-end
(**D3.js**), de **pantalla única sin pestañas**, a nivel **celda producto×mercado**.

- **Back-end** ([`src/api.py`](src/api.py), FastAPI): expone JSON y calcula
  **bajo demanda** KNN y escenarios de traspaso φ. Los datos los prepara
  [`src/tool_data.py`](src/tool_data.py) con la **doble normalización** (MinMax
  **0–1** dedicada a la herramienta, según el rubro) → PCA 2D + KMeans + base KNN.
- **Front-end** ([`frontend/`](frontend/), D3 v7): 4 cuadrantes enlazados —
  ① Espacio Latente (clic → resalta **vecinos KNN**), ② Ficha de detalle,
  ③ Población (clic en barra → **linqueo inverso** al mapa), ④ Simulador **φ**
  (precio efectivo vs. absorción en margen).

```bash
# 1) pipeline + datos del tool (requiere CSV en data/raw/)
python -m src.run_all
python -m src.tool_data
# 2) levantar back-end + front-end (mismo origen)
uvicorn src.api:app --host 0.0.0.0 --port 8000   # -> http://localhost:8000
```

| Endpoint | Devuelve |
|---|---|
| `GET /api/latent` | celdas producto×mercado (PCA, clúster, arancel, precio efectivo, vulnerabilidad) |
| `GET /api/clusters` | perfiles de clúster + etiqueta de negocio + erosión |
| `GET /api/population?var=market\|cluster\|tariff\|vulnerability` | bins + `cell_id` por barra (linqueo inverso) |
| `GET /api/knn?cell_id=…&k=5` | vecinos más similares (sobre la matriz 0–1) |
| `GET /api/scenario?phi=0.4&group=market` | margen y precio al comprador por segmento bajo traspaso φ |

---

> La herramienta está inspirada en la *tariff-responsive tool* de Nuttah et al.
> (2025, IEEE IEEM) — ver [Referencias](#referencias).

---

## Datos de entrada

Colocar en `data/raw/` (no se versionan):

| Archivo | Descripción | Fuente |
|---|---|---|
| `DataCoSupplyChainDataset.csv` | 180 519 órdenes de la cadena de suministro (encoding `latin-1`) | [Mendeley 8gx2fvg2k6](https://data.mendeley.com/datasets/8gx2fvg2k6/5) |
| `tariffs_ahs.csv` | Tasa AHS *Simple Average* por `(partner_iso3, year)` | WITS / Banco Mundial |

**Notas de integración** (resueltas en el pipeline):

- El país de destino viene en **español**; se normaliza a ISO-3 con 80
  *overrides* explícitos + `country_converter` (0 países sin mapear).
- `tariffs_ahs.csv` usa **códigos legacy de WITS** (ROM, ZAR, SUD, MNT, SER)
  que se normalizan a ISO-3 estándar.
- **EE. UU.** (24 840 órdenes) no figura como *partner* en WITS → sus órdenes
  quedan sin arancel y se descartan en la limpieza; **Cuba** solo tiene arancel
  2018. Tras la limpieza quedan **151 951 órdenes** (84.2 % con arancel).

---

## Reproducibilidad y artefactos

- **Semilla única**: `RANDOM_STATE = 42` en `config.py`, propagada a
  StandardScaler/PCA/UMAP/KMeans. Re-ejecutar produce resultados idénticos.
- **Idempotencia**: cada fase regenera sus salidas desde sus entradas (sin
  estado acumulado).
- **Artefactos generados** (`data/`, `models/` no se versionan; son regenerables):

| Ruta | Contenido |
|---|---|
| `data/interim/merged.parquet` | 180 519 órdenes integradas con aranceles |
| `data/interim/cleaned.parquet` | 151 951 órdenes limpias, 0 nulos |
| `data/processed/master_table.parquet` | celdas producto×mercado (features + target + precio efectivo) |
| `data/processed/X_scaled.npy` | Matriz escalada (1 fila por celda producto×mercado) |
| `data/processed/master_labeled.parquet` | + clúster + coordenadas PCA/UMAP |
| `models/transformer.joblib` | `ColumnTransformer` ajustado |
| `models/kmeans.joblib` | Modelo KMeans (k=4) |
| `outputs/figures/*.png` | 7 figuras del pipeline |
| `outputs/tables/*` | Auditoría de fugas, correlaciones, perfiles |
| `reports/report.md` | Informe consolidado |

---

## Solución de problemas

**`Fatal error in launcher: Unable to create process using '...python.exe'`**
al ejecutar `uvicorn.exe` o `pip.exe`.

> Causa: el entorno virtual se creó cuando la carpeta tenía otro nombre (los
> `.exe` de un venv incrustan la ruta absoluta a `python.exe` y **no son
> reubicables**). Soluciones:
>
> ```powershell
> # Inmediata: invocar vía el python del venv (sí funciona tras renombrar)
> .\.venv\Scripts\python.exe -m uvicorn src.api:app --port 8000
>
> # Permanente: recrear el venv
> Remove-Item -Recurse -Force .venv
> python -m venv .venv
> .\.venv\Scripts\python.exe -m pip install -r requirements.txt
> ```

**`ModuleNotFoundError: No module named 'src'`** al ejecutar un módulo.

> Ejecuta siempre desde la **raíz del proyecto** y con la sintaxis de módulo
> (`python -m src.<fase>`), no `python src/<fase>.py`.

---

## Referencias

> Nuttah, M. M., Holomsha, O., Algabroun, H., & Linhares, C. D. (2025).
> *Visual Analytics for Global Supply Chain Decision-Making: A Tariff-Responsive
> Tool for Managers and Policymakers.* 2025 IEEE International Conference on
> Industrial Engineering and Engineering Management (IEEM), pp. 0445–0449.
> [IEEE Xplore 11357572](https://ieeexplore.ieee.org/abstract/document/11357572)

- Dataset DataCo: <https://data.mendeley.com/datasets/8gx2fvg2k6/5>
- Aranceles AHS: World Integrated Trade Solution (WITS), Banco Mundial.
