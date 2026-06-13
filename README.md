# DataCo Global — Diagnóstico de Resiliencia Financiera ante Aranceles AHS

Proyecto de **minería de datos** sobre el dataset *DataCo Smart Supply Chain*
(**180 519 órdenes**, 2015–2018) que integra la tasa arancelaria **AHS**
(*Effectively Applied Tariff — Simple Average*, WITS / Banco Mundial) de cada
país de destino para medir cuánto margen destruye el arancel y **segmentar los
productos según su resiliencia financiera**.

El proyecto sigue la metodología **CRISP-DM** de extremo a extremo, es
**reproducible** (`python -m src.run_all`, semilla fija) y entrega dos
dashboards interactivos (Streamlit + Plotly).

---

## Tabla de contenidos

1. [Objetivo](#objetivo)
2. [Metodología CRISP-DM](#metodología-crisp-dm)
3. [Estructura del proyecto](#estructura-del-proyecto)
4. [Instalación](#instalación)
5. [Ejecución del pipeline](#ejecución-del-pipeline)
6. [Vector de características y transformaciones](#vector-de-características-y-transformaciones)
7. [Resultados principales](#resultados-principales)
8. [Dashboards interactivos](#dashboards-interactivos)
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

3. **Segmenta** los productos en un espacio latente y **perfila** cada
   segmento para priorizar decisiones de *pricing*, *sourcing* y logística,
   identificando explícitamente el segmento de **fuga de margen**.

---

## Metodología CRISP-DM

El pipeline está dividido en módulos dentro de [`src/`](src/), cada uno
correspondiente a una fase. El orquestador [`src/run_all.py`](src/run_all.py)
los ejecuta en orden.

| # | Fase CRISP-DM | Módulo | Entrada → Salida |
|---|---|---|---|
| 1 | *Business Understanding* | (este README) | Definición del objetivo |
| 2a | *Data Acquisition* | [`data_acquisition.py`](src/data_acquisition.py) | CSV crudos → `data/interim/merged.parquet` |
| 3a | *Data Preparation* — Limpieza | [`cleaning.py`](src/cleaning.py) | `merged.parquet` → `data/interim/cleaned.parquet` |
| 3b | *Data Preparation* — Features | [`features.py`](src/features.py) | `cleaned.parquet` → `master_table.parquet`, `X_scaled.npy`, `transformer.joblib` |
| 2b | *Data Understanding* — EDA | [`eda.py`](src/eda.py) | → figuras + `correlation_matrix.csv` |
| 4 | *Modeling* | [`modeling.py`](src/modeling.py) | `X_scaled.npy` → `master_labeled.parquet`, `kmeans.joblib`, proyecciones |
| 5 | *Evaluation* + Reporte | [`visualize.py`](src/visualize.py) | → `cluster_profiles.csv`, `cluster_heatmap.png`, `reports/report.md` |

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
              master_table.parquet (118 productos) + X_scaled.npy (118×7)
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
│   └── processed/    # master_table, X_scaled, master_labeled + CSV de dashboard
├── models/           # transformer.joblib, kmeans.joblib (NO versionados)
├── outputs/
│   ├── figures/      # 7 PNG (EDA, selección k, dendrograma, proyecciones, heatmap)
│   └── tables/       # leakage_audit.md, correlation_matrix.csv, cluster_profiles.csv
├── reports/
│   └── report.md     # Informe consolidado (autogenerado)
├── src/
│   ├── config.py             # Única fuente de verdad
│   ├── data_acquisition.py   # Fase 2a — integración órdenes + aranceles
│   ├── cleaning.py           # Fase 3a — limpieza + auditoría de fugas
│   ├── features.py           # Fase 3b — agregación + transformaciones
│   ├── eda.py                # Fase 2b — análisis exploratorio
│   ├── modeling.py           # Fase 4  — PCA/UMAP + KMeans + validación
│   ├── visualize.py          # Fase 5  — perfilado + informe
│   ├── run_all.py            # Orquestador del pipeline
│   ├── export_dashboard_data.py  # Puente: genera los CSV del dashboard
│   └── dashboard.py          # Dashboard de 4 cuadrantes (nivel categoría)
├── app.py            # Dashboard simple (nivel producto)
├── requirements.txt
└── README.md
```

> Los módulos `data_understanding.py`, `data_preparation.py` y `evaluation.py`
> son *stubs* heredados del andamiaje inicial y **no forman parte del pipeline
> activo** (su lógica vive en `eda.py`, `cleaning.py`+`features.py` y
> `visualize.py` respectivamente).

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
| `streamlit`, `plotly` | Dashboards interactivos | 1.58.0 / 6.8.0 |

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

La unidad de análisis es el **producto** (`Product Card Id`): se agregan las
órdenes limpias a **118 productos**. El vector tiene 4 variables numéricas + 1
categórica → **7 dimensiones** tras one-hot.

| Característica | Construcción | Transformación | Justificación |
|---|---|---|---|
| `Total_Sales_Volume` | `sum(Sales)` | `log1p` + StandardScaler | Cola larga de 3 órdenes de magnitud; sin log dominaría toda distancia |
| `Avg_Tariff_Rate` | `mean(arancel AHS)` | RobustScaler | Outliers de países con aranceles extremos |
| `Late_Delivery_Rate` | `mean(Late_delivery_risk)` | StandardScaler | Proporción [0,1] |
| `Avg_Discount_Percent` | `mean(Order Item Discount Rate)` | StandardScaler | Proporción [0,1] |
| `Market_Region_Dominant` | moda de `Market` | OneHotEncoder | Nominal sin orden natural |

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

### Colapso del margen

![Colapso del margen](outputs/figures/eda_univariado.png)

Al aplicar aranceles, la mediana del beneficio por orden **cae ~3.8 USD** y las
órdenes en pérdida pasan de **18.7 % a 20.9 %**.

### Estructura no lineal

La correlación lineal arancel ↔ ganancia neta es **débil** (r = −0.16,
r² = 2.6 %), pero el objetivo es multiplicativo por construcción. Esto justifica
un espacio latente **no lineal** (UMAP) frente a métodos puramente lineales.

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

## Dashboards interactivos

El proyecto incluye **dos** dashboards (Streamlit + Plotly).

### 1. Dashboard de 4 cuadrantes — nivel categoría (recomendado)

Página única con cuatro cuadrantes enlazados (*data linking* total) sobre las
**50 categorías** de producto.

```bash
# Paso 1: generar los CSV que el dashboard consume (a partir de cleaned.parquet)
python -m src.export_dashboard_data
# Paso 2: lanzar
streamlit run src/dashboard.py
```

| Cuadrante | Contenido | Interacción |
|---|---|---|
| **Q1** Espacio Latente PCA | Scatter por categoría (color = riesgo logístico, tamaño = volumen, símbolo = clúster) | Click/lazo → Q2 |
| **Q2** Ficha de detalle | Histogramas de ganancia base y días de envío (selección vs. clúster) + métricas | Reacciona a Q1 |
| **Q3** Población general | Distribución por estado de entrega / modo / región / año | Click en barra → resalta Q1 |
| **Q4** Simulador AHS | Beneficio teórico vs. neto por grupo, línea AHS, umbral de rentabilidad, tabla descargable | Controles propios |

El *data linking* usa la **API nativa** de Streamlit
(`st.plotly_chart(..., on_select="rerun")`), sin dependencias externas.

> Los tres CSV (`dataco_merged.csv`, `feature_matrix.csv`, `embeddings_umap.csv`)
> los genera `export_dashboard_data.py` agregando el dataset limpio a nivel
> categoría; viven en `data/processed/` (regenerables).

### 2. Dashboard simple — nivel producto

```bash
streamlit run app.py
```

Mapa de productos con toggle **PCA/UMAP**, filtros por mercado y segmento, tabla
de perfiles y un **simulador *what-if*** que aplica una tasa AHS uniforme y
recalcula el margen agregado.

> Ambos están inspirados en la herramienta *tariff-responsive* de Nuttah et al.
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
| `data/processed/master_table.parquet` | 118 productos (features + target) |
| `data/processed/X_scaled.npy` | Matriz escalada 118×7 |
| `data/processed/master_labeled.parquet` | + clúster + coordenadas PCA/UMAP |
| `models/transformer.joblib` | `ColumnTransformer` ajustado |
| `models/kmeans.joblib` | Modelo KMeans (k=4) |
| `outputs/figures/*.png` | 7 figuras del pipeline |
| `outputs/tables/*` | Auditoría de fugas, correlaciones, perfiles |
| `reports/report.md` | Informe consolidado |

---

## Solución de problemas

**`Fatal error in launcher: Unable to create process using '...python.exe'`**
al ejecutar `streamlit.exe` o `pip.exe`.

> Causa: el entorno virtual se creó cuando la carpeta tenía otro nombre (los
> `.exe` de un venv incrustan la ruta absoluta a `python.exe` y **no son
> reubicables**). Soluciones:
>
> ```powershell
> # Inmediata: invocar vía el python del venv (sí funciona tras renombrar)
> .\.venv\Scripts\python.exe -m streamlit run src/dashboard.py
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
