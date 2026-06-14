**Análisis Visual de Datos**

> **Proyecto:** Segmentación de productos bajo presión arancelaria (DataCo
> Supply Chain). **Objeto de análisis:** cada **producto** (`Product Card Id`),
> 118 productos obtenidos al agregar 151 951 órdenes limpias (2015–2018)
> integradas con la tasa arancelaria **AHS** por país de destino y año.
> Las cifras y figuras provienen de la ejecución real del pipeline
> (`data/processed/master_labeled.parquet`, `X_scaled.npy`).

**0. Contextualización del proyecto**

¿Cómo se construyó el espacio de características?

Cada producto se representa como un vector con **4 variables numéricas** (volumen
de ventas, arancel AHS medio, tasa de entrega tardía y descuento medio) + **1
categórica** (región de mercado dominante). Tras el *one-hot* de la región, el
espacio tiene **7 dimensiones**. Las órdenes se agregan por `Product Card Id` con
`groupby` (suma de ventas, medias del resto, moda de la región) y luego se
escalan con un `ColumnTransformer` (`src/features.py`).

¿Cómo las transformaciones afectan las distancias?

El modelado usa **distancia euclidiana** (PCA, UMAP, KMeans), por lo que una
variable en escala mayor dominaría la geometría. Las transformaciones igualan el
peso: el `log1p` comprime la cola larga del volumen (de 10 K a 5.7 M USD) y la
estandarización lleva todo a media 0 y σ 1. Así, una diferencia "de 1 unidad"
pesa lo mismo en volumen, arancel, retraso o descuento. El *one-hot* impone una
geometría discreta: dos productos de regiones distintas quedan a distancia fija
√2 en esas dimensiones (esto crea las "islas" visibles en UMAP).

¿Cómo interpretar la reducción de dimensionalidad?

La proyección 2D es una **aproximación**. **PCA** (lineal) conserva la varianza
global pero solo alcanza **53.3 %** acumulada → pierde ~47 % de la información.
**UMAP** (no lineal) preserva vecindades **locales** y separa mejor los grupos,
pero sus distancias **globales** entre islas no son interpretables. Por eso la
posición de un punto se valida siempre con el tooltip y las vistas coordinadas.

¿Cómo validar críticamente la representación obtenida?

Cruzando la proyección con conocimiento de dominio (¿los vecinos comparten región
o perfil arancelario?), comparando pares de puntos cercanos/lejanos contra sus
valores originales, midiendo la calidad de los clústeres (silueta = 0.286,
ARI KMeans–jerárquico = 0.286) y verificando *intrusos*. Las secciones 5 y 6 lo
hacen caso por caso.

1. **Definición del vector de características**

¿Qué atributos incluyeron para representar cada objeto de su proyecto de ciencia de datos?

Tabla modelo que deben completar:

| Variable/atributos | Tipo | Incluída | Justificación |
| --- | --- | --- | --- |
| `Total_Sales_Volume` (suma de ventas) | Numérica | Sí | Escala comercial del producto; condiciona el impacto absoluto del arancel |
| `Avg_Tariff_Rate` (arancel AHS medio) | Numérica | Sí | Presión arancelaria efectiva según los destinos del producto |
| `Late_Delivery_Rate` (tasa de entrega tardía) | Numérica | Sí | Fricción logística; separa productos problemáticos de fluidos |
| `Avg_Discount_Percent` (descuento medio) | Numérica | Sí | Política comercial aplicada al producto |
| `Market_Region_Dominant` (región modal) | Categórica | Sí | Contexto geográfico-comercial (Europe / LATAM / Pacific Asia) |

¿Qué atributos descartaron?, ¿Por qué?

Tabla modelo que deben completar:

| Variable/atributos | Tipo | Incluída | Justificación |
| --- | --- | --- | --- |
| `Product Price` | Numérica | No | **Fuga**: precio de etiqueta, revela el nivel de precio que el segmento debe descubrir |
| `Sales per customer` | Numérica | No | **Fuga**: colineal con el volumen de ventas (duplica la señal) |
| `Order Item Total` | Numérica | No | **Fuga**: combinación lineal de columnas ya consideradas |
| `Order Profit Per Order` | Numérica | No | **Fuga**: componente directo de la variable objetivo |
| `Ganancia_Neta_Arancelaria` | Numérica | No | Es el **target**; usarlo sería fuga total |
| Customer Email/Password/Name, Zipcodes, Product Image | Identificador / PII | No | Sin valor de similitud; alta cardinalidad / ruido |
| `Product Description` | Texto | No | 100 % nula en el dataset |

> La exclusión de las columnas con fuga está **auditada programáticamente**
> (`src/cleaning.py::audit_leakage`) y documentada en
> `outputs/tables/leakage_audit.md`.

1. **¿Qué transformaciones realizaron en los datos?**

¿Qué tipo de transformación se aplicó a cada variable? (diferencias de escalas entre las variables, distribuciones sesgadas, valores extremos variables categóricas, Valores faltantes, etc.)

Tabla modelo que deben completar:

| **Características** | **Tipo** | **Transformación** | **Justificación** |
| --- | --- | --- | --- |
| `Total_Sales_Volume` | Numérica | **Logaritmo (log1p) + Estandarización** | Distribución con cola larga de ~3 órdenes de magnitud; el log reduce la asimetría y la estandarización iguala la escala. Sin log dominaría toda la distancia |
| `Avg_Tariff_Rate` | Numérica | **RobustScaler** (mediana / IQR) | Hay productos con aranceles extremos; el escalado robusto evita que esos *outliers* compriman al resto |
| `Late_Delivery_Rate` | Numérica | **Estandarización** | Proporción [0,1] sin sesgo fuerte; solo requiere igualar escala |
| `Avg_Discount_Percent` | Numérica | **Estandarización** | Proporción acotada y concentrada (~10 %) |
| `Market_Region_Dominant` | Categórica nominal | **One-Hot Encoding** (`handle_unknown="ignore"`) | No hay orden natural entre regiones; códigos 1/2/3 introducirían jerarquías inexistentes |
| Valores faltantes (órdenes sin arancel) | — | **Eliminación justificada** | 15.8 % de órdenes sin AHS (EE. UU. ausente de WITS); el target es incalculable para ellas |

1. **Aplicación de reducción de dimensionalidad**

Proyectar el vector de características en un espacio de 2D (Dimensiones)

Ejemplo de Técnicas utilizadas:

* PCA : Conserva máxima varianza, fácil interpretación, modelo lineal. No captura relaciones no lineales.
* t-SNE: limitaciones: distancias globales pueden ser engañosas, sensible a parámetros.
* UMAP: preserva estructura global y local, más rápido que t-SNE. La limitación es que requiere ajuste de parámetros,
* MDS: Preserva distancias originales. Limitaciones es costoso computacionalmente.

¿Qué técnicas utilizaron?, cuáles fueron los valores que utilizaron para los parámetros de entrada.

Se aplicaron **PCA** (base lineal) y **UMAP** (proyección no lineal principal)
sobre la matriz escalada de 118×7, con `scikit-learn` y `umap-learn`:

* **PCA** — `n_components = 2`, `random_state = 42`.
  * Varianza explicada **PC1 = 28.4 %**, **PC2 = 25.0 %**, **acumulada = 53.3 %**.
  * La varianza acumulada (53.3 %) apenas supera el 50 %: la representación 2D
    **pierde ~47 %** de la información del espacio original → no debe leerse como
    verdad absoluta de distancias.
* **UMAP** — `n_components = 2`, `n_neighbors = 15`, `min_dist = 0.1` (valores por
  defecto), `random_state = 42` (reproducible).

> Se eligió UMAP frente a t-SNE/MDS porque preserva mejor la estructura global que
> t-SNE con menor costo que MDS, y porque la correlación lineal arancel↔ganancia
> es débil (r = −0.16, r² = 2.6 %): la estructura relevante es **no lineal**.

**Proyección PCA (lineal, 53.3 % var.):**

![Proyección PCA por clúster](outputs/figures/proyeccion_pca.png)

**Proyección UMAP (no lineal):**

![Proyección UMAP por clúster](outputs/figures/proyeccion_umap.png)

1. **Diseño de visualizaciones interactivas**

Mostrar y explicar que se hace en cada vista de la interfaz de visualización.

La interfaz interactiva (dashboards Streamlit + Plotly: `app.py` a nivel producto
y `src/dashboard.py` de 4 cuadrantes a nivel categoría) se organiza así:

* + **Vista principal — Scatterplot 2D** de la proyección (toggle **PCA/UMAP**).
    Cada punto es un producto; su posición refleja la similitud de su perfil
    logístico-arancelario.
    - Color por **clúster** (segmento) o por **riesgo logístico** (gradiente).
    - Tamaño ∝ log(volumen de ventas) para evitar el solapamiento.
    - Leyenda clara del significado del color; el título indica el método y sus
      parámetros.
  + **Interacciones:** Zoom, Pan, Tooltip (perfil del producto), Selección/Lazo,
    Brush, Filtrado por mercado/segmento/categoría.
  + **Vistas coordinadas** (seleccionar en una marca los datos en las demás):
    Scatterplot ↔ histogramas (ganancia base, días de envío) ↔ heatmap de perfil
    de clúster ↔ tabla/simulador arancelario.

**Heatmap de perfil de clústeres (vista coordinada):**

![Heatmap de clústeres](outputs/figures/cluster_heatmap.png)

Qué tarea analítica soporta cada vista

Tabla modelo que deben completar:

| Vista | Objetivo |
| --- | --- |
| Scatterplot 2D (PCA/UMAP) | Explorar similitudes entre productos y localizar segmentos |
| Histograma | Analizar la distribución (ganancia base, días de envío) de la selección vs. su clúster |
| Heatmap de perfil de clúster | Comparar las medias de cada feature entre segmentos |
| Coordenadas paralelas | Analizar el perfil multivariado de un grupo y detectar intrusos |
| Simulador arancelario (barras) | Diagnóstico de negocio: qué productos/grupos pierden rentabilidad bajo el arancel |

1. **Análisis de proyectar los datos en 2D: Validación de hallazgos**

Realizar los siguientes casos, redactar espacios subtítulos con espacios en blanco para las capturas de las visualizaciones de la interfaz que ayuden a explicar el comportamiento de los puntos con otras vistas (visualizaciones).

> Referencia: distancia **2D** = coordenadas UMAP; distancia **7D** = espacio
> escalado completo. Mediana de la distancia al vecino más cercano en 7D = **0.458**.

**Caso 1: Seleccionar dos puntos cercanos**

Procedimiento paso a paso:

1. En el scatterplot 2D de la proyección, identificar dos puntos que se encuentren muy próximos entre sí.
2. Usar el tooltip o la selección para obtener los identificadores de ambos puntos.
3. Consultar los valores originales (antes de la transformación) de ambos puntos para todas las variables.
4. Calcular la distancia euclidiana entre ambos en el espacio de características transformado.
5. Identificar qué variables tienen valores similares (y cuáles difieren).
6. Analizar esos puntos con las otras vistas (visualizaciones) para explicar ese comportamiento.

_Subtítulo — captura del scatterplot con los dos puntos cercanos señalados:_

![Caso 1 — dos productos cercanos](outputs/figures/caso1_cercanos.png)

Explicar:

¿Por qué son similares, porqué los dos puntos aparecen cercanos?

Los productos **A = Children's heaters** y **B = Industrial consumer electronics**
aparecen casi superpuestos (distancia 2D = 0.013) porque comparten el **mismo
mercado dominante (Europe**, *one-hot* idéntico → contribución 0 a la distancia),
un **arancel casi igual** (3.82 % vs 3.74 %, los más altos del catálogo) y el
mismo perfil de descuento. El PCA/UMAP, al maximizar la varianza de los ejes
continuos, los coloca prácticamente encima.

¿Qué variables los hacen cercanos?, qué variables explican la similitud o proximidad.

Región (Europe), arancel y descuento. Solo difieren levemente en volumen y en
tasa de retraso, por lo que la distancia real (7D) es pequeña: **0.63**. Detalle
crítico: pertenecen a **clústeres distintos (C0 y C3)** — la frontera de KMeans
pasa entre ellos, confirmando que las etiquetas son arquetipos con bordes difusos.

Presentar evidencia visual: Dejar espacio para la captura del scatterplot con los dos puntos señalados; capturas de las vistas coordinadas mostrando ambos puntos (histograma, coordenadas paralelas, etc.)

_Subtítulo — captura de vista coordinada (heatmap / coordenadas paralelas con ambos productos):_ ver `outputs/figures/cluster_heatmap.png` (C0 y C3).

Presentar evidencia numérica: Tabla comparativa de valores originales y transformados, distancia euclidiana calculada, diferencia porcentual por variable.

Tabla modelo que deben completar:

| **Variable** | **Punto A (Children's heaters)** | **Punto B (Industrial cons. elec.)** | **Diferencia** |
| --- | --- | --- | --- |
| Volumen ventas (original) | 232 829 | 108 991 | 123 838 |
| Volumen ventas (log+std) | 1.320 | 0.836 | 0.484 |
| Arancel AHS (original) | 3.82 % | 3.74 % | 0.08 |
| Arancel (RobustScaler) | 1.267 | 1.182 | 0.085 |
| Tasa de retraso (original) | 53.4 % | 55.2 % | 1.8 pp |
| Tasa de retraso (estand.) | −0.402 | −0.008 | 0.394 |
| Descuento (original) | 10.15 % | 10.17 % | 0.02 pp |
| Región Europe (one-hot) | 1 | 1 | 0 |

Distancia euclidiana en el espacio transformado: **0.63** (2D UMAP: 0.013).

Conclusión modelo: "Los puntos A y B aparecen cercanos porque comparten valores similares en las variables que más pesan en la proyección: región (Europe), arancel (~3.8 %) y descuento. La distancia euclidiana en el espacio transformado es de **0.63**, lo que confirma su alta similitud."

**Caso 2: Seleccionar dos puntos lejanos:**

Procedimiento paso a paso:

* Identificar dos puntos que se encuentren en extremos opuestos del scatterplot.
* Obtener sus valores originales y transformados.
* Calcular la distancia euclidiana entre ambos.
* Identificar qué variables contribuyen más a la separación.

_Subtítulo — captura del scatterplot con los dos puntos lejanos en extremos opuestos:_

![Caso 2 — dos productos lejanos](outputs/figures/caso2_lejanos.png)

Explicar:

¿Por qué están separados?

Los productos **A = Nike Men's Kobe IX Elite** y **B = Pelican Sunstream 100
Kayak** están en extremos opuestos (distancia 2D = 14.76). Ambos son **LATAM**
(mismo *one-hot*), así que la geografía no los separa: la diferencia la marca el
**volumen de ventas**, 12 599 USD vs **2 590 671 USD** (205×).

¿Qué variables contribuyen a esa separación?

Descomponiendo la distancia 7D (3.63), el **volumen de ventas aporta el 87 %**
(contribución 11.51 de un total de ~13.2), seguido de la tasa de retraso (11 %).
El arancel, el descuento y la región casi no contribuyen. Es la prueba de que la
dimensión "escala comercial" estructura el mapa.

Presentar evidencia visual.

_(Ver scatterplot arriba; en coordenadas paralelas el Kayak se dispara en el eje de volumen.)_

Presentar evidencia numérica.

| **Variable** | **Punto A (Nike Kobe IX)** | **Punto B (Pelican Kayak)** | **Diferencia** | **Contrib. 7D (dif²)** |
| --- | --- | --- | --- | --- |
| Volumen ventas (original) | 12 599 | 2 590 671 | 2 578 072 | **11.51 (87 %)** |
| Tasa de retraso (original) | 49.2 % | 54.8 % | 5.6 pp | 1.41 (11 %) |
| Arancel AHS (original) | 2.63 % | 2.26 % | 0.37 | 0.16 |
| Descuento (original) | 10.44 % | 10.16 % | 0.28 pp | 0.13 |
| Región (one-hot) | LATAM | LATAM | 0 | 0.00 |

Distancia euclidiana en el espacio transformado: **3.63** (2D UMAP: 14.76).
Variable que más contribuye a la separación: **`Total_Sales_Volume`**.

**Caso 3: Seleccionar un punto atípico (anomalías). Identifique puntos aislados.**

Procedimiento paso a paso:

* Identificar un punto visualmente aislado en el scatterplot 2D.
* Obtener sus valores originales.
* Analizar la causa de su aislamiento determinando en cuál de las siguientes categorías cae:

_Subtítulo — captura del scatterplot con el punto atípico señalado (extremo izquierdo del PCA):_

![Caso 3 — producto atípico](outputs/figures/caso3_outlier.png)

País/producto atípico identificado: **SOLE E25 Elliptical** (C3, Europe). Su
distancia al vecino más cercano en 7D es **4.357**, **9.5× la mediana** (0.458).

Ejemplo de análisis

Tabla modelo que deben completar:

| **Categoría** | **Descripción** | **Acción recomendada** |
| --- | --- | --- |
| **Error de calidad** | Valor imposible o inconsistente (e.g., edad = -5, ingreso = 999999999) | Corregir o eliminar el dato |
| **Dato válido pero extremo** | Valor real pero inusual (e.g., un CEO con ingreso de $10M en un dataset de empleados) | Conservar; considerar RobustScaler |
| **Caso excepcional** | Observación legítima de un evento raro (e.g., un terremoto de magnitud 9) | Conservar y documentar |
| **Transformación incorrecta** | La transformación aplicada amplificó artificialmente la diferencia (e.g., one-hot encoding generó un vector muy diferente) | Reconsiderar la transformación |

Explicar: si es un error de calidad de los datos, si es un dato válido, si es un dato que corresponde a un caso excepcional, o se debe a una transformación incorrecta?

Diagnóstico: **dato válido pero extremo**. Sus valores son posibles (no hay error
de calidad): tiene la **peor tasa de retraso** del catálogo (70 %, z = +3.14) y el
**menor descuento** (5.9 %, z = −5.32). La causa raíz es que el producto se
sustenta en **muy pocas órdenes** (~10), así que sus promedios son inestables y
caen lejos del patrón; es además uno de los 6 productos con **ganancia neta
negativa** (−557 USD). **Acción:** conservar y documentar; como mejora, imponer un
umbral mínimo de órdenes por producto o winsorizar el descuento (el arancel ya usa
RobustScaler por esta razón).

Presentar evidencia visual.

| Variable | Valor original | z-score | vs. resto |
| --- | --- | --- | --- |
| Tasa de retraso | 70.0 % | **+3.14** | media ≈ 55 % |
| Descuento | 5.9 % | **−5.32** | media ≈ 10.2 % |
| Arancel AHS | 3.88 % | +1.33 | alto |
| Volumen ventas | 10 000 | −0.69 | bajo |

**Caso 4: Seleccionar un conjunto de puntos cercanos, que armen un grupo (cluster)**

Procedimiento paso a paso:

* + Identificar un grupo visible de puntos cercanos en el scatterplot.
  + Seleccionar el grupo completo usando brush.
  + Examinar las vistas coordinadas para descubrir qué tienen en común.
  + Verificar si existen puntos dentro del grupo que no deberían estar.

Explicar:

Evidencia visual:Captura del scatterplot con el grupo seleccionado (brush).

![Caso 4 — clúster seleccionado (brush)](outputs/figures/caso4_cluster.png)

Capturas de las vistas coordinadas: por ejemplo histograma mostrando la distribución del grupo, coordenadas paralelas mostrando el perfil del grupo, etc.

![Caso 4 — coordenadas paralelas del clúster](outputs/figures/caso4_parallel.png)

Descripción del patrón encontrado. ¿Qué patrones observan?

El grupo seleccionado es el **clúster C1: "Rentables de arancel bajo"** — **54
productos** repartidos entre **LATAM (31)** y **Pacific Asia (23)**, con el
**arancel más bajo** del catálogo (media 2.27 %), volumen bajo-medio (mediana
~31 700 USD) y el mejor margen. En coordenadas paralelas su línea es nítida: bajo
en arancel, medio en retraso y volumen. Hallazgo de dominio: **dos mercados
distintos operan con la misma lógica arancelaria-comercial**.

Análisis de puntos "intrusos" (puntos que están dentro del grupo pero cuyas características reales difieren del patrón). ¿Existen puntos cercanos que no deberían estarlo?

Con un voto de 5 vecinos en 2D hay **6 intrusos en 118 productos (5.1 %)** —
puntos cuya etiqueta KMeans difiere de la isla que habitan. Ejemplos: **Garmin
Forerunner 910XT** (C2, arancel 3.90 % pero retraso bajo → cae en vecindad C3),
**Nike Kobe IX**, **Baby sweater** y **CDs of rock** (C2 que aparecen junto a C1
por su bajo volumen). **Patrón:** son productos **de frontera** — el *one-hot* de
región controla la geografía de UMAP mientras KMeans pondera las 7 dimensiones;
cuando ambas señales discrepan, surge un intruso. Con solo 5.1 % de discrepancia,
la representación es razonablemente consistente.

1. **Validación de las técnicas de reducción de dimensionalidad**

Para la visualización de la proyección 2D (técnicas de reducción de dimensionalidad), ¿los grupos encontrados tienen sentido?

Sí. Coloreando por región y cruzando con el heatmap de perfiles, los 4 clústeres
son interpretables: **C0** locomotoras de volumen (ventas ~2 M, Europe), **C1**
arancel bajo (LATAM + Pacific Asia), **C2** margen comprimido (Europe), **C3**
arancel y retraso máximos = **fuga de margen** (erosión 32.5 %). La validación
jerárquica (Ward) coincide en el segmento de mega-volumen (ARI = 0.286).

¿Existen agrupaciones inesperadas?

Sí, y revela un patrón real: **C1 vive partido en dos islas UMAP lejanas** (LATAM
y Pacific Asia). El *one-hot* separa ambos mercados con distancia fija √2, así que
UMAP no puede unirlos; pero KMeans los agrupa porque comparten el mismo perfil
económico (arancel bajo, margen alto). No es un artefacto: dos mercados distintos
con la misma lógica comercial.

¿Existen puntos muy cercanos que en realidad son diferentes?

Sí — limitación documentada. El par del **Caso 1** (Children's heaters /
Industrial consumer electronics) está casi superpuesto en 2D (0.013) pero
pertenece a clústeres distintos (C0/C3): el 89 % de su distancia real venía de
diferencias que la proyección comprimió. **Conclusión:** verificar siempre el
tooltip/valores originales antes de afirmar que dos vecinos son gemelos.

¿Existen puntos muy lejanos que deberían parecerse?

Sí, por la naturaleza de **UMAP**, que **no preserva distancias globales**.
Productos del mismo clúster (p. ej. C1) pueden quedar en islas separadas (LATAM vs
Pacific Asia) pese a tener perfiles económicos casi idénticos: su distancia 2D es
enorme pero su distancia 7D es pequeña. Esto se debe a (a) la variable de región
con su geometría discreta y (c) la limitación inherente de UMAP. **Mejora
propuesta:** ponderar las dummies de región (÷√2) o usar distancia de Gower para
que la geografía estructure menos las islas — o leer las distancias UMAP solo
**dentro** de cada vecindad, nunca entre islas.
