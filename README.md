# DataCo Supply Chain Analytics

---
## <img src="https://api.iconify.design/octicon/file-code-16.svg?color=%2338bdf8" width="28" style="vertical-align: text-bottom; margin-right: 4px;"> Origen de los CSV

```bash
https://data.mendeley.com/datasets/8gx2fvg2k6/5
```

| CSV | Descripción del CSV |
| :--- | :--- |
| `DataCoSupplyChainDataset.csv` | Recolección de datos de la cadena de suministro. |
| `DescriptionDataCoSupplyChain.csv` | Descripción de las columnas del CSV `DataCoSupplyChainDataset.csv` en inglés. |
| `tokenized_access_logs.csv` | Contiene los registros de acceso web (logs de tráfico) de la tienda en línea. |

## <img src="https://api.iconify.design/octicon/shield-check-16.svg?color=%2338bdf8" width="28" style="vertical-align: text-bottom; margin-right: 8px;"> Tratamiento de Datos Corruptos

Para garantizar la integridad y correcta visualización de la información, el sistema implementa mecanismos de saneamiento en diferentes capas de la aplicación para lidiar con el dataset fuente.

**1. Problema de Origen y Estrategia de Carga (Encoding)**
El dataset original (`DataCoSupplyChainDataset.csv`) proviene de una recolección heterogénea donde el texto fue guardado con codificaciones mixtas (posiblemente combinaciones de ISO-8859-1 o Windows-1252). Si intentamos leer este archivo con la codificación estándar `utf-8`, la aplicación sufre un error fatal (crash) al toparse con bytes no reconocidos, generando símbolos de interrogación negros o deteniendo la ejecución. Para superar esta primera barrera, forzamos a la librería Pandas a leer el archivo utilizando el motor `latin1`. Esto le permite interpretar los bytes crudos de manera permisiva sin arrojar excepciones de decodificación.

```python
# start_line: 4
def load_dataset(filepath: str) -> pd.DataFrame:
    """
    Carga el dataset de Supply Chain desde un archivo CSV.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"No se encontró el archivo: {filepath}")
    
    # Se usa 'latin1' o un engine adaptado porque el dataset suele tener caracteres especiales
    df = pd.read_csv(filepath, encoding='latin1')
    return df
```
> <img src="https://api.iconify.design/octicon/file-code-16.svg?color=%2338bdf8" width="16" style="vertical-align: text-bottom; margin-right: 4px;"> **Fuente:** `03-APP/shared/utils/data_loader.py`

**2. Saneamiento Unificado y Generación Asíncrona (Dataset Limpio)**
Inicialmente, la aplicación utilizaba Expresiones Regulares (Regex) para limpiar las palabras corruptas "al vuelo" cada vez que el usuario solicitaba datos de la tabla. Sin embargo, procesar cadenas de texto dinámicamente en un dataset de casi 100MB y más de 180,000 registros generaba un uso excesivo y repetitivo de CPU en el servidor backend.

Para optimizar drásticamente el rendimiento, se transicionó a una **arquitectura de pre-procesamiento**. La aplicación ahora está dotada de una tarea en segundo plano (*Background Task* de FastAPI) que funciona como guardián. Si el archivo purificado `_Clean.csv` no existe, la API notifica a la interfaz web para que espere de forma amigable (haciendo *polling* cada 3 segundos) mientras el backend lee el archivo original defectuoso en `latin1`, recorta espacios sobrantes en las columnas, normaliza los textos y exporta un nuevo dataset de forma nativa en `utf-8`. Gracias a este enfoque, el coste de procesamiento se paga "una sola vez" y el dashboard carga la información de manera instantánea en lecturas posteriores.

```python
# start_line: 23
def generate_clean_dataset():
    global _is_generating
    _is_generating = True
    try:
        source_path = os.path.join(BASE_DIR, "01-DATASET", "DataCoSupplyChainDataset.csv")
        if not os.path.exists(source_path):
            print(f"Error: No se encontró el dataset original en {source_path}")
            return
            
        print("Iniciando generación del dataset limpio...")
        df = pd.read_csv(source_path, encoding='latin1')
        df.columns = [col.strip() for col in df.columns]
        df.to_csv(DATASET_PATH, index=False, encoding='utf-8')
        print("Generación completada con éxito.")
    except Exception as e:
        print(f"Error al generar el dataset limpio: {e}")
    finally:
        _is_generating = False
```
> <img src="https://api.iconify.design/octicon/file-code-16.svg?color=%2338bdf8" width="16" style="vertical-align: text-bottom; margin-right: 4px;"> **Fuente:** `03-APP/core/database.py`

**Comparativa Visual del Saneamiento**

| Estado | Ejemplo de Texto | Diagnóstico / Acción |
| :--- | :--- | :--- |
| <img src="https://api.iconify.design/octicon/x-circle-16.svg?color=%23ef4444" width="16" style="vertical-align: text-bottom;"> **Antes (Corrupto)** | `Bogot`, `Mxico`, `Espaa` | Caracteres mutilados por codificación inconsistente en el CSV de origen. |
| <img src="https://api.iconify.design/octicon/check-circle-16.svg?color=%2322c55e" width="16" style="vertical-align: text-bottom;"> **Ahora (Saneado)** | `Bogotá`, `México`, `España` | Limpieza ejecutada en origen; la App consume directamente el dataset optimizado `_Clean.csv` para máximo rendimiento. |
---

## <img src="https://api.iconify.design/octicon/goal-16.svg?color=%2338bdf8" width="28" style="vertical-align: text-bottom; margin-right: 8px;"> Objetivos del Proyecto y Resolución

A lo largo del desarrollo de este proyecto, hemos completado exitosamente el siguiente checklist de capacidades analíticas principales:

- [x] **Filtrar órdenes por nivel de severidad de riesgo.**
  *¿Cómo lo resolvimos?* Implementamos una lógica de negocio robusta dentro de `shared/utils/data_loader.py`. Esta función evalúa cada orden en base a posibles fraudes (`SUSPECTED_FRAUD`) y el riesgo de retraso logístico (`Late_delivery_risk`), asignándoles una nueva columna de severidad ("CRÍTICO", "ALTO", o "BAJO") para su priorización inmediata.
  ```python
  # start_line: 30
  def calculate_risk_severity(df: pd.DataFrame) -> pd.DataFrame:
      """
      Calcula el nivel de severidad de riesgo para cada orden.
      Severidad:
      - CRÍTICO: Fraude sospechoso.
      - ALTO: Riesgo de entrega tardía = 1.
      - BAJO: Entregas a tiempo o anticipadas sin fraude.
      """
      def categorize_risk(row):
          if row.get('Order Status') == 'SUSPECTED_FRAUD':
              return 'CRÍTICO'
          elif row.get('Late_delivery_risk') == 1:
              return 'ALTO'
          else:
              return 'BAJO'
              
      df['Risk_Severity'] = df.apply(categorize_risk, axis=1)
      return df
  ```
  > <img src="https://api.iconify.design/octicon/file-code-16.svg?color=%2338bdf8" width="16" style="vertical-align: text-bottom; margin-right: 4px;"> **Fuente:** `03-APP/shared/utils/data_loader.py`

- [x] **Identificar despachos de alto beneficio.**
  *¿Cómo lo resolvimos?* A través de análisis en Pandas, desarrollamos un algoritmo de agrupamiento y totalización de `Benefit per order` por categoría de producto. Esto extrae cuáles son verdaderamente los motores económicos de las órdenes, permitiendo centralizar esfuerzos logísticos en lo que brinda más rentabilidad real.
  ```python
  # start_line: 100
  cat_benefit = df.groupby('Category Name')['Benefit per order'].sum().reset_index()
  cat_benefit = cat_benefit.sort_values(by='Benefit per order', ascending=False)
  
  top10 = cat_benefit.head(10)
  others_sum = cat_benefit.iloc[10:]['Benefit per order'].sum()
  
  if others_sum > 0:
      others_df = pd.DataFrame([{'Category Name': '(Otros)', 'Benefit per order': others_sum}])
      cat_benefit_plot = pd.concat([top10, others_df], ignore_index=True)
  ```
  Se implementó una arquitectura web completa orientada a dominio (App-Features) con **FastAPI**. Para el análisis relacional, migramos de gráficos a **Diagrama de Burbujas** interactivo, donde el tamaño dicta la magnitud del beneficio, e inteligentemente aglutina el ruido estadístico de productos secundarios bajo una macro-categoría denominada "(Otros)".
  > <img src="https://api.iconify.design/octicon/file-code-16.svg?color=%2338bdf8" width="16" style="vertical-align: text-bottom; margin-right: 4px;"> **Fuente:** `03-APP/features/dashboard/vis_eda.py`

- [x] **Plotear las órdenes en un mapa interactivo.**
  *¿Cómo lo resolvimos?* Implementamos dos visualizaciones complementarias: un **scatter map** (`px.scatter_mapbox`) que plotea la ubicación registrada de los **clientes** usando `Latitude`/`Longitude`, y un **choropleth mundial** (`px.choropleth`) que muestra los **destinos de pedido** por país (`Order Country`). Esto permite comparar dónde están los clientes (EE.UU./Puerto Rico) vs. a dónde van las órdenes (147 países). Cada punto incluye `Order Id` para trazabilidad directa con la tabla original.
  ```python
  # start_line: 21
  fig = px.scatter_mapbox(
      df_sample, 
      lat="Latitude", 
      lon="Longitude", 
      color=color_col,
      hover_name="Customer City",
      hover_data=["Order Id", "Customer Country", "Order City", "Order Country", "Benefit per order", "Order Status"],
      color_discrete_map={
          "CRÍTICO": "#ef4444",
          "ALTO": "#f59e0b",
          "BAJO": "#38bdf8"
      },
      zoom=2,
      title="Ubicación Geográfica de los Clientes<br><sup>Cada punto representa la dirección registrada del cliente. Color = Nivel de Riesgo de la orden.</sup>",
      labels={color_col: "Nivel de Riesgo"}
  )
  ```
  > <img src="https://api.iconify.design/octicon/file-code-16.svg?color=%2338bdf8" width="16" style="vertical-align: text-bottom; margin-right: 4px;"> **Fuente:** `03-APP/features/dashboard/vis_maps.py`

- [x] **Analizar los atributos de las diferentes órdenes.**
  El riesgo de entrega tardía (Late_delivery_risk) y ()no es una propiedad intrínseca de la ubicación geográfica del cliente (Latitude, Longitude), sino que es una variable dependiente de factores operativos dinámicos, por lo que la estabilidad espacial no garantiza la estabilidad del nivel de riesgo entre pedidos sucesivos.

![Mapa de Ubicación de Clientes](04-IMAGES/muestra_uno.jpeg)
*Figura 1: Riesgo Crítico*

![Mapa de Ubicación de Clientes](04-IMAGES/muestra_dos.jpeg)
*Figura 2: Riesgo Alto*

![Mapa de Ubicación de Clientes](04-IMAGES/muestra_tres.jpeg)
*Figura 3: Riesgo Bajo*

---

## <img src="https://api.iconify.design/octicon/project-16.svg?color=%2338bdf8" width="28" style="vertical-align: text-bottom; margin-right: 8px;"> Validación de Hipótesis Diagnósticas y Modelos Operativos

Para comprobar empíricamente qué factores sistémicos originan y elevan los riesgos logísticos y de fraude, hemos evolucionado de enfoques de clustering abstracto a modelos de diagnóstico altamente especializados. Evaluamos tres hipótesis de negocio comprobables visualmente:

1. **Hipótesis del Cuello de Botella Operativo (Pairplot):** El riesgo de envío crítico no se debe a un solo factor lineal, sino a la conjunción de umbrales específicos: cuando la holgura del tiempo de envío choca contra volúmenes atípicos, el sistema colapsa y genera riesgo crítico.
2. **Hipótesis de Firmas Operativas de Riesgo (Sunburst):** Los defraudadores (Riesgo Crítico) y los fallos logísticos (Riesgo Alto) poseen "Triángulos de Comportamiento" únicos. Al analizar conjuntamente el Método de Pago, Modo de Envío y Categoría de Producto, podemos extraer el modus operandi criminal, diferenciándolo geométricamente de un pedido saludable.
3. **Hipótesis Geo-Operativa (Cartografía):** Las vulnerabilidades detectadas desarrollan firmas endémicas basadas en la geografía. Un mismo nivel de riesgo (Fraude) no se ejecuta de la misma manera en Europa que en LATAM; la correlación espacial revela que las reglas de prevención deben ser regionalizadas.

Con el pipeline de Análisis Visual de Datos usando **Plotly**, el sistema inyecta diagramas interactivos como: Pairplots con *jittering* y *cornering*, Sunbursts de control de profundidad dinámica (Maxdepth) limitados condicionalmente, y Cartografías Choropleth facetadas. Este arsenal brinda soporte analítico a la dirección logística para focalizar esfuerzos y configurar **Reglas de Negocio Automatizadas**.

### 1. Matriz de Dispersión Multivariada (Pairplot)

El Pairplot sirve como el diagnóstico de primera línea. A diferencia de otros modelos estadísticos abstractos, la Matriz de Dispersión grafica de manera cruda y frontal todas las interacciones posibles entre los parámetros logísticos más críticos, coloreando por el nivel de riesgo (`Risk_Severity`).

A continuación, la disección lógica y matemática de su implementación:

```python
# 1. Aislamiento y Traducción de Variables
cols = ['Days for shipping (real)', 'Days for shipment (scheduled)', 'Benefit per order', 'Order Item Quantity']
df_plot = df[cols + ['Risk_Severity']].copy()

# Se imputan celdas vacías con la mediana para proteger el análisis de distorsiones
for c in cols:
    df_plot[c] = pd.to_numeric(df_plot[c], errors='coerce').fillna(df_plot[c].median())
```
**Prueba de Aislamiento:** Al cruzar variables temporales ("Días") contra volumétricas ("Unidades/Beneficio"), diagnosticamos el embotellamiento del sistema en una matriz combinatoria. Renombramos las columnas internamente para que los ejes del gráfico sean amigables al usuario final.

```python
# 2. Jittering (Ruido Visual) y Filtrado de Outliers
import numpy as np
np.random.seed(42)
df_plot["Unidades"] = df_plot["Unidades"] + np.random.uniform(-0.35, 0.35, len(df_plot))
df_plot["Días Reales"] = df_plot["Días Reales"] + np.random.uniform(-0.35, 0.35, len(df_plot))

# Recorte de colas extremas
p1, p99 = df_plot["Beneficio ($)"].quantile(0.01), df_plot["Beneficio ($)"].quantile(0.99)
df_plot = df_plot[(df_plot["Beneficio ($)"] >= p1) & (df_plot["Beneficio ($)"] <= p99)]
```
**Validez Matemática y Visual:** Como las unidades y los días son números enteros rígidos, miles de órdenes idénticas se dibujarían exactamente unas sobre otras (overplotting). Al inyectar *Jitter* (ruido decimal uniforme) expandimos los puntos ocultos, revelando la verdadera densidad sin alterar estadísticas. A su vez, filtrar el 1% de beneficios atípicos en ambas colas protege la escala del gráfico de deformaciones extremas.

```python
# 3. Renderizado Corner (Lower Triangle)
fig = px.scatter_matrix(df_plot, dimensions=new_cols, color="Risk_Severity", ...)

# Refinamiento estructural eliminando ruido y espejos
fig.update_traces(
    diagonal_visible=False, 
    showupperhalf=False,
    marker=dict(size=4, opacity=0.4, line=dict(width=0))
)
```
**Conclusión y Validez:**
Configurando la gráfica en modo "Corner" (eliminando el espejo superior y la diagonal nula), se reduce la sobrecarga visual a la mitad. El Pairplot valida empíricamente las fricciones: permite a la dirección diagnosticar de un solo vistazo si los pedidos en riesgo "CRÍTICO" (rojos) incrementan linealmente o si el sistema colapsa en umbrales específicos de volumen de *Unidades*. Esta matriz actúa como diagnóstico frontal antes de alimentar modelos abstractos como PCA o K-Means.

> <img src="https://api.iconify.design/octicon/file-code-16.svg?color=%2338bdf8" width="16" style="vertical-align: text-bottom; margin-right: 4px;"> **Fuente:** `03-APP/features/dashboard/vis_multivariate.py`



### 2. Triángulos de Comportamiento por Nivel de Riesgo (Sunburst)

Para reemplazar modelos no supervisados abstractos con inteligencia de negocios procesable, desarrollamos la **Hipótesis de Firmas Operativas de Riesgo**. 
Los riesgos logísticos extremos (fraudes y atrasos crónicos) poseen comportamientos únicos que difieren diametralmente de los pedidos entregados a tiempo. A través de **Tres Gráficos Sunburst Independientes (Rojo, Naranja y Azul)**, mostramos la composición volumétrica exacta de cada nivel de riesgo a través de su "Triángulo Operativo":

1. **Riesgo Operativo (El Núcleo):** El punto de inicio de cada radar (CRÍTICO=Fraude, ALTO=Retraso, BAJO=A tiempo).
2. **Type (Método de Pago):** Observando el primer anillo externo, diagnosticamos si un canal transaccional (ej. Transferencias vs Débito) es el predilecto por los estafadores.
3. **Shipping Mode (Modo de Envío):** Al observar el segundo anillo, evaluamos la presión temporal exigida al almacén. En el nodo rojo (Fraude), frecuentemente se observa una sobredemanda letal de envíos urgentes.
4. **Category Name (El Botín):** En el anillo exterior observamos el objetivo físico. Identificamos qué botín buscan (electrónica de alta liquidez) o qué producto estanca las aduanas. 

**Conclusión y Aplicación:** 
Al colocar estos tres radares uno al lado del otro, el sistema hace que la diferencia estructural del modus operandi anómalo sea geométricamente evidente comparado con las ventas normales. Esto permite a la gerencia configurar *Reglas de Negocio* preventivas que intercepten los "Triángulos" de fraude sin afectar los "Triángulos" saludables.

> <img src="https://api.iconify.design/octicon/file-code-16.svg?color=%2338bdf8" width="16" style="vertical-align: text-bottom; margin-right: 4px;"> **Fuente:** `03-APP/features/dashboard/vis_multivariate.py`

### 3. Cartografía de Arquetipos de Riesgo (Choropleth Subplots)

Para escalar el conocimiento extraído de los Triángulos de Comportamiento hacia la logística internacional, desarrollamos la **Hipótesis Geo-Operativa**: *"Las vulnerabilidades (fraudes y retrasos) desarrollan firmas operativas endémicas basadas en la región geográfica del cliente final"*.
A través de un **Mapa Mundial dividido en 3 sub-lienzos** (Rojo, Naranja y Azul), correlacionamos el volumen de riesgo y el Modus Operandi con el país receptor:

1. **Intensidad de Color (Choropleth):** Cada lienzo utiliza una escala de color continua e independiente para revelar qué países son los focos absolutos de recepción de fraudes o retrasos masivos.
2. **Modus Operandi Local (Tooltip Enriquecido):** Al pasar el cursor sobre un país afectado, el mapa proyecta el "Triángulo de Comportamiento" exacto calculado para esa latitud específica (La moda del Pago, Envío y Producto).

**Conclusión y Aplicación:** 
Este mapa permite a la gerencia hiper-segmentar sus Reglas de Negocio. En lugar de bloquear un método de pago a nivel global, el sistema revela si ese patrón de ataque es exclusivo de una región específica (ej. Fraude concentrado en Europa usando Transferencia para artículos Deportivos). Esto maximiza la prevención de riesgos mientras protege las ventas en regiones saludables (minimizando los falsos positivos).

> <img src="https://api.iconify.design/octicon/file-code-16.svg?color=%2338bdf8" width="16" style="vertical-align: text-bottom; margin-right: 4px;"> **Fuente:** `03-APP/features/dashboard/vis_maps.py`

---

## <img src="https://api.iconify.design/octicon/book-16.svg?color=%2338bdf8" width="28" style="vertical-align: text-bottom; margin-right: 8px;"> Diccionario de Datos del Dataset (Atributos)

Para un correcto abordaje de Inteligencia de Negocios, aquí se explica en español cada atributo del `DataCoSupplyChainDataset_Clean.csv`:

- **Type**: Tipo de transacción o forma de pago realizada (Ej: Débito, Transferencia, Efectivo).
- **Days for shipping (real)**: Cantidad de días reales que tomó el envío.
- **Days for shipment (scheduled)**: Cantidad de días programados originalmente para la entrega.
- **<span style="color:cyan">Benefit per order</span>**: Beneficio o ganancia neta obtenida por orden.
- **Sales per customer**: Ventas totales por cliente (ingresos brutos).
- **Delivery Status**: Estado logístico de la orden (Envío anticipado, Entrega tardía, Cancelado, A tiempo).
- **<span style="color:red">Late_delivery_risk</span>**: Bandera (0 / 1) que indica si la orden se considera en riesgo de retraso.
- **<span style="color:cyan">Category Id / Category Name</span>**: Identificador numérico y Descripción de la categoría a la que pertenece el producto.
- **<span style="color:green">Customer City / Country / State / Street / Zipcode</span>**: Datos demográficos y de localización del cliente comprador.
- **Customer Email / Fname / Lname / Id**: Correo, Nombres, Apellidos e Identificador único del cliente.
- **Customer Segment**: Clasificación de negocio del cliente (Consumidor final, Corporativo, u Oficina en casa).
- **Department Id / Name**: Identificador y Nombre del departamento comercial de la tienda origen que tramitó la compra.
- **<span style="color:green">Latitude / Longitude</span>**: Coordenadas geográficas de la **dirección registrada del cliente** (no del destino del pedido). Permiten plotear la ubicación del comprador en el mapa scatter.
- **Market**: Mercado regional destino donde se agrupa la entrega (África, Europa, LATAM, Asia-Pacífico, etc.).
- **Order City / Country / Region / State / Zipcode**: Ubicación geográfica detallada hacia donde se dirige el pedido.
- **order date (DateOrders)**: Fecha exacta de la compra.
- **<span style="color:green">Order Id / Order Item Id</span>**: Identificador de factura general y sub-código del ítem específico dentro de la orden.
- **Order Customer Id**: Identidad del cliente en el registro contable de esta orden puntual.
- **Order Item Discount / Discount Rate**: Descuento monetario y porcentaje aplicado a cada producto.
- **Order Item Product Price**: Precio de lista original del artículo.
- **Order Item Profit Ratio**: Margen o Ratio de porcentaje de beneficio para cada ítem frente a la venta.
- **Order Item Quantity**: Volumen de unidades compradas del mismo ítem.
- **Order Item Total**: Cantidad monetaria total con posibles impuestos agregados de ese ítem.
- **Order Profit Per Order**: Rentabilidad asignada por todo el conjunto de la orden.
- **<span style="color:red">Order Status</span>**: Estatus administrativo de la orden (Completo, Pendiente, Fraude Sospechoso "SUSPECTED_FRAUD", etc.).
- **Product Card Id / Product Category Id**: Códigos RFID y de grupo de control del propio artículo en el almacén.
- **Product Description / Image / Name**: Datos de presentación comercial en el catálogo.
- **Product Price / Status**: El precio final base y su estado de stock binario (0 = Disponible, 1 = No Disponible).
- **shipping date (DateOrders)**: Marca de tiempo real del embarque hacia la ruta de entrega.
- **Shipping Mode**: Estrategia de flete de transporte contratado comercialmente (Primera Clase, Mismo Día, Estándar...).

---

## <img src="https://api.iconify.design/octicon/organization-16.svg?color=%2338bdf8" width="28" style="vertical-align: text-bottom; margin-right: 8px;"> Arquitectura del Proyecto (Tree)

El proyecto pasó de un sistema acoplado a una **arquitectura modular orientada a dominio**, diseñada para facilitar el mantenimiento y la escalabilidad del análisis.

```text
Supply_Chain/
├── 03-APP/
│   ├── main.py                     # Punto de entrada principal. Orquesta y levanta la aplicación en FastAPI. Es el corazón del sistema web.
│   │
│   ├── core/                       # CONFIGURACIÓN GLOBAL (Singletons)
│   │   ├── config.py               # Centraliza rutas base y directorios. Su existencia evita tener "rutas quemadas" (hardcoded).
│   │   └── database.py             # Caché en memoria para lectura rápida. También aloja el *Background Task* guardián que genera asíncronamente el archivo `_Clean.csv` si detecta que falta.
│   │
│   ├── features/                   # LÓGICA DE DOMINIO (Características Agrupadas)
│   │   ├── dashboard/              # Dominio: Todo lo relacionado al Dashboard Analítico Principal.
│   │   │   ├── router.py           # Expone los endpoints de la API específicos para esta vista (ej. peticiones de carga y /generate-analysis).
│   │   │   ├── visualizations.py   # Fachada (Facade) que exporta los micro-dominios gráficos hacia router.py.
│   │   │   ├── vis_maps.py         # Lógica cartográfica (Scatter Map y Choropleth).
│   │   │   ├── vis_eda.py          # Análisis estadístico descriptivo (Burbujas y Calidad de datos).
│   │   │   └── vis_multivariate.py # Modelos de Machine Learning (K-Means y Matrices).
│   │   └── inventory/              # Dominio: (Modularidad) Todo lo relacionado a manipulación de inventario a futuro.
│   │       └── router.py           # Endpoints específicos del inventario.
│   │
│   ├── shared/                     # RECURSOS COMPARTIDOS Y TRANSVERSALES
│   │   └── utils/
│   │       └── data_loader.py      # Función central para forzar la lectura segura en `latin1`. También contiene utilidades logísticas compartidas (ej. Risk_Severity).
│   │
│   ├── static/                     # ARCHIVOS ESTÁTICOS, ASSETS Y RESULTADOS
│   │   ├── orders_map.html         # Mapa scatter: ubicación geográfica de los clientes.
│   │   ├── order_destinations.html # Mapa choropleth: destinos de pedido por país (147 países).
│   │   ├── category_analysis.html  # Diagrama de burbujas: beneficio por categoría de producto.
│   │   └── ...                     # Imágenes e íconos consumidos directamente por la interfaz.
│   │
│   └── templates/                  # PLANTILLAS DE VISTA HTML (Renderizado Jinja2)
│       ├── core/
│       │   ├── base.html           # Molde general ("Layout") con scripts, CDN de Bootstrap, y Tema Oscuro.
│       │   └── sidebar.html        # Componente reutilizable del Menú Lateral SPA.
│       ├── features/dashboard/     # Componentes: tablas de datos, visores de iframes, tabla comparativa de mapas.
│       └── shared/                 # Componentes HTML reciclables (ej. la tarjeta lectora del README).
│
├── 01-DATASET/                     # ALMACENAMIENTO DE DATOS
│   ├── DataCoSupplyChainDataset.csv       # Dataset original fuente (contiene codificación inconsistente).
│   └── DataCoSupplyChainDataset_Clean.csv # Dataset optimizado y purificado en UTF-8. Es la fuente activa; si se borra, la App lo auto-regenera en 10 segundos.
│
└── requirements.txt                # Control de dependencias de Python (fastapi, uvicorn, pandas, plotly, etc.)
```

---

## <img src="https://api.iconify.design/octicon/rocket-16.svg?color=%2338bdf8" width="28" style="vertical-align: text-bottom; margin-right: 8px;"> Requisitos y Configuración del Entorno

1. **Crear el entorno virtual** usando conda:
   ```bash
   conda create --name supply_chain_env python=3.11 -y
   ```

2. **Activar el entorno virtual**:
   ```bash
   conda activate supply_chain_env
   ```

3. **Instalar las dependencias**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Ejecutar la App Analítica**:
   Desde la raíz del proyecto, corre el servidor con Uvicorn especificando la carpeta:
   ```bash
   uvicorn main:app --app-dir 03-APP --reload
   ```

---

## <img src="https://api.iconify.design/octicon/device-camera-16.svg?color=%2338bdf8" width="28" style="vertical-align: text-bottom; margin-right: 8px;"> Capturas del Proyecto

![Mapa de Ubicación de Clientes](04-IMAGES/mapa_ordenes_riesgo.jpeg)
*Figura 4: Mapa scatter interactivo mostrando la ubicación geográfica de los clientes, clasificados por nivel de riesgo (Crítico, Alto, Bajo).*

![Mapa de Destinos de Pedido](04-IMAGES/destino_pedido.png)
*Figura 5: Mapa choropleth mundial mostrando el volumen de órdenes enviadas a cada uno de los 147 países destino.*

![Análisis de Beneficios por Categoría](04-IMAGES/grafico_beneficios.jpeg)
*Figura 6: Diagrama de burbujas interactivo con las top categorías analizadas por beneficio neto acumulado.*

![Vista de la WebApp Dashboard](04-IMAGES/webapp_dashboard.jpeg)
*Figura 7: Interfaz completa construida con FastAPI mostrando la tabla paginada, documentación y visualizaciones en modo oscuro.*

## <img src="https://api.iconify.design/octicon/file-code-16.svg?color=%2338bdf8" width="28" style="vertical-align: text-bottom; margin-right: 4px;"> Referencias

Nuttah, M. M., Holomsha, O., Algabroun, H., & Linhares, C. D. (2025, December). Visual Analytics for Global Supply Chain Decision-Making: A Tariff-Responsive Tool for Managers and Policymakers. In 2025 IEEE International Conference on Industrial Engineering and Engineering Management (IEEM) (pp. 0445-0449). IEEE
```bash
https://ieeexplore.ieee.org/abstract/document/11357572
https://www.semanticscholar.org/paper/Visual-Analytics-for-Global-Supply-Chain-A-Tool-for-Nuttah-Holomsha/76dbfeb51acb448f16ab54e716ed06a973c9721a
```

---

## <img src="https://api.iconify.design/octicon/workflow-16.svg?color=%2338bdf8" width="28" style="vertical-align: text-bottom; margin-right: 8px;"> Pipeline de Minería de Datos (CRISP-DM)

Además de la WebApp analítica (`03-APP/`), el proyecto incluye un **pipeline
de minería de datos reproducible** bajo la metodología **CRISP-DM**, ubicado
en `src/`. Su objetivo es construir un dataset analítico a nivel de producto
y aplicar reducción de dimensionalidad (UMAP) + clustering para descubrir
**segmentos de productos** accionables, evitando fugas de información
(*data leakage*).

### Estructura

```text
.
├── data/
│   ├── raw/         # Datos crudos (NO versionados)
│   ├── interim/     # Datos intermedios (NO versionados)
│   └── processed/   # Dataset analítico final
├── outputs/
│   ├── figures/     # Figuras generadas
│   └── tables/      # Tablas / metricas generadas
├── src/
│   ├── config.py            # Única fuente de verdad (rutas, constantes)
│   ├── data_understanding.py  # Fase 2 - Comprensión de los datos
│   ├── data_preparation.py    # Fase 3 - Preparación de los datos
│   ├── modeling.py            # Fase 4 - Modelado
│   ├── evaluation.py         # Fase 5 - Evaluación
│   └── run_all.py            # Orquestador del pipeline
├── notebooks/       # Exploración ad-hoc
└── requirements.txt
```

### Orden de ejecución

Coloca el dataset crudo en `data/raw/` y ejecuta el pipeline completo desde
la raíz del proyecto:

```bash
python -m src.run_all
```

Esto ejecuta, **en este orden**:

1. **Fase 2 — Comprensión de los datos** · `data_understanding.run()` — EDA y calidad de los datos crudos.
2. **Fase 3 — Preparación de los datos** · `data_preparation.run()` — limpieza (`DROP_COUNTRIES`), eliminación de fugas (`LEAKAGE_COLS`), agregación y construcción de features.
3. **Fase 4 — Modelado** · `modeling.run()` — escalado, UMAP y clustering reproducible (`RANDOM_STATE`).
4. **Fase 5 — Evaluación** · `evaluation.run()` — métricas e interpretación de los segmentos.

> La **Fase 1 (Business Understanding)** es documental y corresponde al objetivo descrito arriba.

Cada fase también puede ejecutarse de forma aislada, p. ej.:

```bash
python -m src.data_preparation
```

Toda la configuración (rutas absolutas, `RANDOM_STATE`, columnas de fuga,
features y transformaciones) está centralizada en
[`src/config.py`](src/config.py) como **única fuente de verdad**.

### Dashboard interactivo (Streamlit)

Tras ejecutar el pipeline (necesita `data/processed/master_labeled.parquet`),
lanza el dashboard de segmentación arancelaria con:

```bash
streamlit run app.py
```

Incluye: mapa de productos con toggle **PCA/UMAP** (hover por producto),
filtros por mercado dominante y segmento, tabla de perfil de clusters con
erosión arancelaria, y un **simulador what-if** que aplica una tasa AHS
uniforme y recalcula el margen agregado
(`Ganancia = Beneficio bruto − (tasa/100) × Ventas`).

> Inspirado en Nuttah, Holomsha, Algabroun & Linhares (2025), *Visual
> Analytics for Global Supply Chain Decision-Making: A Tariff-Responsive
> Tool*, IEEE IEEM (ver Referencias). Una alternativa más fiel al paper
> (Flask + D3.js) es posible, pero implica mayor esfuerzo de desarrollo;
> Streamlit + Plotly cubre la misma interacción analítica.

