"""
Configuracion central del proyecto (UNICA FUENTE DE VERDAD).

Todas las rutas, semillas, listas de columnas y la documentacion de
transformaciones viven aqui. Ningun otro modulo debe redefinir estas
constantes: deben importarlas desde `src.config`.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Rutas (absolutas, derivadas de la ubicacion de este archivo)
# ---------------------------------------------------------------------------
# config.py vive en <PROJECT_ROOT>/src/config.py  ->  parents[1] = PROJECT_ROOT
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
INTERIM_DIR: Path = DATA_DIR / "interim"
PROCESSED_DIR: Path = DATA_DIR / "processed"

OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
FIGURES_DIR: Path = OUTPUTS_DIR / "figures"
TABLES_DIR: Path = OUTPUTS_DIR / "tables"

MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"

# Crea los directorios si aun no existen (idempotente).
for _d in (RAW_DIR, INTERIM_DIR, PROCESSED_DIR, FIGURES_DIR, TABLES_DIR,
           MODELS_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Archivos de entrada / salida
# ---------------------------------------------------------------------------
DATACO_RAW: Path = RAW_DIR / "DataCoSupplyChainDataset.csv"
TARIFFS_RAW: Path = RAW_DIR / "tariffs_ahs.csv"
MERGED_INTERIM: Path = INTERIM_DIR / "merged.parquet"
CLEANED_INTERIM: Path = INTERIM_DIR / "cleaned.parquet"
LEAKAGE_AUDIT_MD: Path = TABLES_DIR / "leakage_audit.md"
MASTER_TABLE: Path = PROCESSED_DIR / "master_table.parquet"
X_SCALED_NPY: Path = PROCESSED_DIR / "X_scaled.npy"
TRANSFORMER_JOBLIB: Path = MODELS_DIR / "transformer.joblib"
EDA_UNIVARIADO_PNG: Path = FIGURES_DIR / "eda_univariado.png"
EDA_CORRELACION_PNG: Path = FIGURES_DIR / "eda_correlacion.png"
CORRELATION_MATRIX_CSV: Path = TABLES_DIR / "correlation_matrix.csv"
MASTER_LABELED: Path = PROCESSED_DIR / "master_labeled.parquet"
KMEANS_JOBLIB: Path = MODELS_DIR / "kmeans.joblib"
CLUSTER_SELECTION_PNG: Path = FIGURES_DIR / "cluster_selection.png"
DENDROGRAMA_PNG: Path = FIGURES_DIR / "dendrograma.png"
PROYECCION_PCA_PNG: Path = FIGURES_DIR / "proyeccion_pca.png"
PROYECCION_UMAP_PNG: Path = FIGURES_DIR / "proyeccion_umap.png"
CLUSTER_PROFILES_CSV: Path = TABLES_DIR / "cluster_profiles.csv"
CLUSTER_HEATMAP_PNG: Path = FIGURES_DIR / "cluster_heatmap.png"
REPORT_MD: Path = REPORTS_DIR / "report.md"

# Herramienta D3.js (back-end FastAPI src/api.py + front-end frontend/).
# src/tool_data.py genera el artefacto del tool (espacio latente MinMax 0-1,
# PCA, KMeans, vectores para KNN) a nivel CELDA producto x mercado.
TOOL_DIR: Path = PROCESSED_DIR / "tool"
TOOL_LATENT_JSON: Path = TOOL_DIR / "latent.json"
FRONTEND_DIR: Path = PROJECT_ROOT / "frontend"
TOOL_DIR.mkdir(parents=True, exist_ok=True)

# Incluir el one-hot del mercado en el VECTOR latente del tool.
#   False (recomendado): el mapa refleja COMPORTAMIENTO (arancel, retraso,
#     descuento, volumen) y no geografia -> celdas con comportamiento similar en
#     distintos mercados quedan juntas (evita "separar por geografia"). El
#     mercado sigue disponible como etiqueta/filtro/escenario, solo que no
#     domina la proyeccion (el vector es de baja dimension y aprox. lineal;
#     PCA es la proyeccion principal y UMAP una vista secundaria).
#   True: incluye el mercado; la separacion 2D sube pero es geografica (PCA
#     domina por las dummies de mercado).
TOOL_INCLUDE_MARKET: bool = False

# Encoding del CSV original (codificacion mixta ISO-8859-1 / Windows-1252).
DATACO_ENCODING: str = "latin-1"

# Ventana temporal del analisis: enero-2015 a enero-2018 (inclusive).
# DATE_END_EXCLUSIVE es el primer instante FUERA del rango.
DATE_START: str = "2015-01-01"
DATE_END_EXCLUSIVE: str = "2018-02-01"

# ---------------------------------------------------------------------------
# Reproducibilidad y modelado
# ---------------------------------------------------------------------------
RANDOM_STATE: int = 42

# Numero de segmentos por defecto (literatura del dominio: 4 segmentos de
# producto en supply chain). modeling.py puede sobreescribirlo solo si la
# silueta sugiere CLARAMENTE otro k (ver SILHOUETTE_CLEAR_MARGIN).
N_CLUSTERS: int = 4

# Margen de silueta para considerar que otro k es "claramente" mejor que
# N_CLUSTERS (diferencia absoluta del coeficiente medio).
SILHOUETTE_CLEAR_MARGIN: float = 0.10

# ---------------------------------------------------------------------------
# Unidad de analisis: celda producto x mercado
# ---------------------------------------------------------------------------
# El mismo producto enfrenta tasas arancelarias distintas segun el mercado de
# destino, por lo que la unidad de analisis es la celda (Product Card Id x
# Market), no el producto aislado. Las celdas con muy pocas ordenes tienen
# soporte estadistico insuficiente (precio efectivo y tasas inestables) y se
# descartan. Este umbral es AJUSTABLE: subirlo deja celdas mas robustas pero
# menos numerosas; bajarlo conserva mas celdas a costa de mas ruido.
MIN_ORDERS_PER_CELL: int = 30

# ---------------------------------------------------------------------------
# Limpieza de datos
# ---------------------------------------------------------------------------
# Paises con muy poca representacion o ruido geografico que se descartan
# del analisis para no sesgar la agregacion por mercado/region.
DROP_COUNTRIES: list[str] = [
    "Cuba",
    "Taiwan",
    "Guadeloupe",
    "Martinique",
    "French Guiana",
]

# Nombres de pais en espanol (tal como aparecen en 'Order Country') que
# country_converter NO reconoce con sus regex (orientadas al ingles).
# Mapeo directo y determinista a ISO-3. coco se usa como fallback para los
# nombres compartidos entre idiomas (Argentina, India, Colombia, ...).
SPANISH_ISO3_OVERRIDES: dict[str, str] = {
    "Afganistán": "AFG",
    "Alemania": "DEU",
    "Arabia Saudí": "SAU",
    "Argelia": "DZA",
    "Azerbaiyán": "AZE",
    "Bangladés": "BGD",
    "Baréin": "BHR",
    "Belice": "BLZ",
    "Benín": "BEN",
    "Bielorrusia": "BLR",
    "Brasil": "BRA",
    "Bután": "BTN",
    "Bélgica": "BEL",
    "Camboya": "KHM",
    "Camerún": "CMR",
    "Chipre": "CYP",
    "Corea del Sur": "KOR",
    "Costa de Marfil": "CIV",
    "Croacia": "HRV",
    "Dinamarca": "DNK",
    "Egipto": "EGY",
    "Emiratos Árabes Unidos": "ARE",
    "Eslovaquia": "SVK",
    "España": "ESP",
    "Estados Unidos": "USA",
    "Etiopía": "ETH",
    "Filipinas": "PHL",
    "Francia": "FRA",
    "Gabón": "GAB",
    "Grecia": "GRC",
    "Guadalupe": "GLP",
    # coco mapea mal estos dos: 'Guayana Francesa' cae en el regex de
    # Francia (FRA) y 'Guinea Ecuatorial' en el de Guinea (GIN).
    "Guayana Francesa": "GUF",
    "Guinea Ecuatorial": "GNQ",
    "Haití": "HTI",
    "Hungría": "HUN",
    "Irak": "IRQ",
    "Irlanda": "IRL",
    "Irán": "IRN",
    "Japón": "JPN",
    "Kazajistán": "KAZ",
    "Kenia": "KEN",
    "Kirguistán": "KGZ",
    "Lesoto": "LSO",
    "Libia": "LBY",
    "Lituania": "LTU",
    "Líbano": "LBN",
    "Malasia": "MYS",
    "Marruecos": "MAR",
    "Martinica": "MTQ",
    "Moldavia": "MDA",
    "México": "MEX",
    "Noruega": "NOR",
    "Nueva Zelanda": "NZL",
    "Níger": "NER",
    "Omán": "OMN",
    "Pakistán": "PAK",
    "Panamá": "PAN",
    "Países Bajos": "NLD",
    "Perú": "PER",
    "Polonia": "POL",
    "Reino Unido": "GBR",
    "República Centroafricana": "CAF",
    "República Checa": "CZE",
    "Ruanda": "RWA",
    "Rusia": "RUS",
    "Singapur": "SGP",
    "Siria": "SYR",
    "Suazilandia": "SWZ",
    "SudAfrica": "ZAF",
    "Sudán": "SDN",
    "Sudán del Sur": "SSD",
    "Suecia": "SWE",
    "Suiza": "CHE",
    "Sáhara Occidental": "ESH",
    "Tailandia": "THA",
    "Taiwán": "TWN",
    "Tayikistán": "TJK",
    "Turquía": "TUR",
    "Túnez": "TUN",
    "Ucrania": "UKR",
    "Yibuti": "DJI",
    "Zimbabue": "ZWE",
}

# Codigos de pais legacy usados por WITS en tariffs_ahs.csv que no son
# ISO-3 estandar. Se normalizan al cargar los aranceles para que el join
# con 'country_iso3' funcione.
WITS_ISO3_FIXES: dict[str, str] = {
    "ROM": "ROU",  # Romania
    "ZAR": "COD",  # Congo, Dem. Rep.
    "SUD": "SDN",  # Sudan
    "MNT": "MNE",  # Montenegro
    "SER": "SRB",  # Serbia (FR Serbia/Montenegro)
}

# Columnas que filtran informacion del objetivo (data leakage): contienen
# senales derivadas del precio/venta/beneficio final y NO deben usarse como
# features de entrada del modelo.
# Nota: "Sales per customer" lleva 'c' minuscula tal como aparece en el CSV.
LEAKAGE_COLS: list[str] = [
    "Product Price",
    "Sales per customer",
    "Order Item Total",
    "Order Profit Per Order",
]

# Razon de exclusion de cada columna con fuga (para la auditoria generada
# en outputs/tables/leakage_audit.md).
LEAKAGE_REASONS: dict[str, str] = {
    "Product Price": (
        "Precio de etiqueta: revela directamente el nivel de precio del "
        "producto, que es justo lo que el segmento debe descubrir."
    ),
    "Sales per customer": (
        "Colinealidad: es una agregacion del mismo flujo monetario que "
        "'Sales'; duplicaria la senal de volumen ya capturada en "
        "Total_Sales_Volume."
    ),
    "Order Item Total": (
        "Redundancia: es 'Sales' menos el descuento aplicado; combinacion "
        "lineal exacta de columnas ya consideradas."
    ),
    "Order Profit Per Order": (
        "Target: es el componente principal de la variable objetivo "
        "Ganancia_Neta_Arancelaria; usarlo como feature seria fuga directa."
    ),
}

# Columnas identificadoras irrelevantes para el analisis (PII / assets):
# se eliminan en la limpieza si existen.
DROP_ID_COLS: list[str] = [
    "Customer Email",
    "Customer Password",
    "Customer Fname",
    "Customer Lname",
    "Product Image",
    "Customer Zipcode",
    "Order Zipcode",
]

# Columnas de las que depende el feature engineering (data_preparation):
# tras la limpieza NO pueden contener nulos.
CLEAN_REQUIRED_COLS: list[str] = [
    "Product Card Id",
    "Product Name",
    "Sales",
    "Order Item Quantity",
    "Order Item Discount Rate",
    "Late_delivery_risk",
    "Market",
    "Order Region",
    "Avg_Tariff_Rate",
    "Ganancia_Neta_Arancelaria",
]

# ---------------------------------------------------------------------------
# Definicion de features para el modelado
# ---------------------------------------------------------------------------
# Variables numericas (se escalan antes de clustering / reduccion).
FEATURE_NUMERIC: list[str] = [
    "Total_Sales_Volume",
    "Avg_Tariff_Rate",
    "Late_Delivery_Rate",
    "Avg_Discount_Percent",
]

# Variables categoricas (se codifican: one-hot / ordinal segun la fase).
FEATURE_CATEGORICAL: list[str] = [
    "Market_Region_Dominant",
]

# Columnas de identificacion / etiqueta: NO son features, se conservan para
# trazabilidad e interpretacion de los resultados.
# 'Market' identifica la segunda mitad de la clave de celda (producto x
# mercado); junto a 'Product Card Id' forma el identificador unico de fila.
LABEL_COLS: list[str] = [
    "Product Card Id",
    "Product Name",
    "Market",
]

# ---------------------------------------------------------------------------
# Documentacion de transformaciones por variable
# ---------------------------------------------------------------------------
# Describe como se construye/transforma cada variable a partir de los datos
# crudos. Sirve como contrato entre la fase de preparacion y la de modelado.
TRANSFORMS: dict[str, str] = {
    "Total_Sales_Volume": (
        "sum(Sales) por celda producto x mercado. Distribucion con cola "
        "larga -> FunctionTransformer(np.log1p) seguido de StandardScaler."
    ),
    "Avg_Tariff_Rate": (
        "mean(Avg_Tariff_Rate) por celda producto x mercado (porcentaje "
        "AHS). Sensible a outliers de aranceles extremos -> RobustScaler."
    ),
    "Late_Delivery_Rate": (
        "mean(Late_delivery_risk) por celda producto x mercado, proporcion "
        "[0, 1] -> StandardScaler."
    ),
    "Avg_Discount_Percent": (
        "mean(Order Item Discount Rate) por celda producto x mercado, "
        "proporcion [0, 1] -> StandardScaler."
    ),
    "Market_Region_Dominant": (
        "Mercado de la celda (= 'Market'; a nivel celda hay un unico "
        "mercado). Categorica nominal -> OneHotEncoder(handle_unknown="
        "'ignore')."
    ),
    "Ganancia_Neta_Arancelaria": (
        "sum(Ganancia_Neta_Arancelaria) por celda. Solo para EDA y "
        "evaluacion: NO entra al vector de features (es el target)."
    ),
    "Gross_Profit_Total": (
        "sum(Order Profit Per Order) por celda (beneficio bruto, sin "
        "aranceles). Base de los escenarios de traspaso phi del simulador: "
        "NO entra al vector de features (fuga directa)."
    ),
    "Precio_Efectivo": (
        "sum(Sales) / sum(Order Item Quantity) por celda: precio unitario "
        "efectivamente cobrado, ya neto de descuento. Capa descriptiva y de "
        "escenarios de traspaso (precio al comprador = Precio_Efectivo x "
        "(1 + phi x arancel)); NO entra al vector de features (deriva de "
        "Sales, parte del target)."
    ),
    "N_Ordenes": (
        "Numero de ordenes agregadas en la celda. Control de soporte "
        "estadistico (umbral MIN_ORDERS_PER_CELL); no es feature."
    ),
    "Total_Quantity": (
        "sum(Order Item Quantity) por celda. Insumo de Precio_Efectivo; no "
        "es feature."
    ),
    "Product Card Id": (
        "Identificador del producto. Junto a 'Market' forma la clave de "
        "celda. Etiqueta; no se transforma ni se usa como feature."
    ),
    "Product Name": (
        "Nombre del producto. Etiqueta legible; no se transforma ni se usa "
        "como feature."
    ),
    "Market": (
        "Mercado de destino de la celda. Segunda mitad de la clave de "
        "celda. Etiqueta; no se transforma ni se usa como feature."
    ),
}
