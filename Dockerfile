# ============================================================================
# DataCo Global — Dashboard de Resiliencia Arancelaria (Streamlit)
# Imagen de despliegue del dashboard de 4 cuadrantes (src/dashboard.py).
#
#   docker build -t dataco-dashboard .
#   docker run --rm -p 8501:8501 dataco-dashboard
#   -> http://localhost:8501
#
# Para servir el dashboard simple a nivel producto en su lugar:
#   docker run --rm -p 8501:8501 dataco-dashboard \
#       streamlit run app.py
# ============================================================================
FROM python:3.11-slim

# Streamlit en modo headless, escuchando en todas las interfaces del contenedor.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

# Dependencias de sistema en runtime:
#   libgomp1 -> OpenMP, requerido por scikit-learn / numba
#   curl     -> usado por el HEALTHCHECK
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

# Instalar dependencias primero para aprovechar la caché de capas de Docker.
# Nota: requirements.txt es el conjunto completo del proyecto. Para una imagen
# más liviana, los dashboards NO usan umap-learn ni country_converter (solo el
# pipeline de modelado), por lo que podrían omitirse en un despliegue de solo UI.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Código de la aplicación.
COPY src/ ./src/
COPY app.py ./app.py

# Datos procesados que los dashboards consumen en runtime (≈31 MB):
#   - dataco_merged.csv, feature_matrix.csv, embeddings_umap.csv  (src/dashboard.py)
#   - master_labeled.parquet                                      (app.py)
# Se generan con `python -m src.run_all && python -m src.export_dashboard_data`.
# Si cambias el pipeline, regenéralos y reconstruye la imagen.
COPY data/processed/ ./data/processed/

# Ejecutar como usuario sin privilegios.
RUN useradd --create-home --uid 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8501

# Comprobación de salud nativa de Streamlit.
HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD curl -fsS http://localhost:8501/_stcore/health || exit 1

# Dashboard de 4 cuadrantes por defecto.
CMD ["streamlit", "run", "src/dashboard.py"]
