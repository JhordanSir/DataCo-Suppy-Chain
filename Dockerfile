# ============================================================================
# AMLLAP — Aplicación de Modelos para Localizar Limitaciones Arancelarias en Productos (DataCo Global)
# Imagen de despliegue de la herramienta D3.js (back-end FastAPI + front-end).
#
#   docker build -t amllap-tool .
#   docker run --rm -p 8000:8000 amllap-tool
#   -> http://localhost:8000
# ============================================================================
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencias de sistema en runtime:
#   libgomp1 -> OpenMP, requerido por scikit-learn / numba
#   curl     -> usado por el HEALTHCHECK
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

# Instalar dependencias primero para aprovechar la caché de capas de Docker.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Código de la aplicación (back-end) + front-end estático (D3.js).
COPY src/ ./src/
COPY frontend/ ./frontend/

# Datos que la herramienta consume en runtime:
#   - data/processed/tool/latent.json   (src/api.py sirve el espacio latente)
# Se genera con:  python -m src.run_all && python -m src.tool_data
# Si cambias el pipeline, regenéralo y reconstruye la imagen.
COPY data/processed/ ./data/processed/

# Ejecutar como usuario sin privilegios.
RUN useradd --create-home --uid 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# Salud: el front-end estático responde 200 cuando la app está arriba.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://localhost:8000/ || exit 1

# Back-end FastAPI + front-end D3.js por defecto.
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
