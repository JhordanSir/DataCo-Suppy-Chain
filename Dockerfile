# ============================================================================
# AMLLAP — Herramienta de analítica visual (back-end FastAPI + front-end D3.js).
#
#   Build:   docker build -t amllap-tool .
#   Run:     docker run --rm -p 8000:8000 amllap-tool      ->  http://localhost:8000
#   Compose: docker compose up --build
#
# La imagen es AUTOSUFICIENTE: al arrancar, si no encuentra el espacio latente
# lo genera automáticamente (datos reales si están en la imagen; si no, una
# demo sintética), de modo que el contenedor SIEMPRE sirve algo.
# Plataformas cloud (Render/Railway/Fly/…): respeta la variable $PORT.
# ============================================================================
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000

WORKDIR /app

# Dependencias de sistema en runtime:
#   libgomp1 -> OpenMP, requerido por scikit-learn / numba
#   curl     -> usado por el HEALTHCHECK
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

# Dependencias de Python primero (mejor caché de capas).
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Código (back-end) + front-end estático (D3.js).
COPY src/ ./src/
COPY frontend/ ./frontend/

# Datos procesados (si existen localmente, se hornean en la imagen):
#   - data/processed/tool/latent.json  -> se sirve tal cual
#   - data/processed/master_table.parquet -> se usa para regenerar latent.json
# Si no hay nada, el arranque genera una DEMO sintética.
COPY data/processed/ ./data/processed/

# Usuario sin privilegios (puede escribir /app para generar latent.json).
RUN useradd --create-home --uid 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# Salud: el front-end responde 200 cuando la app está arriba.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS "http://localhost:${PORT:-8000}/" || exit 1

# Arranque autosuficiente:
#   1) si falta el espacio latente -> intenta generarlo con datos reales
#      (src.tool_data); si no hay datos, cae a la demo sintética (src.demo_data)
#   2) sirve la API + front-end en 0.0.0.0:$PORT
CMD ["sh", "-c", "[ -f data/processed/tool/latent.json ] || python -m src.tool_data || python -m src.demo_data ; exec uvicorn src.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
