# ── Scouts ML — Prediction API ────────────────────────────────────────────────
# Serves the FastAPI (n8n_api.py) on port 8000.
# The training pipeline runs outside this container (it needs direct DB access).
# Pre-trained .pkl files are mounted at /app/models via docker-compose volume.

FROM python:3.11-slim

# curl is needed for the HEALTHCHECK
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies (separate layer so it's cached on re-builds)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy only the files the API needs at runtime
COPY n8n_api.py config.py ./

# Directories that will be populated by the mounted volume
RUN mkdir -p models visuals

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=45s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "n8n_api:app", "--host", "0.0.0.0", "--port", "8000"]
