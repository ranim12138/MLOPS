# ══════════════════════════════════════════════════════════════════════════════
#  MLOps Workshop — Dockerfile (EventZilla Edition)
#  Multi-stage: base deps → training → API serving
# ══════════════════════════════════════════════════════════════════════════════

FROM python:3.11-slim AS base

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc build-essential curl libpq-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps (layer-cached separately from code)
COPY requirements-docker.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-docker.txt

# ── Application code ──────────────────────────────────────────────────────────
COPY main.py api.py ./

# Directories for models, mlruns, artifacts
RUN mkdir -p models mlruns artifacts mlruns-local

# ── Default: serve API ────────────────────────────────────────────────────────
EXPOSE 8000

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
