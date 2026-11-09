# syntax=docker/dockerfile:1
# Targets:
#   api  - FastAPI service (default)      docker build -t bank-recovery-api .
#   app  - Streamlit demo                 docker build --target app -t bank-recovery-app .
# The model is trained during the build, so a fresh clone builds without any local artifacts.

FROM python:3.12-slim AS base
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    MODEL_PATH=/app/models/recovery_model.joblib
# libgomp is required by the XGBoost wheel
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

# ── Train the model on freshly generated data ─────────────────────────────
FROM base AS trainer
COPY src ./src
RUN python -m bank_recovery.train --fast --reports /tmp/reports

# ── API image ─────────────────────────────────────────────────────────────
FROM base AS app-base
RUN useradd --create-home --uid 1000 appuser
COPY --chown=appuser src ./src
COPY --from=trainer --chown=appuser /app/models ./models

FROM app-base AS app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY --chown=appuser app ./app
COPY --chown=appuser reports ./reports
COPY --chown=appuser .streamlit ./.streamlit
USER appuser
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app/Home.py", "--server.address=0.0.0.0", "--server.port=8501"]

FROM app-base AS api
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["sh", "-c", "uvicorn bank_recovery.api:app --host 0.0.0.0 --port ${PORT:-8000} --workers ${WEB_CONCURRENCY:-2}"]
