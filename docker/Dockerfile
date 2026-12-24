# Image du pipeline (CLI fraudops, dbt) et de l'API de scoring.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    FRAUDOPS_ROOT=/app PYTHONPATH=/app/src MLFLOW_DISABLE_TELEMETRY=true DO_NOT_TRACK=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY configs configs
COPY dbt dbt
COPY src src
RUN useradd -m app && mkdir -p data reports && chown -R app /app
USER app
EXPOSE 8000
CMD ["uvicorn", "fraudops.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
