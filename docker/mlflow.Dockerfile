FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 MLFLOW_DISABLE_TELEMETRY=true
RUN pip install "mlflow>=3.1,<4" "psycopg[binary]>=3.2"
EXPOSE 5000
