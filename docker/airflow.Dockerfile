# Airflow + un environnement Python séparé pour le code du projet (pas de conflit de dépendances).
FROM apache/airflow:3.1.8-python3.12
USER root
# libgomp1 : bibliothèque OpenMP requise par LightGBM (absente de l'image Airflow)
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN python -m venv /opt/fraudops-venv && chown -R airflow /opt/fraudops-venv
USER airflow
COPY --chown=airflow requirements.txt /opt/fraudops/requirements.txt
RUN /opt/fraudops-venv/bin/pip install --no-cache-dir -r /opt/fraudops/requirements.txt
COPY --chown=airflow configs /opt/fraudops/configs
COPY --chown=airflow dbt /opt/fraudops/dbt
COPY --chown=airflow src /opt/fraudops/src
ENV FRAUDOPS_ROOT=/opt/fraudops PYTHONPATH=/opt/fraudops/src \
    FRAUDOPS_CLI="/opt/fraudops-venv/bin/python -m fraudops" \
    PATH="/home/airflow/.local/bin:${PATH}:/opt/fraudops-venv/bin"
