"""DAG Airflow : cycle de vie quotidien du modèle de fraude.

ingest_batch → dbt_build_quality → score_batch → drift_check → evaluate_delayed_labels
            → compare_champion_challenger → retrain_if_needed

Chaque tâche appelle la CLI `python -m fraudops` dans un environnement Python isolé
(/opt/fraudops-venv) pour ne pas mélanger les dépendances d'Airflow et celles du modèle.
Toutes les étapes sont idempotentes : une tâche relancée remplace ses propres écritures.

Pourquoi la comparaison avant le réentraînement : on tranche d'abord le challenger déjà
en shadow (jugé sur des jours étiquetés) ; un challenger entraîné aujourd'hui ne peut
être comparé que sur des jours futurs.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG, Param

CLI = os.environ.get("FRAUDOPS_CLI", "/opt/fraudops-venv/bin/python -m fraudops")
DAY = "{{ params.day }}"

default_args = {"owner": "data-science", "retries": 1, "retry_delay": timedelta(minutes=2)}

with DAG(
    dag_id="fraud_daily_lifecycle",
    description="Lot quotidien PaySim : qualité, scoring, dérive, réentraînement, champion/challenger",
    schedule=None,                     # déclenché par jour simulé (param `day`)
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,                 # les jours doivent être traités dans l'ordre
    default_args=default_args,
    params={"day": Param(14, type="integer", minimum=1, maximum=31, description="jour de simulation")},
    tags=["fraude", "mlops", "paysim"],
) as dag:
    ingest = BashOperator(task_id="ingest_batch", bash_command=f"{CLI} ingest --day {DAY}",
                          retries=0)  # un lot refusé par le contrat ne se corrige pas en relançant
    quality = BashOperator(task_id="dbt_build_quality", bash_command=f"{CLI} dbt --day {DAY}")
    score = BashOperator(task_id="score_batch", bash_command=f"{CLI} score --day {DAY}")
    drift = BashOperator(task_id="drift_check", bash_command=f"{CLI} drift --day {DAY} --html")
    evaluate = BashOperator(task_id="evaluate_delayed_labels", bash_command=f"{CLI} evaluate --day {DAY}")
    compare = BashOperator(task_id="compare_champion_challenger", bash_command=f"{CLI} promote --day {DAY}")
    retrain = BashOperator(task_id="retrain_if_needed", bash_command=f"{CLI} retrain --day {DAY}")

    ingest >> quality >> score >> drift >> evaluate >> compare >> retrain


with DAG(
    dag_id="fraud_bootstrap",
    description="Amorçage : historique jours 1-13, entraînement et déploiement du champion v1",
    schedule=None,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["fraude", "mlops", "paysim"],
) as bootstrap_dag:
    BashOperator(task_id="bootstrap", bash_command=f"{CLI} bootstrap")
