"""Vérifie que les DAG se chargent sans erreur et que l'ordre des tâches est celui attendu.

Lancé en CI dans un environnement Airflow (pas par pytest : Airflow n'est pas une
dépendance du projet).
"""

import sys
from pathlib import Path

from airflow.models.dagbag import DagBag

bag = DagBag(dag_folder=str(Path(__file__).resolve().parents[1] / "airflow" / "dags"), include_examples=False)
if bag.import_errors:
    print(bag.import_errors)
    sys.exit(1)
dag = bag.dags["fraud_daily_lifecycle"]  # sans base de métadonnées
expected = ["ingest_batch", "dbt_build_quality", "score_batch", "drift_check", "evaluate_delayed_labels",
            "compare_champion_challenger", "retrain_if_needed"]
for a, b in zip(expected, expected[1:], strict=False):
    assert b in dag.get_task(a).downstream_task_ids, f"{a} -> {b} manquant"
assert "fraud_bootstrap" in bag.dag_ids
print("DAG OK :", sorted(bag.dag_ids))
