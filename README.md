# Plateforme MLOps de scoring de fraude (PaySim), version allégée

Projet de portfolio qui montre **le cycle de vie complet d'un modèle de fraude** sur des paiements
mobile money simulés : données reçues par lots, entrepôt modélisé et testé, modèle versionné,
décision **accepter / vérifier / bloquer** fondée sur un coût métier, suivi de la dérive,
réentraînement, challenger en *shadow* et promotion contrôlée.

> Ce n'est **pas** un système opérationnel : les données sont simulées (PaySim), les coûts sont des
> hypothèses, et l'objectif est de montrer une démarche d'industrialisation, pas une performance.

Le rapport complet est dans [`reports/rapport.md`](reports/rapport.md).

## Résultats en bref

| | |
|---|---|
| Données | PaySim, 6 362 620 transactions sur 31 jours, 8 213 fraudes, toutes sur TRANSFER et CASH_OUT |
| Découpage | chronologique : entraînement j1-7, validation j8-11 (seuils), test figé j12-17, flux simulé j14-31 |
| Champion v1, test figé | PR-AUC **0,46** (IC 95 % 0,44-0,49), ROC-AUC 0,94, coût métier **−89,5 %** par rapport à « tout accepter » ; 1,5 client bloqué à tort par jour (règle fixée après lecture du test, voir rapport 4.2) |
| Artefact PaySim | une règle d'une ligne (montant = solde d'origine) attrape 98 % des fraudes : variables exclues du modèle déployé, ablation documentée |
| Flux simulé | dérive détectée au jour 18 ; challenger v2 entraîné au jour 23, promu au jour 28 après 3 jours de shadow ; coût **−55 %** contre le v1 figé sur les jours 29-31 |
| Crash-test (v2) | 8 pannes provoquées, 4 règles, 10 tirages. Réapprendre sur des montants faux double presque la perte (43,5 % contre 24,1 % sans rien faire) ; la nouvelle règle l'évite (25,5 %), mais elle confond un vrai changement avec une panne (+26 % de coût sur le vrai flux). Conclusion : alerte automatique, diagnostic humain |
| Qualité | 25 tests dbt par lot (dont un test anti-fuite), contrat de données avec quarantaine, 45 tests unitaires et 1 test d'intégration |
| Service | FastAPI, latence p50 ≈ 8 ms (mesure locale, un client) ; champion décide, challenger journalisé en shadow |

![Réapprendre sur des données fausses crée une deuxième panne](reports/figures/08_crashtest_unite.png)

## Architecture

```
PaySim (CSV)
   │  découpage en lots quotidiens (transactions) + étiquettes livrées à J+2
   ▼
data/landing ──► contrat de données (Python) ──► quarantaine si refus
   │
   ▼
PostgreSQL : bronze ──dbt──► silver ──dbt──► gold
             (brut)          (typé, périmètre)   fct_scoring_features (point-in-time, J-1)
                                                 dest_profile (lu par l'API)
                                                 training_set (étiquettes connues à date)
   │                    + 25 tests dbt (unicité, nulls, anti-fuite, complétude, volume)
   ▼
MLflow : runs, artefacts (référence de dérive, importance), registre avec alias
         champion / challenger / baseline
   │
   ├──► FastAPI /v1/score : accepter / vérifier / bloquer, challenger en shadow,
   │    mode dégradé si la base est indisponible, file de vérification plafonnée
   │
   └──► Airflow (DAG quotidien) :
        ingest_batch → dbt_build_quality → score_batch → drift_check (PSI + Evidently)
        → evaluate_delayed_labels → compare_champion_challenger → retrain_if_needed
```

Exclus volontairement (version allégée) : Kafka, Redis, Kubernetes, Prometheus/Grafana.

## Démarrer

### En local (Python 3.12+, PostgreSQL 16)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
export PYTHONPATH=src DATABASE_URL=postgresql://fraud:fraud@localhost:5432/fraud
# PaySim : https://huggingface.co/datasets/theman10/paysim (paysim.csv) -> data/raw/paysim.csv

python -m fraudops bootstrap          # jours 1-13, dbt, champion v1 dans MLflow (~2 min)
python -m fraudops simulate           # flux quotidien jours 14-31 (~40 s par jour)
python -m fraudops report             # tables, figures, results.json
uvicorn fraudops.api.main:app         # API sur :8000
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Chaque étape existe aussi seule et elle est idempotente : `python -m fraudops ingest|dbt|score|drift|evaluate|promote|retrain --day N`.

### Crash-test (sans PostgreSQL ni Airflow)

```bash
python scripts/crash_test.py features data/raw/paysim.csv   # variables hors ligne (DuckDB)
python scripts/crash_test.py eval                           # 110 expériences, environ 35 min sur 4 cœurs
python scripts/crash_test.py reel                           # les mêmes règles sur le vrai flux
python scripts/crash_test.py report                         # tableaux et figures
```

### Avec Docker

```bash
mkdir -p data/raw && cp /chemin/vers/paysim.csv data/raw/
docker compose up -d --build                  # postgres, mlflow (:5000), api (:8000), airflow (:8080)
docker compose exec airflow airflow dags unpause fraud_bootstrap
docker compose exec airflow airflow dags unpause fraud_daily_lifecycle
docker compose exec airflow airflow dags trigger fraud_bootstrap
docker compose exec airflow airflow dags trigger fraud_daily_lifecycle --conf '{"day": 14}'
curl -X POST localhost:8000/admin/reload
curl -X POST localhost:8000/v1/score -H 'content-type: application/json' \
     -d '{"step": 340, "type": "TRANSFER", "amount": 2500000, "name_dest": "C1234567", "oldbalance_dest": 0}'
```

Sans Airflow : `docker compose run --rm pipeline bootstrap`, puis `... pipeline simulate`.
Cette séquence (amorçage puis jour 14 par Airflow, puis appels API) a été exécutée de bout en bout.

### Tests

```bash
pytest -m "not integration"                                   # unitaires
FRAUDOPS_IT_DATABASE_URL=postgresql://fraud:fraud@localhost:5432/fraud_it pytest -m integration
```

La CI (`.github/workflows/ci.yml`) lance ruff, les tests unitaires, `dbt parse`, le test
d'intégration contre un PostgreSQL de service et le chargement des DAG Airflow.

## Choix de méthode

- **Split chronologique**, aucune donnée future dans l'entraînement ; le test figé ne sert à aucun choix de modèle ou de seuil.
- **Seuils choisis sur la validation**, jamais sur le test, par recherche exhaustive sur deux seuils
  (vérifiée contre une force brute dans les tests).
- **Étiquettes retardées** (J+2, hypothèse) : réentraînement et comparaison n'utilisent que les
  étiquettes disponibles à la date de décision.
- **Variables point-in-time** : l'historique du destinataire s'arrête à J-1, comme ce que l'API
  connaît ; parité offline / online vérifiée par le test d'intégration.
- **Coûts explicites** dans `configs/config.yaml` (vérification 50 u.m., faux blocage 1 000 u.m.,
  perte = montant), plus deux contraintes de gouvernance : capacité de 1 500 vérifications par jour
  et précision des blocages (objectif 50 % ; 80 % exigés sur chaque jour de validation ; 98 % obtenus sur le test, 67 % sur les jours 18-31). Analyse de sensibilité dans le rapport.
- **Promotion** seulement si le challenger réduit le coût d'au moins 5 % sur au moins 3 jours
  étiquetés en shadow.

## Arborescence

```
configs/config.yaml        hypothèses : split, coûts, dérive, réentraînement, promotion
configs/crashtest.yaml     pannes, règles et tirages du crash-test
src/fraudops/              ingest, costs, train, registry, drift, lifecycle, report, api/, crashtest/
dbt/fraud_dbt/             modèles silver / gold, tests génériques et singuliers
airflow/dags/              DAG quotidien + DAG d'amorçage
docker/, docker-compose.yml
tests/                     unitaires, intégration (échantillon PaySim de 12 925 lignes)
scripts/etude_detection/   étude de cinq idées d'amélioration (aucune retenue, voir rapport 4.3)
reports/                   rapport.md, figures/, tables/, drift/ (rapports Evidently), results.json
```

## Limites principales

Données simulées avec des artefacts forts ; coûts hypothétiques ; un seul réentraînement observé sur
le vrai flux ; pannes du crash-test inventées ; délai d'étiquetage optimiste ; compteur de capacité en mémoire dans l'API. Détail dans le rapport,
section 7.
