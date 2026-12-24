"""Test d'intégration de bout en bout sur un échantillon PaySim (jours 1-3).

Nécessite une base PostgreSQL JETABLE (les schémas sont supprimés) :
    FRAUDOPS_IT_DATABASE_URL=postgresql://fraud:fraud@localhost:5432/fraud_it pytest -m integration
Couvre : contrat de données + quarantaine, dbt build (tests qualité), parité des variables
offline / online, entraînement + registre MLflow, scoring champion, PSI.
"""

import os
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import pytest
import yaml

IT_URL = os.environ.get("FRAUDOPS_IT_DATABASE_URL")
pytestmark = [pytest.mark.integration,
              pytest.mark.skipif(not IT_URL, reason="FRAUDOPS_IT_DATABASE_URL non défini")]
FIXTURE = Path(__file__).parent / "fixtures" / "paysim_sample.csv.gz"


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    from fraudops import config

    tmp = tmp_path_factory.mktemp("it")
    cfg = yaml.safe_load(config.CONFIG_PATH.read_text(encoding="utf-8"))
    cfg["data"].update(raw_csv=str(FIXTURE), landing_dir=str(tmp / "landing"), quarantine_dir=str(tmp / "quarantine"))
    cfg["model"]["lgbm"].update(n_estimators=200)
    cfg["model"]["registered_name"] = "fraud-paysim-it"
    cfg_path = tmp / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")

    u = urlparse(IT_URL)
    mp = pytest.MonkeyPatch()
    mp.setattr(config, "CONFIG_PATH", cfg_path)
    config.load_config.cache_clear()
    mp.setenv("DATABASE_URL", IT_URL)
    mp.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp / 'mlflow.db'}")
    for k, v in {"PGHOST": u.hostname, "PGPORT": str(u.port or 5432), "PGUSER": u.username,
                 "PGPASSWORD": u.password or "", "PGDATABASE": u.path.lstrip("/")}.items():
        mp.setenv(k, v)

    from fraudops import db

    db.execute("drop schema if exists bronze, silver, gold, monitoring cascade")
    db.init_schema()
    yield cfg
    mp.undo()
    config.load_config.cache_clear()


def test_end_to_end(env):
    from fraudops import db, ingest, lifecycle, registry
    from fraudops.online_features import build_features
    from fraudops.train import load_labeled, train_and_register

    assert ingest.prepare_landing() == 3

    # 1) contrat de données : un lot corrompu est refusé et mis en quarantaine
    bad = pd.read_parquet(ingest.landing_paths(2)[0]).assign(amount=-1.0)
    with pytest.raises(ingest.DataContractError):
        ingest.load_transactions(2, bad)
    assert Path(env["data"]["quarantine_dir"], "day_002.json").exists()

    # 2) jours 1-2 + étiquettes + dbt (tous les tests qualité doivent passer)
    for d in (1, 2):
        ingest.load_transactions(d)
    ingest.load_all_labels_until(4)
    lifecycle.run_dbt(full_refresh=True)
    n_scope = db.read_df("select count(*) n from silver.stg_transactions where in_scope")["n"][0]
    n_gold = db.read_df("select count(*) n from gold.fct_scoring_features")["n"][0]
    assert n_scope == n_gold > 0

    # 3) parité offline / online : profil lu AVANT le lot du jour 3 = historique J-1
    tx3 = pd.read_parquet(ingest.landing_paths(3)[0])
    tx3 = tx3[tx3["type"].isin(["TRANSFER", "CASH_OUT"])].head(300)
    profiles = db.read_df("select * from gold.dest_profile where name_dest = any(%s)", (list(tx3["name_dest"]),))
    prof = profiles.set_index("name_dest").to_dict("index")
    online = pd.DataFrame([{"tx_id": r.tx_id, **build_features(r._asdict(), prof.get(r.name_dest))}
                           for r in tx3.itertuples(index=False)])
    ingest.load_transactions(3)
    lifecycle.run_dbt(day=3)
    offline = db.read_df("select * from gold.fct_scoring_features where tx_id = any(%s)", (list(tx3["tx_id"]),))
    merged = online.merge(offline, on="tx_id", suffixes=("_on", "_off"))
    assert len(merged) == len(tx3)
    for col in ("is_transfer", "amount", "log_amount", "hour_of_day", "oldbalance_dest", "dest_balance_zero",
                "dest_n_tx_prev", "dest_amount_prev", "dest_days_active_prev", "dest_is_new"):
        pd.testing.assert_series_equal(merged[f"{col}_on"].astype(float), merged[f"{col}_off"].astype(float),
                                       check_names=False, rtol=1e-9)

    # 4) entraînement + registre + scoring + dérive
    data = load_labeled(1, 2, as_of_day=4)
    res = train_and_register(data[data["day"] == 1], data[data["day"] == 2], as_of_day=4, reason="it")
    registry.set_alias(registry.CHAMPION, res["version"])
    registry.load_version.cache_clear()
    summary = lifecycle.score_day(3)
    assert summary["champion"]["version"] == res["version"]
    psi = lifecycle.drift_day(3)
    assert set(psi["feature"]) >= {"amount", "score"}
