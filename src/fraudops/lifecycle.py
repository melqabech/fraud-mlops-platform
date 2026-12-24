"""Étapes du cycle de vie quotidien, appelées par la CLI et par le DAG Airflow.

Chronologie d'un jour D (exécuté en fin de journée) :
  1. ingest     : lot de transactions du jour D + étiquettes devenues disponibles (jour D - délai)
  2. dbt        : transformations bronze → silver → gold + tests qualité
  3. score      : champion (décision), challenger (shadow) et baseline v1 (contrefactuel)
  4. drift      : PSI du lot D contre la référence du champion
  5. evaluate   : coût réalisé des modèles sur le jour dont les étiquettes viennent d'arriver
  6. retrain    : nouveau challenger si dérive / ancienneté et aucun challenger en cours
  7. promote    : comparaison champion / challenger sur les jours shadow étiquetés
"""

from __future__ import annotations

import json
import logging
import os
import subprocess

import pandas as pd

from . import db, drift, ingest, registry
from .config import DBT_DIR, REPORTS_DIR, load_config
from .costs import REVIEW, CostParams, cap_reviews, decide, evaluate_decisions
from .train import load_labeled, train_and_register

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- dbt
def run_dbt(day: int | None = None, full_refresh: bool = False, select: str | None = None) -> None:
    cmd = ["dbt", "build", "--profiles-dir", str(DBT_DIR), "--project-dir", str(DBT_DIR)]
    if day is not None:
        cmd += ["--vars", json.dumps({"day": day})]
    if full_refresh:
        cmd.append("--full-refresh")
    if select:
        cmd += ["--select", select]
    env = {**os.environ, "DO_NOT_TRACK": "1"}
    res = subprocess.run(cmd, capture_output=True, text=True, env=env)
    tail = "\n".join(res.stdout.splitlines()[-6:])
    if res.returncode != 0:
        if day is not None:
            db.log_batch(day, "dbt", "failed", 0, {"tail": res.stdout[-4000:]})
        raise RuntimeError(f"dbt build a échoué :\n{res.stdout[-4000:]}")
    warn = [line for line in res.stdout.splitlines() if " WARN " in line and "Done." not in line]
    if day is not None:
        db.log_batch(day, "dbt", "passed", 0, {"warnings": warn[-5:]})
    log.info("dbt OK%s\n%s", f" (jour {day})" if day else "", tail)


# ---------------------------------------------------------------- ingestion
def ingest_day(day: int) -> dict:
    rep = ingest.load_transactions(day)
    n_labels = ingest.load_labels(day)
    return {"n_rows": rep.n_rows, "warnings": rep.warnings, "n_labels": n_labels}


# ---------------------------------------------------------------- scoring
def active_models() -> dict[str, registry.LoadedModel]:
    out = {}
    for alias in (registry.CHAMPION, registry.CHALLENGER, registry.BASELINE):
        m = registry.load_alias(alias)
        if m is not None and m.version not in {x.version for x in out.values()}:
            out[alias] = m
    return out


def score_day(day: int) -> dict:
    feats = db.read_df("select * from gold.fct_scoring_features where day = %s", (day,))
    if feats.empty:
        raise RuntimeError(f"aucune variable gold pour le jour {day}")
    summary = {}
    capacity = load_config()["costs"]["review_capacity_per_day"]
    for role, m in active_models().items():
        s = m.predict(feats)
        raw = decide(s, m.thresholds)
        dec = cap_reviews(raw, feats["tx_id"], capacity)
        out = pd.DataFrame({"tx_id": feats["tx_id"], "day": day, "model_version": m.version,
                            "role": role, "score": s, "decision": dec})
        db.execute("delete from monitoring.predictions where day = %s and model_version = %s", (day, m.version))
        db.copy_df(out, "monitoring.predictions")
        summary[role] = {"version": m.version, **out["decision"].value_counts().to_dict(),
                         "review_overflow": int((raw == REVIEW).sum() - (dec == REVIEW).sum())}
    db.log_batch(day, "score", "done", len(feats), summary)
    return summary


# ---------------------------------------------------------------- dérive
def drift_day(day: int, html: bool = False) -> pd.DataFrame:
    cfg = load_config()
    champ = registry.load_alias(registry.CHAMPION)
    ref = drift.load_reference(champ.run_id)
    cur = db.read_df(
        """select f.*, p.score from gold.fct_scoring_features f
           join monitoring.predictions p on p.tx_id = f.tx_id and p.model_version = %s
           where f.day = %s""", (champ.version, day))
    cols = [c for c in cfg["drift"]["monitored"] if c in ref.columns and c in cur.columns]
    table = drift.psi_table(ref, cur, cols, cfg).assign(day=day, model_version=champ.version)
    db.execute("delete from monitoring.drift_metrics where day = %s and model_version = %s", (day, champ.version))
    db.copy_df(table[["day", "model_version", "feature", "psi", "status"]], "monitoring.drift_metrics")
    if html:
        drift.evidently_report(ref, cur, cols, REPORTS_DIR / "drift" / f"evidently_day_{day:02d}.html")
    log.info("dérive jour %d (champion v%d) :\n%s", day, champ.version, table.to_string(index=False))
    return table


# ---------------------------------------------------------------- évaluation différée
def evaluate_day(day: int) -> pd.DataFrame:
    """Évalue les décisions du jour dont les étiquettes deviennent disponibles aujourd'hui."""
    cfg = load_config()
    tx_day = day - cfg["label_delay_days"]
    cp = CostParams.from_config(cfg)
    df = db.read_df(
        """select p.model_version, p.role, p.decision, f.amount, l.is_fraud
           from monitoring.predictions p
           join gold.fct_scoring_features f using (tx_id)
           join silver.stg_fraud_labels l using (tx_id)
           where p.day = %s""", (tx_day,))
    if df.empty:
        return pd.DataFrame()
    rows = []
    for (version, role), g in df.groupby(["model_version", "role"]):
        m = evaluate_decisions(g["decision"].to_numpy(), g["is_fraud"], g["amount"], cp)
        rows.append({"day": tx_day, "model_version": int(version), "role": role, "evaluated_on": day,
                     **{k: m[k] for k in ("n", "n_fraud", "fraud_amount", "cost", "recall", "amount_recall",
                                          "precision_flagged", "n_review", "n_block", "n_false_block")}})
    out = pd.DataFrame(rows)
    db.execute("delete from monitoring.daily_eval where day = %s", (tx_day,))
    db.copy_df(out, "monitoring.daily_eval")
    return out


# ---------------------------------------------------------------- réentraînement
def retrain_trigger(day: int) -> str | None:
    cfg = load_config()
    if registry.alias_version(registry.CHALLENGER) is not None:
        return None  # un challenger est déjà en shadow
    champ = registry.load_alias(registry.CHAMPION)
    d = db.read_df("select feature, psi, status from monitoring.drift_metrics where day = %s and model_version = %s",
                   (day, champ.version))
    n_alert = int(((d["status"] == "alert") & (d["feature"] != "score")).sum()) if not d.empty else 0
    score_alert = bool(((d["feature"] == "score") & (d["status"] == "alert")).any()) if not d.empty else False
    if n_alert >= cfg["drift"]["min_alert_features"] or score_alert:
        return "drift"
    if day - champ.as_of_day >= cfg["retraining"]["max_champion_age_days"]:
        return "age"
    return None


def training_window(last: int, r: dict) -> list[int]:
    """Les `window_days` derniers jours étiquetés, sans ceux qu'une personne a déclarés faux.

    L'exclusion est manuelle : le PSI ne distingue pas une source en panne d'un vrai changement
    d'activité, et se tromper coûte cher dans les deux sens (rapport, section 8).
    """
    bad = set(r.get("excluded_days") or [])
    return [d for d in range(last, 0, -1) if d not in bad][: r["window_days"]][::-1]


def retrain(day: int, force_reason: str | None = None) -> dict | None:
    cfg = load_config()
    reason = force_reason or retrain_trigger(day)
    if reason is None:
        log.info("jour %d : pas de réentraînement", day)
        return None
    r = cfg["retraining"]
    last = day - cfg["label_delay_days"]
    window = training_window(last, r)
    data = load_labeled(window[0], last, as_of_day=day)
    data = data[data["day"].isin(window)]
    valid_from = window[-r["valid_last_days"]]
    train, valid = data[data["day"] < valid_from], data[data["day"] >= valid_from]
    if valid["is_fraud"].sum() < 20 or train["is_fraud"].sum() < 50:
        log.warning("jour %d : trop peu de fraudes étiquetées pour réentraîner", day)
        return None
    res = train_and_register(train, valid, as_of_day=day, reason=reason,
                             day_balanced=r["day_balanced_weights"], cfg=cfg)
    registry.set_alias(registry.CHALLENGER, res["version"])
    db.log_event(day, "challenger_registered", res["version"],
                 {"reason": reason, "train_days": res["info"]["train_days"], "valid_days": res["info"]["valid_days"],
                  "thresholds": res["thresholds"], "valid_pr_auc": res["metrics"]["valid_pr_auc"]})
    return res


# ---------------------------------------------------------------- promotion
def compare_and_promote(day: int) -> dict | None:
    cfg = load_config()
    champ_v = registry.alias_version(registry.CHAMPION)
    chall_v = registry.alias_version(registry.CHALLENGER)
    if chall_v is None:
        return None
    ev = db.read_df("select day, model_version, cost, recall, n_review, n_block from monitoring.daily_eval "
                    "where model_version in (%s, %s)", (champ_v, chall_v))
    piv = ev.pivot_table(index="day", columns="model_version", values="cost")
    piv = piv.dropna() if {champ_v, chall_v} <= set(piv.columns) else piv.iloc[0:0]
    if len(piv) < cfg["promotion"]["min_shadow_days"]:
        log.info("jour %d : challenger v%d en shadow (%d jour(s) étiqueté(s))", day, chall_v, len(piv))
        return None
    c_champ, c_chall = float(piv[champ_v].sum()), float(piv[chall_v].sum())
    gain = 1 - c_chall / c_champ if c_champ > 0 else 0.0
    details = {"shadow_days": [int(x) for x in piv.index], "cost_champion": c_champ, "cost_challenger": c_chall,
               "relative_gain": gain, "champion_version": champ_v}
    if gain >= cfg["promotion"]["min_relative_gain"]:
        registry.set_alias(registry.CHAMPION, chall_v)
        registry.delete_alias(registry.CHALLENGER)
        db.log_event(day, "promoted", chall_v, details)
        decision = "promoted"
    else:
        registry.delete_alias(registry.CHALLENGER)
        db.log_event(day, "rejected", chall_v, details)
        decision = "rejected"
    log.info("jour %d : challenger v%d %s (gain %.1f %%)", day, chall_v, decision, 100 * gain)
    return {"decision": decision, **details}


# ---------------------------------------------------------------- orchestration
def run_day(day: int, html_drift: bool = False) -> None:
    ingest_day(day)
    run_dbt(day=day)
    score_day(day)
    drift_day(day, html=html_drift)
    evaluate_day(day)
    compare_and_promote(day)   # décision d'abord : libère la place si le challenger est tranché
    retrain(day)


def bootstrap() -> dict:
    """Amorçage historique : jours 1..bootstrap_day, champion v1 entraîné et déployé."""
    cfg = load_config()
    s = cfg["split"]
    b = s["bootstrap_day"]
    db.init_schema()
    ingest.prepare_landing()
    for d in range(1, b + 1):
        ingest.load_transactions(d)
    ingest.load_all_labels_until(b)
    run_dbt(full_refresh=True)
    data = load_labeled(s["train_days"][0], s["valid_days"][1], as_of_day=b)
    train = data[data["day"].between(*s["train_days"])]
    valid = data[data["day"].between(*s["valid_days"])]
    res = train_and_register(train, valid, as_of_day=b, reason="bootstrap", cfg=cfg)
    registry.set_alias(registry.CHAMPION, res["version"])
    registry.set_alias(registry.BASELINE, res["version"])
    db.log_event(b, "champion_deployed", res["version"], {"thresholds": res["thresholds"], **res["info"]})
    # les jours déjà chargés mais pas encore étiquetés sont scorés comme en production
    for d in range(s["valid_days"][1] + 1, b + 1):
        score_day(d)
    return res


def simulate(day_from: int | None = None, day_to: int | None = None, html_days: tuple[int, ...] = ()) -> None:
    s = load_config()["split"]
    for d in range((day_from or s["stream_start_day"]), (day_to or s["stream_end_day"]) + 1):
        log.info("=================== JOUR %d ===================", d)
        try:
            run_day(d, html_drift=d in html_days)
        except ingest.DataContractError as e:
            log.error("jour %d mis en quarantaine : %s", d, e)
