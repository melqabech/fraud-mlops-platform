"""Ingestion par lots : zone d'atterrissage → contrat de données → bronze (PostgreSQL).

PaySim est un fichier unique ; on le découpe en un lot de transactions par jour
(24 pas horaires) et, séparément, en un lot d'étiquettes par jour. Les étiquettes
d'un jour D ne sont chargées qu'au jour D + `label_delay_days`, comme dans la réalité
où la fraude n'est confirmée qu'après réclamation du client.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import db
from .config import load_config, path

log = logging.getLogger(__name__)

RAW_RENAME = {
    "step": "step", "type": "type", "amount": "amount", "nameOrig": "name_orig",
    "oldbalanceOrg": "oldbalance_org", "newbalanceOrig": "newbalance_orig",
    "nameDest": "name_dest", "oldbalanceDest": "oldbalance_dest",
    "newbalanceDest": "newbalance_dest", "isFraud": "is_fraud", "isFlaggedFraud": "is_flagged_fraud",
}
TX_COLUMNS = ["tx_id", "step", "type", "amount", "name_orig", "oldbalance_org", "newbalance_orig",
              "name_dest", "oldbalance_dest", "newbalance_dest", "is_flagged_fraud"]
KNOWN_TYPES = {"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"}
NUMERIC = ["amount", "oldbalance_org", "newbalance_orig", "oldbalance_dest", "newbalance_dest"]


class DataContractError(Exception):
    """Lot refusé : il est mis en quarantaine et n'atteint pas l'entrepôt."""


@dataclass
class ContractReport:
    day: int
    n_rows: int
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def day_of_step(step):
    spd = load_config()["data"]["steps_per_day"]
    return (np.asarray(step) - 1) // spd + 1


def landing_paths(day: int) -> tuple[Path, Path]:
    base = path(load_config()["data"]["landing_dir"])
    return base / "transactions" / f"day_{day:03d}.parquet", base / "labels" / f"day_{day:03d}.parquet"


def prepare_landing(raw_csv: str | None = None, force: bool = False) -> int:
    """Découpe le CSV PaySim en lots quotidiens (transactions sans étiquette + étiquettes)."""
    cfg = load_config()
    tx_dir = path(cfg["data"]["landing_dir"]) / "transactions"
    if tx_dir.exists() and any(tx_dir.glob("*.parquet")) and not force:
        log.info("Zone d'atterrissage déjà préparée (%s)", tx_dir)
        return len(list(tx_dir.glob("*.parquet")))
    df = pd.read_csv(path(raw_csv or cfg["data"]["raw_csv"])).rename(columns=RAW_RENAME)
    df.insert(0, "tx_id", np.arange(1, len(df) + 1, dtype=np.int64))  # identifiant stable = n° de ligne
    df["day"] = day_of_step(df["step"])
    (path(cfg["data"]["landing_dir"]) / "transactions").mkdir(parents=True, exist_ok=True)
    (path(cfg["data"]["landing_dir"]) / "labels").mkdir(parents=True, exist_ok=True)
    for day, g in df.groupby("day"):
        tx_path, lab_path = landing_paths(int(day))
        g[TX_COLUMNS].to_parquet(tx_path, index=False)
        g[["tx_id", "is_fraud"]].assign(tx_day=int(day)).to_parquet(lab_path, index=False)
    n_days = df["day"].nunique()
    log.info("%d lots quotidiens écrits", n_days)
    return n_days


def check_contract(df: pd.DataFrame, day: int) -> ContractReport:
    """Contrat de données du lot brut. Toute erreur rend le lot inutilisable."""
    cfg = load_config()
    rep = ContractReport(day=day, n_rows=len(df))
    missing = [c for c in TX_COLUMNS if c not in df.columns]
    if missing:
        rep.errors.append(f"colonnes manquantes : {missing}")
        return rep
    if df.empty:
        rep.errors.append("lot vide")
        return rep
    nulls = df[TX_COLUMNS].isna().sum()
    if nulls.any():
        rep.errors.append(f"valeurs manquantes : {nulls[nulls > 0].to_dict()}")
    for c in NUMERIC:
        vals = pd.to_numeric(df[c], errors="coerce")
        if vals.isna().any():
            rep.errors.append(f"{c} : valeurs non numériques")
        elif (vals < 0).any():
            rep.errors.append(f"{c} : {(vals < 0).sum()} valeurs négatives")
    unknown = set(df["type"].dropna().unique()) - KNOWN_TYPES
    if unknown:
        rep.errors.append(f"types inconnus : {sorted(unknown)}")
    days = set(day_of_step(df["step"]).tolist())
    if days != {day}:
        rep.errors.append(f"pas horaires hors du jour {day} : jours trouvés {sorted(days)[:5]}")
    if df["tx_id"].duplicated().any():
        rep.errors.append(f"{df['tx_id'].duplicated().sum()} identifiants dupliqués")
    hours = df["step"].nunique()
    if hours < cfg["quality"]["min_hours_per_batch"]:
        rep.errors.append(f"lot incomplet : {hours} heures couvertes < {cfg['quality']['min_hours_per_batch']}")
    elif hours < cfg["data"]["steps_per_day"]:
        rep.warnings.append(f"{hours} heures couvertes sur {cfg['data']['steps_per_day']}")
    return rep


def quarantine(df: pd.DataFrame, rep: ContractReport) -> Path:
    qdir = path(load_config()["data"]["quarantine_dir"])
    qdir.mkdir(parents=True, exist_ok=True)
    out = qdir / f"day_{rep.day:03d}.parquet"
    df.to_parquet(out, index=False)
    (qdir / f"day_{rep.day:03d}.json").write_text(json.dumps(rep.__dict__, ensure_ascii=False, indent=2))
    return out


def load_transactions(day: int, df: pd.DataFrame | None = None) -> ContractReport:
    """Charge le lot de transactions du jour `day` dans bronze (idempotent)."""
    if df is None:
        df = pd.read_parquet(landing_paths(day)[0])
    rep = check_contract(df, day)
    if not rep.ok:
        quarantine(df, rep)
        db.log_batch(day, "contract", "rejected", len(df), {"errors": rep.errors})
        raise DataContractError(f"lot du jour {day} refusé : {rep.errors}")
    out = df[TX_COLUMNS].copy()
    out["batch_day"] = day
    db.execute("delete from bronze.raw_transactions where batch_day = %s", (day,))
    n = db.copy_df(out, "bronze.raw_transactions")
    db.execute("analyze bronze.raw_transactions")  # statistiques à jour : sinon plans de requête dégénérés
    db.log_batch(day, "contract", "accepted", n, {"warnings": rep.warnings})
    log.info("jour %d : %d transactions chargées en bronze", day, n)
    return rep


def load_labels(available_day: int) -> int:
    """Charge les étiquettes qui deviennent disponibles au jour `available_day`."""
    delay = load_config()["label_delay_days"]
    tx_day = available_day - delay
    if tx_day < 1:
        return 0
    lab_path = landing_paths(tx_day)[1]
    if not lab_path.exists():
        return 0
    lab = pd.read_parquet(lab_path)[["tx_id", "is_fraud", "tx_day"]]
    lab["available_day"] = available_day
    db.execute("delete from bronze.raw_fraud_labels where tx_day = %s", (tx_day,))
    n = db.copy_df(lab, "bronze.raw_fraud_labels")
    db.execute("analyze bronze.raw_fraud_labels")
    db.log_batch(available_day, "labels", "loaded", n, {"tx_day": tx_day})
    return n


def load_all_labels_until(day: int) -> int:
    """Charge toutes les étiquettes disponibles à la date `day` (amorçage)."""
    return sum(load_labels(d) for d in range(1, day + 1))
