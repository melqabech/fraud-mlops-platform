"""Construction des variables en ligne : même définition que gold.fct_scoring_features.

L'historique du destinataire vient de gold.dest_profile (état après le dernier lot
chargé), soit l'historique « J-1 » d'une transaction du jour J : parité offline/online,
vérifiée par tests/test_integration.py::test_online_offline_parity.
"""

from __future__ import annotations

import math

SCOPE_TYPES = {"TRANSFER", "CASH_OUT"}
EMPTY_PROFILE = {"dest_n_tx_prev": 0, "dest_amount_prev": 0.0, "dest_days_active_prev": 0}


def hour_of_day(step: int, steps_per_day: int = 24) -> int:
    return (step - 1) % steps_per_day


def build_features(tx: dict, profile: dict | None) -> dict:
    p = profile or EMPTY_PROFILE
    amount = float(tx["amount"])
    oldbalance_org = float(tx.get("oldbalance_org") or 0.0)
    return {
        "is_transfer": int(tx["type"] == "TRANSFER"),
        "amount": amount,
        "log_amount": math.log1p(amount),
        "hour_of_day": hour_of_day(int(tx["step"])),
        "oldbalance_dest": float(tx["oldbalance_dest"]),
        "dest_balance_zero": int(float(tx["oldbalance_dest"]) == 0),
        "dest_n_tx_prev": int(p["dest_n_tx_prev"]),
        "dest_amount_prev": float(p["dest_amount_prev"]),
        "dest_days_active_prev": int(p["dest_days_active_prev"]),
        "dest_is_new": int(int(p["dest_n_tx_prev"]) == 0),
        "oldbalance_org": oldbalance_org,
        "org_balance_zero": int(oldbalance_org == 0),
        "amount_to_balance": amount / oldbalance_org if oldbalance_org else float("nan"),
    }
