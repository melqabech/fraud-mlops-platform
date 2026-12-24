"""Coût métier et choix des deux seuils (accepter / vérifier / bloquer).

Décision pour un score s et deux seuils t_verify <= t_block :
    bloquer   si s >= t_block
    vérifier  si t_verify <= s < t_block
    accepter  sinon

Coût d'une transaction (hypothèses dans configs/config.yaml) :
    accepter : fraude -> montant x fraud_loss_rate ; légitime -> 0
    vérifier : review_cost + (fraude -> montant x fraud_loss_rate x (1 - review_catch_rate))
    bloquer  : fraude -> 0 ; légitime -> false_block_cost
Contraintes (gouvernance) :
    - nombre moyen de vérifications par jour <= review_capacity_per_day ;
    - un blocage automatique doit être justifié : objectif de précision min_block_precision ;
      pour le tenir sur des jours nouveaux, on exige valid_block_precision (plus strict) sur
      CHAQUE jour de validation, et non en moyenne
      (sans elle, comme les montants fraudés écrasent les autres coûts, l'optimum bloquerait
      des milliers de clients légitimes par jour).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

ACCEPT, REVIEW, BLOCK = "accepter", "verifier", "bloquer"


@dataclass(frozen=True)
class CostParams:
    fraud_loss_rate: float
    review_cost: float
    review_catch_rate: float
    false_block_cost: float
    review_capacity_per_day: float
    min_block_precision: float = 0.5
    valid_block_precision: float = 0.8

    @classmethod
    def from_config(cls, cfg: dict, **overrides) -> CostParams:
        return cls(**{**cfg["costs"], **overrides})


@dataclass(frozen=True)
class Thresholds:
    t_verify: float
    t_block: float

    def as_dict(self) -> dict:
        return asdict(self)


def decide(scores, th: Thresholds) -> np.ndarray:
    s = np.asarray(scores, dtype=float)
    out = np.full(s.shape, ACCEPT, dtype=object)
    out[s >= th.t_verify] = REVIEW
    out[s >= th.t_block] = BLOCK
    return out


def cap_reviews(decisions, arrival_order, capacity: float) -> np.ndarray:
    """File de vérification plafonnée (une journée).

    Les seuils sont fixés sur le score ; si le volume ou le taux d'alertes change, ils peuvent
    demander plus de vérifications que l'équipe ne peut en traiter. Au-delà de la capacité,
    dans l'ordre d'arrivée (comme un compteur temps réel), la demande n'est pas traitée et
    la transaction passe : elle est comptée comme acceptée.
    """
    d = np.asarray(decisions, dtype=object).copy()
    order = np.argsort(np.asarray(arrival_order), kind="stable")
    is_rev = d[order] == REVIEW
    overflow = order[is_rev & (np.cumsum(is_rev) > capacity)]
    d[overflow] = ACCEPT
    return d


def decide_capped(scores, th: Thresholds, days, arrival_order, capacity: float) -> np.ndarray:
    """decide() puis plafonnement de la file de vérification, jour par jour."""
    d = decide(scores, th)
    days = np.asarray(days)
    arrival_order = np.asarray(arrival_order)
    for day in np.unique(days):
        m = days == day
        d[m] = cap_reviews(d[m], arrival_order[m], capacity)
    return d


def transaction_costs(decisions, y, amount, cp: CostParams) -> np.ndarray:
    d = np.asarray(decisions)
    y = np.asarray(y, dtype=float)
    a = np.asarray(amount, dtype=float)
    loss = y * a * cp.fraud_loss_rate
    return np.select(
        [d == ACCEPT, d == REVIEW, d == BLOCK],
        [loss, cp.review_cost + loss * (1 - cp.review_catch_rate), (1 - y) * cp.false_block_cost],
    )


def evaluate_decisions(decisions, y, amount, cp: CostParams, n_days: int = 1) -> dict:
    d = np.asarray(decisions)
    y = np.asarray(y, dtype=int)
    a = np.asarray(amount, dtype=float)
    flagged = d != ACCEPT
    fraud_amount = float((a * y).sum())
    intercepted = float((a * y * (d == BLOCK)).sum() + cp.review_catch_rate * (a * y * (d == REVIEW)).sum())
    n_fraud = int(y.sum())
    return {
        "n": int(len(y)),
        "n_fraud": n_fraud,
        "fraud_amount": fraud_amount,
        "cost": float(transaction_costs(d, y, a, cp).sum()),
        "cost_no_model": fraud_amount * cp.fraud_loss_rate,
        "recall": float((flagged & (y == 1)).sum() / n_fraud) if n_fraud else float("nan"),
        "amount_recall": intercepted / fraud_amount if fraud_amount else float("nan"),
        "precision_flagged": float((flagged & (y == 1)).sum() / flagged.sum()) if flagged.sum() else float("nan"),
        "n_review": int((d == REVIEW).sum()),
        "n_block": int((d == BLOCK).sum()),
        "n_false_block": int(((d == BLOCK) & (y == 0)).sum()),
        "reviews_per_day": float((d == REVIEW).sum() / max(n_days, 1)),
    }


def optimise_thresholds(scores, y, amount, cp: CostParams, n_days: int,
                        grid_size: int = 300, days=None) -> tuple[Thresholds, dict]:
    """Recherche exhaustive des deux seuils sur une grille de quantiles du score.

    À utiliser uniquement sur des données de validation (jamais de test).
    `days` : jour de chaque transaction ; la précision des blocages est exigée jour par jour
    (sans `days`, toutes les transactions forment un seul jour).
    Coût total calculé en O(1) par couple grâce à des sommes cumulées sur les
    transactions triées par score décroissant.
    """
    s = np.asarray(scores, dtype=float)
    y = np.asarray(y, dtype=float)
    a = np.asarray(amount, dtype=float)
    order = np.argsort(-s, kind="stable")
    s_sorted, y_s, a_s = s[order], y[order], a[order]
    loss = y_s * a_s * cp.fraud_loss_rate
    zero = np.zeros(1)
    cum_loss = np.concatenate([zero, np.cumsum(loss)])
    cum_fb = np.concatenate([zero, np.cumsum((1 - y_s) * cp.false_block_cost)])
    total_loss = cum_loss[-1]

    # seuils candidats : quantiles hauts du score (là où se jouent les décisions) + infini
    qs = np.unique(np.concatenate([np.linspace(0.90, 1.0, grid_size // 2), np.linspace(0.0, 0.90, grid_size // 2)]))
    # queue plus fine : le seuil de blocage se joue sur quelques centaines de transactions
    tail = 1 - np.geomspace(1e-5, 0.02, grid_size // 2)
    cand = np.unique(np.quantile(s, np.concatenate([qs, tail])))
    cand = np.concatenate([cand, [np.inf]])
    # k(c) = nb de transactions avec score >= c (scores triés décroissants)
    k = np.searchsorted(-s_sorted, -cand, side="right")

    kb = k[:, None]            # lignes : seuil de blocage
    kv = k[None, :]            # colonnes : seuil de vérification
    valid = (cand[None, :] <= cand[:, None])
    n_rev = kv - kb
    cost = (cum_fb[kb] + cp.review_cost * n_rev + (cum_loss[kv] - cum_loss[kb]) * (1 - cp.review_catch_rate)
            + (total_loss - cum_loss[kv]))
    days_s = np.zeros(len(s), dtype=int) if days is None else np.asarray(days)[order]
    block_ok = np.ones(len(k), dtype=bool)
    for day in np.unique(days_s):
        m = days_s == day
        n_b = np.concatenate([zero, np.cumsum(m)])[k]
        n_tp = np.concatenate([zero, np.cumsum(y_s * m)])[k]
        block_ok &= n_tp >= cp.valid_block_precision * n_b - 1e-9
    feasible = (valid & (n_rev / max(n_days, 1) <= cp.review_capacity_per_day)
                & block_ok[:, None])
    cost = np.where(feasible, cost, np.inf)
    ib, iv = np.unravel_index(np.argmin(cost), cost.shape)
    th = Thresholds(t_verify=float(cand[iv]), t_block=float(cand[ib]))
    metrics = evaluate_decisions(decide(s, th), y, a, cp, n_days)
    return th, metrics
