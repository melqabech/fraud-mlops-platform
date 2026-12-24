import numpy as np
import pytest

from fraudops.costs import (
    ACCEPT,
    BLOCK,
    REVIEW,
    CostParams,
    Thresholds,
    cap_reviews,
    decide,
    decide_capped,
    evaluate_decisions,
    optimise_thresholds,
    transaction_costs,
)

CP = CostParams(fraud_loss_rate=1.0, review_cost=50, review_catch_rate=0.9, false_block_cost=1000,
                review_capacity_per_day=10, min_block_precision=0.5, valid_block_precision=0.6)


def test_decide_boundaries():
    d = decide([0.1, 0.5, 0.8, 0.9], Thresholds(0.5, 0.9))
    assert list(d) == [ACCEPT, REVIEW, REVIEW, BLOCK]


def test_transaction_costs_each_case():
    d = np.array([ACCEPT, ACCEPT, REVIEW, REVIEW, BLOCK, BLOCK])
    y = np.array([1, 0, 1, 0, 1, 0])
    a = np.array([1000.0] * 6)
    c = transaction_costs(d, y, a, CP)
    assert c.tolist() == pytest.approx([1000, 0, 50 + 100, 50, 0, 1000])


def _brute_force(s, y, a, cp, cands):
    best = np.inf
    for tb in cands:
        for tv in cands[cands <= tb]:
            d = decide(s, Thresholds(tv, tb))
            n_b = (d == BLOCK).sum()
            prec = ((d == BLOCK) & (y == 1)).sum() / n_b if n_b else 1.0
            if (d == REVIEW).sum() <= cp.review_capacity_per_day and prec >= cp.valid_block_precision:
                best = min(best, transaction_costs(d, y, a, cp).sum())
    return best


def test_optimiser_matches_brute_force_and_respects_constraints():
    rng = np.random.default_rng(1)
    n = 400
    y = (rng.random(n) < 0.05).astype(int)
    s = np.clip(0.3 * y + rng.random(n) * 0.7, 0, 1)
    a = rng.lognormal(8, 1, n)
    th, m = optimise_thresholds(s, y, a, CP, n_days=1, grid_size=30)
    qs = np.unique(np.concatenate([np.linspace(0.9, 1, 15), np.linspace(0, 0.9, 15)]))
    tail = 1 - np.geomspace(1e-5, 0.02, 15)
    cands = np.concatenate([np.unique(np.quantile(s, np.concatenate([qs, tail]))), [np.inf]])
    assert m["cost"] == pytest.approx(_brute_force(s, y, a, CP, cands))
    assert m["n_review"] <= CP.review_capacity_per_day
    if m["n_block"]:
        assert (m["n_block"] - m["n_false_block"]) / m["n_block"] >= CP.valid_block_precision
    assert th.t_verify <= th.t_block


def test_evaluate_decisions_metrics():
    d = np.array([BLOCK, REVIEW, ACCEPT, ACCEPT])
    y = np.array([1, 1, 1, 0])
    a = np.array([100.0, 100.0, 100.0, 50.0])
    m = evaluate_decisions(d, y, a, CP)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["amount_recall"] == pytest.approx((100 + 0.9 * 100) / 300)
    assert m["cost_no_model"] == pytest.approx(300)


def test_cap_reviews_keeps_arrival_order_and_other_decisions():
    d = np.array([REVIEW, BLOCK, REVIEW, REVIEW, ACCEPT])
    out = cap_reviews(d, arrival_order=[5, 1, 2, 3, 4], capacity=2)
    # ordre d'arrivée : idx2, idx3 passent en vérification ; idx0 (arrivé en dernier) déborde
    assert list(out) == [ACCEPT, BLOCK, REVIEW, REVIEW, ACCEPT]


def test_decide_capped_resets_each_day():
    s = np.array([0.6] * 4)
    out = decide_capped(s, Thresholds(0.5, 0.9), days=[1, 1, 2, 2], arrival_order=[1, 2, 3, 4], capacity=1)
    assert list(out) == [REVIEW, ACCEPT, REVIEW, ACCEPT]


def test_block_precision_is_required_on_each_validation_day():
    # bloquer jusqu'à 0,7 donne 78 % de précision en moyenne, mais 14 % seulement le jour 2
    s = np.concatenate([np.full(100, 0.7), np.full(30, 0.8), np.full(5, 0.95), np.full(500, 0.1)])
    y = np.concatenate([np.ones(100), np.zeros(30), np.ones(5), np.zeros(500)]).astype(int)
    days = np.concatenate([np.ones(100), np.full(30, 2), np.full(5, 2), np.ones(500)]).astype(int)
    a = np.full(len(s), 1e6)
    cp = CostParams(1.0, 50, 0.0, 1, 0, 0.5, 0.6)  # aucune vérification possible : seul le blocage compte
    th, _ = optimise_thresholds(s, y, a, cp, n_days=2, days=days)
    assert th.t_block > 0.8
    pooled, _ = optimise_thresholds(s, y, a, cp, n_days=2)  # la moyenne seule laisserait passer
    assert pooled.t_block <= 0.7
    d = decide(s, th)
    for day in (1, 2):
        blocked = (d == BLOCK) & (days == day)
        assert not blocked.any() or y[blocked].mean() >= 0.6
