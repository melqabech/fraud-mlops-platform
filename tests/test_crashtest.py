"""Crash-test : flux sans doublon, pannes bien délimitées, règles qui ne trichent pas avec le temps."""

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from fraudops.config import load_config
from fraudops.costs import REVIEW, Thresholds, decide
from fraudops.crashtest import data as D
from fraudops.crashtest import engine as E

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def ct():
    return yaml.safe_load((ROOT / "configs" / "crashtest.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def gold():
    """Petit PaySim synthétique : fraudes de gros montant, la nuit, vers des comptes neufs."""
    rng, rows = np.random.default_rng(0), []
    for day in range(1, 32):
        n = 1500
        y = (rng.random(n) < 0.06).astype(int)
        amount = np.where(y == 1, rng.lognormal(13, 0.7, n), rng.lognormal(11, 0.9, n))
        hour = np.where(y == 1, rng.integers(0, 24, n), rng.integers(9, 21, n))
        prev = np.where(y == 1, rng.poisson(0.5, n), rng.poisson(6, n)).astype(float)
        bal = rng.lognormal(12, 1, n) * (rng.random(n) < 0.7)
        rows.append(pd.DataFrame({
            "day": day, "step": (day - 1) * 24 + hour + 1, "hour_of_day": hour, "is_transfer": rng.integers(0, 2, n),
            "amount": amount, "log_amount": np.log1p(amount), "oldbalance_dest": bal,
            "dest_balance_zero": (bal == 0).astype(int), "dest_n_tx_prev": prev, "dest_amount_prev": prev * 1e5,
            "dest_days_active_prev": np.minimum(prev, day), "dest_is_new": (prev == 0).astype(int), "is_fraud": y}))
    df = pd.concat(rows, ignore_index=True)
    df.insert(0, "tx_id", np.arange(1, len(df) + 1))
    return df


@pytest.fixture(scope="module")
def models(gold, ct):
    return E.bootstrap(gold, E.Settings(load_config(), ct), n_jobs=2)


def test_stream_has_no_duplicate_transaction(gold, ct):
    days = D.make_stream(gold, ct, 3)
    ids = pd.concat(days.values())["tx_id"]
    assert ids.is_unique and max(days) == 30 and min(days) == -6
    assert set(pd.concat([days[d] for d in range(1, 31)])["source_day"]) == set(range(12, 18))
    assert set(pd.concat([days[d] for d in range(-6, 1)])["source_day"]) <= set(range(8, 12))


@pytest.mark.parametrize("name", ["temoin", "unite", "historique", "solde", "heure", "horaires", "fractionnement",
                                  "attaque", "effondrement"])
def test_failure_only_changes_its_period_and_never_true_losses(gold, ct, name):
    base = D.make_stream(gold, ct, 1)
    out = D.inject(base, name, gold, ct, 1)
    for d in (0, 5):
        pd.testing.assert_frame_equal(out[d], base[d])

    def loss(g):
        return (g["true_amount"] * g["is_fraud"]).sum()

    if name != "attaque":
        assert all(loss(out[d]) == pytest.approx(loss(base[d])) for d in range(1, 31))
    else:
        assert out[10]["is_fraud"].sum() == 3 * base[10]["is_fraud"].sum()
    if ct["failures"][name]["famille"] == "donnees":      # la source est réparée au jour 16
        cols = ["amount", "hour_of_day", "oldbalance_dest", "dest_n_tx_prev"]
        a, b = (x[20].sort_values("tx_id")[cols].to_numpy() for x in (out, base))
        np.testing.assert_allclose(a, b)
        a, b = (x[15].sort_values("tx_id")[cols].to_numpy() for x in (out, base))
        assert not np.allclose(a, b)


def test_retraining_only_uses_labels_already_received(gold, ct, models, monkeypatch):
    """Au jour J, l'apprentissage s'arrête à J - délai ; la nouvelle règle écarte les jours en panne."""
    st = E.Settings(load_config(), ct, label_delay=2)
    days = D.inject(D.make_stream(gold, ct, 2), "unite", gold, ct, 2)
    seen = []
    real = E.fit

    def spy(train, valid, features, st_, name, born, *a, **k):
        seen.append((born, sorted(set(train["day"]) | set(valid["day"]))))
        return real(train, valid, features, st_, name, born, *a, **k)

    monkeypatch.setattr(E, "fit", spy)
    _, ev = E.run(days, models, ct["policies"]["actuelle"], st)
    assert seen and all(max(w) <= born - 2 for born, w in seen)
    assert any(set(w) & set(range(6, 16)) for _, w in seen)       # la règle actuelle réapprend sur la panne
    seen.clear()
    _, ev = E.run(days, models, ct["policies"]["nouvelle"], st)
    down = {e["jour"] for e in ev if e["evenement"] == "secours"}
    assert down and all(not set(w) & set(range(6, 16)) for _, w in seen)


def test_frozen_policy_never_changes_model(gold, ct, models):
    days = D.inject(D.make_stream(gold, ct, 2), "temoin", gold, ct, 2)
    rows, ev = E.run(days, models, ct["policies"]["figee"], E.Settings(load_config(), ct))
    assert set(rows["modele"]) == {"v1"} and len(rows) == 30
    assert not [e for e in ev if e["evenement"] in ("reentrainement", "promotion", "secours")]


def test_capacity_is_scaled_and_respected(gold, ct, models):
    c2 = copy.deepcopy(ct)
    st = E.Settings(load_config(), c2)
    assert st.cp.review_capacity_per_day == 300
    days = D.inject(D.make_stream(gold, ct, 2), "attaque", gold, ct, 2)
    rows, _ = E.run(days, models, ct["policies"]["nouvelle"], st)
    assert (rows["n_review"] <= 300).all()


def test_cusum_ignores_noise_and_catches_a_lasting_drop():
    rng, c = np.random.default_rng(0), E.Cusum(0.5, 4)
    assert sum(c.update(rng.binomial(50, 0.7), 50, 0.7) for _ in range(20)) == 0
    assert any(c.update(rng.binomial(50, 0.45), 50, 0.7) for _ in range(5))


def test_review_threshold_fills_the_capacity():
    s = np.random.default_rng(0).random(5000)
    t = E.review_threshold(s, 0.99, 300)
    assert (decide(s, Thresholds(t, 0.99)) == REVIEW).sum() == 300
