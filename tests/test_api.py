from dataclasses import dataclass

import numpy as np
from fastapi.testclient import TestClient

from fraudops.api.main import create_app
from fraudops.costs import Thresholds


@dataclass
class FakeModel:
    version: int
    thresholds: Thresholds
    features: tuple = ("amount",)
    as_of_day: int = 13

    def predict(self, X):
        # score croissant avec le montant : 0.5 pour 1 000 000
        return np.clip(X["amount"].to_numpy() / 2_000_000, 0, 1)


class FakeModels:
    def __init__(self, champion=None, challenger=None):
        self.m = {"champion": champion, "challenger": challenger}

    def get(self, alias):
        return self.m.get(alias)

    def reload(self):
        return {k: (v.version if v else None) for k, v in self.m.items()}


class FakeProfiles:
    def __init__(self, fail=False):
        self.fail = fail

    def get(self, name_dest):
        if self.fail:
            raise ConnectionError("base indisponible")
        return {"dest_n_tx_prev": 3, "dest_amount_prev": 1000.0, "dest_days_active_prev": 2}


class Sink(list):
    def __call__(self, row):
        self.append(row)


TX = {"step": 10, "type": "TRANSFER", "amount": 1_000_000, "name_dest": "C1", "oldbalance_dest": 0}


def _client(champion=True, challenger=False, fail=False, capacity=1000):
    champ = FakeModel(1, Thresholds(0.3, 0.9)) if champion else None
    chall = FakeModel(2, Thresholds(0.6, 0.95)) if challenger else None
    sink = Sink()
    app = create_app(FakeModels(champ, chall), FakeProfiles(fail), sink, review_capacity=capacity)
    return TestClient(app), sink


def test_score_in_scope_uses_champion_thresholds():
    client, sink = _client()
    r = client.post("/v1/score", json=TX)
    assert r.status_code == 200
    body = r.json()
    assert body["decision"] == "verifier" and body["model_version"] == 1
    assert body["score"] == 0.5 and not body["features_degraded"]
    assert sink[0]["decision"] == "verifier"


def test_out_of_scope_is_accepted_without_model():
    client, _ = _client()
    r = client.post("/v1/score", json={**TX, "type": "PAYMENT"})
    assert r.json()["decision"] == "accepter" and r.json()["in_scope"] is False


def test_challenger_is_shadow_only():
    client, sink = _client(challenger=True)
    body = client.post("/v1/score", json=TX).json()
    assert body["model_version"] == 1 and body["decision"] == "verifier"
    assert sink[0]["challenger_version"] == 2 and sink[0]["challenger_decision"] == "accepter"


def test_degraded_mode_when_profiles_unavailable():
    client, _ = _client(fail=True)
    body = client.post("/v1/score", json=TX).json()
    assert body["features_degraded"] is True and body["decision"] == "verifier"


def test_no_champion_returns_503():
    client, _ = _client(champion=False)
    assert client.post("/v1/score", json=TX).status_code == 503


def test_input_validation():
    client, _ = _client()
    assert client.post("/v1/score", json={**TX, "amount": -5}).status_code == 422
    assert client.post("/v1/score", json={**TX, "type": "CRYPTO"}).status_code == 422


def test_review_queue_capacity_is_enforced_per_day():
    client, _ = _client(capacity=2)
    decisions = [client.post("/v1/score", json=TX).json() for _ in range(3)]
    assert [d["decision"] for d in decisions] == ["verifier", "verifier", "accepter"]
    assert decisions[2]["review_capacity_reached"] is True
    next_day = client.post("/v1/score", json={**TX, "step": 40}).json()
    assert next_day["decision"] == "verifier"
