import pandas as pd
import pytest

from fraudops.ingest import check_contract


def _batch(day=2, hours=24, n_per_hour=3):
    rows = []
    i = 0
    for h in range(hours):
        for _ in range(n_per_hour):
            i += 1
            rows.append({"tx_id": i, "step": (day - 1) * 24 + h + 1, "type": "TRANSFER", "amount": 100.0,
                         "name_orig": f"C{i}", "oldbalance_org": 500.0, "newbalance_orig": 400.0,
                         "name_dest": f"C9{i}", "oldbalance_dest": 0.0, "newbalance_dest": 100.0,
                         "is_flagged_fraud": 0})
    return pd.DataFrame(rows)


def test_valid_batch_passes():
    assert check_contract(_batch(), 2).ok


@pytest.mark.parametrize("mutate,expected", [
    (lambda df: df.assign(amount=-1.0), "négatives"),
    (lambda df: df.assign(type="CRYPTO"), "types inconnus"),
    (lambda df: df.assign(step=1), "hors du jour"),
    (lambda df: df.assign(tx_id=1), "dupliqués"),
    (lambda df: df.drop(columns=["name_dest"]), "colonnes manquantes"),
])
def test_contract_errors(mutate, expected):
    rep = check_contract(mutate(_batch()), 2)
    assert not rep.ok
    assert any(expected in e for e in rep.errors)


def test_incomplete_batch_is_rejected():
    rep = check_contract(_batch(hours=10), 2)
    assert not rep.ok and any("incomplet" in e for e in rep.errors)


def test_missing_values_rejected():
    df = _batch()
    df.loc[0, "amount"] = None
    assert not check_contract(df, 2).ok
