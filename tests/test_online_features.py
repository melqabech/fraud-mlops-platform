import math

from fraudops.online_features import build_features, hour_of_day


def test_hour_of_day_matches_dbt_definition():
    # dbt : (step - 1) % 24
    assert hour_of_day(1) == 0 and hour_of_day(24) == 23 and hour_of_day(25) == 0


def test_build_features_new_destination():
    f = build_features({"type": "CASH_OUT", "amount": 99.0, "step": 30, "oldbalance_dest": 0.0}, None)
    assert f["is_transfer"] == 0 and f["dest_is_new"] == 1 and f["dest_balance_zero"] == 1
    assert f["log_amount"] == math.log1p(99.0) and f["hour_of_day"] == 5
    assert math.isnan(f["amount_to_balance"])
