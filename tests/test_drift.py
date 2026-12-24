import numpy as np

from fraudops.drift import psi, status


def test_psi_identical_is_near_zero():
    x = np.random.default_rng(0).normal(size=20_000)
    assert psi(x, x) < 1e-6


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    ref, cur = rng.normal(size=20_000), rng.normal(1.0, 1.0, size=20_000)
    assert psi(ref, cur) > 0.25


def test_psi_discrete_feature_and_new_category():
    ref = np.array([0] * 900 + [1] * 100)
    cur = np.array([0] * 500 + [1] * 400 + [2] * 100)
    assert psi(ref, cur) > 0.25


def test_status_levels():
    assert status(0.05, 0.1, 0.25) == "ok"
    assert status(0.15, 0.1, 0.25) == "warn"
    assert status(0.30, 0.1, 0.25) == "alert"
