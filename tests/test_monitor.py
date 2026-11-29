import numpy as np
import pandas as pd

from insfs.monitor import drift_report, psi, skew_report


def test_psi_same_distribution_is_small_and_shift_is_large():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, 5000), rng.normal(0, 1, 5000)
    assert psi(a, b) < 0.05
    assert psi(a, rng.normal(1.0, 1, 5000)) > 0.25


def test_psi_is_zero_for_identical_samples():
    x = np.random.default_rng(1).normal(size=2000)
    assert psi(x, x) < 1e-9


def test_psi_handles_constant_feature():
    assert psi(np.ones(100), np.ones(100)) == 0.0


def test_drift_report_flags_null_rate():
    rng = np.random.default_rng(2)
    train = pd.DataFrame({"age": rng.normal(40, 10, 1000)})
    serv = pd.DataFrame({"age": np.where(rng.random(1000) < 0.2, np.nan, rng.normal(40, 10, 1000))})
    rep = drift_report(train, serv, ["age"])
    assert 0.15 < rep.null_rate_serving.iloc[0] < 0.25


def test_skew_report_detects_difference():
    off = pd.DataFrame({"customer_id": [1, 2], "age": [30, 40]})
    on = pd.DataFrame({"customer_id": [1, 2], "age": [30, 41]})
    rep = skew_report(off, on, ["age"])
    assert rep.n_mismatch.iloc[0] == 1 and rep.max_abs_diff.iloc[0] == 1.0
