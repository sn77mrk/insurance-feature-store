import numpy as np
import pandas as pd

from insfs.monitor import skew_report
from insfs.store import FEATURES, materialize, online_features, training_set


def test_online_equals_offline_as_of_materialization_time(store_and_repo):
    store, _ = store_and_repo
    as_of = pd.Timestamp("2025-06-15")
    materialize(store, pd.Timestamp("2024-01-01").to_pydatetime(), as_of.to_pydatetime())
    ids = list(range(1, 51))
    online = online_features(store, ids)
    offline = training_set(store, pd.DataFrame({"customer_id": ids, "event_timestamp": as_of}))
    rep = skew_report(offline, online)
    assert (rep.n_mismatch == 0).all(), rep


def test_unknown_customer_returns_nulls(store_and_repo):
    store, _ = store_and_repo
    materialize(store, pd.Timestamp("2024-01-01").to_pydatetime(), pd.Timestamp("2025-06-15").to_pydatetime())
    got = online_features(store, [999_999])
    assert got[FEATURES].isna().all(axis=None)
