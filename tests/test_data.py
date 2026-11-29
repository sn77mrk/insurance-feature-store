import numpy as np
import pandas as pd

from insfs.data import DataConfig, generate, label_claims


def test_generation_is_deterministic():
    a = generate(DataConfig(n_customers=50, n_months=14, seed=1))
    b = generate(DataConfig(n_customers=50, n_months=14, seed=1))
    for k in a:
        pd.testing.assert_frame_equal(a[k], b[k])


def test_claims_12m_matches_claim_events(tables):
    claims, act = tables["claims"], tables["customer_activity"]
    row = act[(act.event_timestamp == pd.Timestamp("2025-03-01"))].iloc[:30]
    for cid, t, n in zip(row.customer_id, row.event_timestamp, row.claims_12m):
        d = claims[claims.customer_id == cid].claim_date
        assert n == ((d >= t - pd.DateOffset(months=12)) & (d < t)).sum()


def test_label_counts_the_window_start_inclusive_end_exclusive():
    claims = pd.DataFrame({"customer_id": [1, 1, 1], "claim_date": pd.to_datetime(["2025-01-01", "2025-03-31", "2025-04-01"])})
    ent = pd.DataFrame({"customer_id": [1], "event_timestamp": pd.to_datetime(["2025-01-01"])})
    assert label_claims(claims, ent, 3).iloc[0] == 2


def test_snapshots_have_expected_cadence(tables):
    prof = tables["customer_profile"]
    assert prof.event_timestamp.nunique() == 4          # Jan/Jul over 20 months
    assert tables["customer_activity"].groupby("customer_id").size().eq(20).all()
