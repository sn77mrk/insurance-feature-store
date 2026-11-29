"""The reason a feature store exists: training rows must see exactly what was known at the decision time."""
import numpy as np
import pandas as pd

from insfs.store import FEATURES, training_set


def _asof(tables, entity):
    """Independent reference implementation with pandas.merge_asof (no Feast)."""
    ent = entity.sort_values("event_timestamp")
    prof = tables["customer_profile"].astype({"event_timestamp": "datetime64[ns]"}).sort_values("event_timestamp")
    act = tables["customer_activity"].astype({"event_timestamp": "datetime64[ns]"}).sort_values("event_timestamp")
    out = pd.merge_asof(ent, prof, on="event_timestamp", by="customer_id", direction="backward")
    out = pd.merge_asof(out, act, on="event_timestamp", by="customer_id", direction="backward")
    return out.sort_values(["event_timestamp", "customer_id"], ignore_index=True)


def _entity(ids, dates):
    df = pd.DataFrame([(c, d) for d in dates for c in ids], columns=["customer_id", "event_timestamp"])
    df["event_timestamp"] = df["event_timestamp"].astype("datetime64[ns]")
    return df


def test_feast_matches_independent_asof_join(store_and_repo, tables):
    store, _ = store_and_repo
    dates = pd.to_datetime(["2024-03-15", "2024-08-01", "2025-02-20", "2025-04-30"])
    ent = _entity(range(1, 61), dates)
    got = training_set(store, ent)
    got["event_timestamp"] = got["event_timestamp"].dt.tz_localize(None)
    want = _asof(tables, ent)
    for f in FEATURES:
        a, b = got[f].astype(float).values, want[f].astype(float).values
        assert np.allclose(a, b, equal_nan=True), f


def test_no_future_information(store_and_repo, tables):
    """A decision on 2024-06-30 must not see the July profile or activity snapshots."""
    store, _ = store_and_repo
    t = pd.Timestamp("2024-06-30")
    got = training_set(store, _entity([1, 2, 3], [t]))
    prof = tables["customer_profile"]
    act = tables["customer_activity"]
    for _, r in got.iterrows():
        p = prof[(prof.customer_id == r.customer_id) & (prof.event_timestamp <= t)].iloc[-1]
        a = act[(act.customer_id == r.customer_id) & (act.event_timestamp <= t)].iloc[-1]
        assert a.event_timestamp == pd.Timestamp("2024-06-01")
        assert r["claims_12m"] == a["claims_12m"] and r["bonus_malus"] == p["bonus_malus"]


def test_appending_future_rows_does_not_change_past_training_rows(tables, tmp_path):
    from insfs.store import apply_definitions, open_store, prepare_repo
    t = pd.Timestamp("2024-09-15")
    ent = _entity(range(1, 41), [t])
    cut = {k: (v[v.event_timestamp <= t] if "event_timestamp" in v else v) for k, v in tables.items()}
    results = []
    for name, tabs in (("past", cut), ("full", tables)):
        repo = prepare_repo(tmp_path / name, tabs)
        st = open_store(repo)
        apply_definitions(repo, st)
        results.append(training_set(st, ent)[FEATURES].astype(float).values)
    assert np.allclose(results[0], results[1], equal_nan=True)


def test_ttl_makes_stale_features_null(store_and_repo):
    """customer_activity has a 45-day ttl: asking far after the last snapshot returns nulls instead of stale values."""
    store, _ = store_and_repo
    got = training_set(store, _entity([1, 2], [pd.Timestamp("2030-01-01")]))
    assert got["claims_12m"].isna().all() and got["km_12m"].isna().all()
