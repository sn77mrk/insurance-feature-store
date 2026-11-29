import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from insfs.serving import create_app
from insfs.store import FEATURES, materialize, online_features, training_set
from insfs.training import EXPOSURE, FrequencyModel, decile_table, evaluate, make_dataset


@pytest.fixture(scope="module")
def trained(store_and_repo, tables):
    store, _ = store_and_repo
    ids = np.arange(1, 301)
    ds = make_dataset(store, tables["claims"], ids, pd.date_range("2024-02-01", "2025-02-01", freq="MS"))
    model = FrequencyModel(FEATURES).fit(ds)
    return store, model, ds


def test_training_dataset_has_no_missing_features(trained):
    _, _, ds = trained
    assert not ds[FEATURES].isna().any(axis=None)
    assert (ds.claims_next_3m >= 0).all()


def test_model_beats_constant_baseline_in_sample_sanity(trained):
    _, model, ds = trained
    res = evaluate(model, ds, ds)
    assert res["deviance_model"] <= res["deviance_baseline"] + 1e-9


def test_predictions_are_positive_and_scale_with_exposure(trained):
    _, model, ds = trained
    assert (model.annual_frequency(ds) > 0).all()
    assert np.allclose(model.expected_claims(ds), model.annual_frequency(ds) * EXPOSURE)


def test_decile_table_totals(trained):
    _, model, ds = trained
    t = decile_table(model, ds)
    assert t.n.sum() == len(ds) and len(t) == 10


def test_api_prediction_equals_batch_prediction(trained):
    store, model, _ = trained
    materialize(store, pd.Timestamp("2024-01-01").to_pydatetime(), pd.Timestamp("2025-06-15").to_pydatetime())
    client = TestClient(create_app(store, model))
    assert client.get("/health").json() == {"status": "ok"}
    for cid in (1, 17, 250):
        r = client.post("/score", json={"customer_id": cid})
        assert r.status_code == 200
        batch = model.annual_frequency(online_features(store, [cid]))[0]
        assert r.json()["annual_frequency"] == pytest.approx(batch)


def test_api_unknown_customer_is_404(trained):
    store, model, _ = trained
    materialize(store, pd.Timestamp("2024-01-01").to_pydatetime(), pd.Timestamp("2025-06-15").to_pydatetime())
    client = TestClient(create_app(store, model))
    assert client.post("/score", json={"customer_id": 987654}).status_code == 404
