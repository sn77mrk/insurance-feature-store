"""Build training sets from the feature store and fit claim-frequency models."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_poisson_deviance
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import label_claims
from .store import FEATURES, training_set

HORIZON_MONTHS = 3
EXPOSURE = HORIZON_MONTHS / 12.0


def decision_dates(first: str, last: str) -> list[pd.Timestamp]:
    return list(pd.date_range(first, last, freq="MS"))


def make_dataset(store, claims: pd.DataFrame, customer_ids, dates) -> pd.DataFrame:
    """Features as known at each decision date (point-in-time join) plus the claims that followed."""
    entity = pd.DataFrame([(int(c), d) for d in dates for c in customer_ids], columns=["customer_id", "event_timestamp"])
    entity["event_timestamp"] = entity["event_timestamp"].astype("datetime64[ns]")
    feats = training_set(store, entity)
    feats["event_timestamp"] = feats["event_timestamp"].dt.tz_localize(None)
    feats["claims_next_3m"] = label_claims(claims, feats[["customer_id", "event_timestamp"]], HORIZON_MONTHS).values
    return feats


@dataclass
class FrequencyModel:
    """Poisson GLM for annual claim frequency; equivalent to a log-link model with an exposure offset."""
    features: list[str]
    alpha: float = 1e-3

    def __post_init__(self) -> None:
        self.pipe = make_pipeline(StandardScaler(), PoissonRegressor(alpha=self.alpha, max_iter=1000))

    def fit(self, df: pd.DataFrame) -> "FrequencyModel":
        self.pipe.fit(df[self.features], df["claims_next_3m"] / EXPOSURE, poissonregressor__sample_weight=np.full(len(df), EXPOSURE))
        return self

    def annual_frequency(self, df: pd.DataFrame) -> np.ndarray:
        return self.pipe.predict(df[self.features])

    def expected_claims(self, df: pd.DataFrame) -> np.ndarray:
        return self.annual_frequency(df) * EXPOSURE


def poisson_deviance(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(mean_poisson_deviance(y_true, np.maximum(y_pred, 1e-9)))


def evaluate(model: FrequencyModel, train: pd.DataFrame, test: pd.DataFrame) -> dict[str, float]:
    base = np.full(len(test), train["claims_next_3m"].mean())
    d_model = poisson_deviance(test["claims_next_3m"].values, model.expected_claims(test))
    d_base = poisson_deviance(test["claims_next_3m"].values, base)
    return {"deviance_model": d_model, "deviance_baseline": d_base, "d2": 1.0 - d_model / d_base}


def decile_table(model: FrequencyModel, test: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    pred = model.expected_claims(test)
    bucket = pd.qcut(pd.Series(pred).rank(method="first"), n, labels=False)
    out = pd.DataFrame({"predicted": pred, "observed": test["claims_next_3m"].values, "bucket": bucket.values})
    return out.groupby("bucket").agg(predicted=("predicted", "mean"), observed=("observed", "mean"), n=("observed", "size")).reset_index()
