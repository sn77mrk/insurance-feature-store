"""Feature monitoring: population stability index, null rates, and online/offline skew."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .store import FEATURES


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population stability index with quantile bins taken from `expected`. Rule of thumb: <0.1 stable, >0.25 shifted."""
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def drift_report(train: pd.DataFrame, serving: pd.DataFrame, features: list[str] = FEATURES) -> pd.DataFrame:
    rows = [{"feature": f, "psi": psi(train[f].values, serving[f].dropna().values), "null_rate_serving": float(serving[f].isna().mean())}
            for f in features]
    return pd.DataFrame(rows)


def skew_report(offline: pd.DataFrame, online: pd.DataFrame, features: list[str] = FEATURES) -> pd.DataFrame:
    """Compare the values the model was trained with against what the online store serves for the same customers and moment."""
    a = offline.set_index("customer_id").sort_index()
    b = online.set_index("customer_id").sort_index()
    assert list(a.index) == list(b.index), "different customers"
    rows = [{"feature": f, "max_abs_diff": float(np.nanmax(np.abs(a[f].astype(float) - b[f].astype(float)))),
             "n_mismatch": int((~np.isclose(a[f].astype(float), b[f].astype(float), equal_nan=True)).sum())} for f in features]
    return pd.DataFrame(rows)
