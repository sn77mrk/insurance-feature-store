"""Helpers around the Feast repository: create a working copy, apply definitions, build a training set,
materialise to the online store and read features back."""
from __future__ import annotations

import importlib.util
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd
from feast import FeatureStore

from .data import write_parquet

REPO_TEMPLATE = Path(__file__).resolve().parent.parent / "feature_repo"
FEATURES = ["age", "region_risk", "vehicle_age", "bonus_malus", "claims_12m", "km_12m"]


def prepare_repo(workdir: Path, tables: dict[str, pd.DataFrame]) -> Path:
    """Copy the feature definitions into `workdir/repo` and write the offline data next to them."""
    repo = workdir / "repo"
    if repo.exists():
        shutil.rmtree(repo)
    repo.mkdir(parents=True)
    for name in ("feature_store.yaml", "definitions.py"):
        shutil.copy(REPO_TEMPLATE / name, repo / name)
    write_parquet({k: v for k, v in tables.items() if k != "claims"}, repo / "data")
    return repo


def _load_definitions(repo: Path):
    spec = importlib.util.spec_from_file_location("insfs_feature_definitions", repo / "definitions.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def open_store(repo: Path) -> FeatureStore:
    return FeatureStore(repo_path=str(repo))


def apply_definitions(repo: Path, store: FeatureStore) -> None:
    d = _load_definitions(repo)
    store.apply([d.customer, d.customer_profile, d.customer_activity, d.claim_frequency_v1])


def training_set(store: FeatureStore, entity_df: pd.DataFrame) -> pd.DataFrame:
    """Point-in-time correct features for every (customer_id, event_timestamp) row of `entity_df`."""
    service = store.get_feature_service("claim_frequency_v1")
    out = store.get_historical_features(entity_df=entity_df[["customer_id", "event_timestamp"]], features=service).to_df()
    return out.sort_values(["event_timestamp", "customer_id"], ignore_index=True)


def materialize(store: FeatureStore, start: datetime, end: datetime) -> None:
    store.materialize(start_date=start, end_date=end)


def online_features(store: FeatureStore, customer_ids: list[int]) -> pd.DataFrame:
    service = store.get_feature_service("claim_frequency_v1")
    rows = [{"customer_id": int(c)} for c in customer_ids]
    out = store.get_online_features(features=service, entity_rows=rows).to_df()
    return out.sort_values("customer_id", ignore_index=True)
