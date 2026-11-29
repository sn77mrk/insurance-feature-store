"""Synthetic motor-insurance data with a known claim-frequency model.

True annual claim frequency of a customer:
    base * age_factor * region_risk * vehicle_factor * malus_factor * latent
where `latent` is a Gamma-distributed frailty nobody observes. It is why the number of past claims carries
information beyond the other features (experience rating), which is the situation a real insurer is in.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

START = pd.Timestamp("2024-01-01")


@dataclass(frozen=True)
class DataConfig:
    n_customers: int = 6000
    n_months: int = 30
    base_frequency: float = 0.09       # claims per customer-year at factor 1
    frailty_shape: float = 4.0         # Gamma(shape, 1/shape): mean 1, variance 1/shape
    seed: int = 7


def age_factor(age: np.ndarray) -> np.ndarray:
    return 1.0 + 0.9 * np.exp(-((age - 22.0) / 7.0) ** 2) + 0.25 * np.exp(-((age - 80.0) / 8.0) ** 2)


def true_annual_frequency(age, region_risk, vehicle_age, bonus_malus, frailty, base) -> np.ndarray:
    vehicle = 1.0 + 0.03 * np.minimum(vehicle_age, 15)
    malus = np.exp(0.045 * bonus_malus)
    return base * age_factor(age) * region_risk * vehicle * malus * frailty


def month_start(k: int) -> pd.Timestamp:
    return START + pd.DateOffset(months=int(k))


def generate(cfg: DataConfig = DataConfig()) -> dict[str, pd.DataFrame]:
    """Returns the customer profile snapshots, monthly activity snapshots and the claim events."""
    rng = np.random.default_rng(cfg.seed)
    n, months = cfg.n_customers, cfg.n_months
    ids = np.arange(1, n + 1)
    age0 = np.clip(rng.normal(43, 13, n), 18, 85).round().astype(int)
    region = rng.choice([0.80, 0.95, 1.00, 1.15, 1.35], size=n, p=[0.2, 0.25, 0.25, 0.2, 0.1])
    vehicle0 = rng.poisson(7, n)
    frailty = rng.gamma(cfg.frailty_shape, 1.0 / cfg.frailty_shape, n)
    malus = rng.integers(0, 8, n)
    km_base = np.clip(rng.normal(12_000, 4_000, n), 2_000, 30_000)

    claims_by_month = np.zeros((n, months), dtype=int)
    malus_path = np.zeros((n, months), dtype=int)
    for m in range(months):
        malus_path[:, m] = malus
        age_now = age0 + m // 12
        veh_now = vehicle0 + m // 12
        lam = true_annual_frequency(age_now, region, veh_now, malus, frailty, cfg.base_frequency) / 12.0
        claims_by_month[:, m] = rng.poisson(lam)
        if m % 12 == 11:                                    # yearly bonus-malus update from the last 12 months
            last_year = claims_by_month[:, m - 11:m + 1].sum(axis=1)
            malus = np.clip(np.where(last_year == 0, malus - 1, malus + 3 * last_year), 0, 15)

    # claim events with a day inside the month
    cust, mon = np.nonzero(claims_by_month)
    reps = claims_by_month[cust, mon]
    cust, mon = np.repeat(cust, reps), np.repeat(mon, reps)
    days = rng.integers(0, 28, len(cust))
    month_starts = np.array([month_start(m).to_datetime64() for m in range(months)])
    claim_date = month_starts[mon] + days.astype("timedelta64[D]")
    claims = pd.DataFrame({"customer_id": ids[cust], "claim_date": pd.to_datetime(claim_date)})
    claims = claims.sort_values("claim_date", ignore_index=True)

    # profile snapshots every January and July
    prof_rows = []
    for m in range(0, months, 6):
        prof_rows.append(pd.DataFrame({
            "customer_id": ids, "event_timestamp": month_start(m),
            "age": age0 + m // 12, "region_risk": region, "vehicle_age": vehicle0 + m // 12, "bonus_malus": malus_path[:, m],
        }))
    profile = pd.concat(prof_rows, ignore_index=True)

    # monthly activity snapshots: claims in the last 12 months and annual mileage (noisy, slowly drifting)
    cum = np.concatenate([np.zeros((n, 1), dtype=int), np.cumsum(claims_by_month, axis=1)], axis=1)
    act_rows = []
    for m in range(1, months + 1):                          # the snapshot at the start of month m uses months before m
        lo = max(0, m - 12)
        act_rows.append(pd.DataFrame({
            "customer_id": ids, "event_timestamp": month_start(m),
            "claims_12m": cum[:, m] - cum[:, lo],
            "km_12m": np.round(km_base * (1 + 0.04 * rng.standard_normal(n)), 0),
        }))
    activity = pd.concat(act_rows, ignore_index=True)
    for df in (profile, activity):
        df["event_timestamp"] = pd.to_datetime(df["event_timestamp"])
    for col in ("age", "vehicle_age", "bonus_malus"):
        profile[col] = profile[col].astype("int64")
    activity["claims_12m"] = activity["claims_12m"].astype("int64")
    return {"customer_profile": profile, "customer_activity": activity, "claims": claims}


def write_parquet(tables: dict[str, pd.DataFrame], data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(data_dir / f"{name}.parquet", index=False)


def label_claims(claims: pd.DataFrame, entity_df: pd.DataFrame, horizon_months: int = 3) -> pd.Series:
    """Number of claims of each customer in [t, t + horizon) for every (customer_id, event_timestamp) row."""
    out = np.zeros(len(entity_df), dtype=int)
    by_cust = {cid: g["claim_date"].values for cid, g in claims.groupby("customer_id")}
    for k, (cid, t) in enumerate(zip(entity_df["customer_id"].values, entity_df["event_timestamp"])):
        dates = by_cust.get(cid)
        if dates is not None:
            end = t + pd.DateOffset(months=horizon_months)
            out[k] = int(((dates >= np.datetime64(t)) & (dates < np.datetime64(end))).sum())
    return pd.Series(out, index=entity_df.index, name="claims_next_3m")
