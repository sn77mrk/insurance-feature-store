#!/usr/bin/env python3
"""End-to-end run: synthetic data -> Feast offline store -> point-in-time training set -> model ->
materialise to the online store -> scoring API -> monitoring. Writes results/REPORT.md and PNGs.

    python scripts/run_pipeline.py            # 6,000 customers, 30 months
    python scripts/run_pipeline.py --quick    # 1,000 customers, for a smoke test
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from insfs.data import DataConfig, generate  # noqa: E402
from insfs.monitor import drift_report, skew_report  # noqa: E402
from insfs.serving import create_app  # noqa: E402
from insfs.store import FEATURES, apply_definitions, materialize, online_features, open_store, prepare_repo, training_set  # noqa: E402
from insfs.training import FrequencyModel, HORIZON_MONTHS, decile_table, decision_dates, evaluate, make_dataset  # noqa: E402

TRAIN_FIRST, TRAIN_LAST = "2025-01-01", "2025-09-01"      # last train label window ends 2025-12-01
TEST_FIRST, TEST_LAST = "2025-12-01", "2026-03-01"        # labels end by 2026-06-01, inside the generated data


def timed(label: str, fn, log: dict):
    t0 = time.perf_counter()
    out = fn()
    log[label] = time.perf_counter() - t0
    print(f"  {label}: {log[label]:.1f}s", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workdir", default=str(ROOT / "work"))
    ap.add_argument("--results", default=str(ROOT / "results"))
    a = ap.parse_args()
    cfg = DataConfig(n_customers=1000 if a.quick else 6000)
    work, results = Path(a.workdir), Path(a.results)
    if work.exists():
        shutil.rmtree(work)
    results.mkdir(parents=True, exist_ok=True)
    times: dict[str, float] = {}

    print("1. data", flush=True)
    tables = timed("generate", lambda: generate(cfg), times)
    claims = tables["claims"]

    print("2. feature store", flush=True)
    repo = prepare_repo(work, tables)
    store = open_store(repo)
    timed("feast apply", lambda: apply_definitions(repo, store), times)

    print("3. point-in-time training sets", flush=True)
    ids = np.arange(1, cfg.n_customers + 1)
    train = timed("train set", lambda: make_dataset(store, claims, ids, decision_dates(TRAIN_FIRST, TRAIN_LAST)), times)
    test = timed("test set", lambda: make_dataset(store, claims, ids, decision_dates(TEST_FIRST, TEST_LAST)), times)

    print("4. model", flush=True)
    model = FrequencyModel(FEATURES).fit(train)
    res = evaluate(model, train, test)
    coefs = pd.Series(model.pipe[-1].coef_, index=FEATURES)
    deciles = decile_table(model, test)

    print("5. what a leaky join would have shown", flush=True)
    # Same labels, but features taken 3 months LATER (as a join on the latest data would do): they include the claims being predicted.
    leaky_train = train.copy()
    leaky_test = test.copy()
    for df, src in ((leaky_train, train), (leaky_test, test)):
        shifted = src[["customer_id", "event_timestamp"]].copy()
        shifted["event_timestamp"] = shifted["event_timestamp"] + pd.DateOffset(months=HORIZON_MONTHS)
        f = training_set(store, shifted)
        key = f.set_index(["customer_id", "event_timestamp"])
        idx = pd.MultiIndex.from_arrays([src.customer_id.values, (src.event_timestamp + pd.DateOffset(months=HORIZON_MONTHS)).values])
        key.index = key.index.set_levels(key.index.levels[1].tz_localize(None), level=1)
        df[FEATURES] = key.loc[idx, FEATURES].values
    leaky_model = FrequencyModel(FEATURES).fit(leaky_train)
    leaky_res = evaluate(leaky_model, leaky_train, leaky_test)

    print("6. online store and API", flush=True)
    as_of = pd.Timestamp(TEST_FIRST)
    timed("materialize", lambda: materialize(store, pd.Timestamp("2024-01-01").to_pydatetime(), as_of.to_pydatetime()), times)
    sample_ids = [int(x) for x in np.random.default_rng(0).choice(ids, size=min(200, len(ids)), replace=False)]
    online = online_features(store, sample_ids)
    offline = training_set(store, pd.DataFrame({"customer_id": sample_ids, "event_timestamp": as_of.to_datetime64()}))
    skew = skew_report(offline, online)
    client = TestClient(create_app(store, model))
    lat = []
    for cid in sample_ids[:100]:
        t0 = time.perf_counter()
        r = client.post("/score", json={"customer_id": cid})
        lat.append(1000 * (time.perf_counter() - t0))
        assert r.status_code == 200
    lat = np.array(lat)

    print("7. monitoring", flush=True)
    drift_same = drift_report(train, test)
    shifted = test.copy()
    shifted["age"] = shifted["age"] + 12
    shifted.loc[shifted.sample(frac=0.3, random_state=0).index, "km_12m"] = np.nan
    drift_injected = drift_report(train, shifted)

    # figures
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.plot(deciles.predicted, deciles.observed, "o-", label="model")
    lim = [0, max(deciles.predicted.max(), deciles.observed.max()) * 1.05]
    ax.plot(lim, lim, "--", color="grey", label="perfect")
    ax.set_xlabel("predicted claims per customer (3 months)")
    ax.set_ylabel("observed claims per customer")
    ax.set_title("Out-of-time calibration by predicted-risk decile")
    ax.legend()
    fig.tight_layout()
    fig.savefig(results / "calibration.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    x = np.arange(len(FEATURES))
    ax.bar(x - 0.2, drift_same.psi, 0.4, label="train vs test")
    ax.bar(x + 0.2, drift_injected.psi, 0.4, label="with injected shift")
    ax.axhline(0.25, color="red", ls="--", lw=1)
    ax.set_xticks(x, FEATURES, rotation=30, ha="right")
    ax.set_ylabel("PSI")
    ax.legend()
    fig.tight_layout()
    fig.savefig(results / "psi.png", dpi=130)
    plt.close(fig)

    def md(df: pd.DataFrame, fmt: str = "{:.4f}") -> str:
        head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
        rows = ["| " + " | ".join(fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |" for r in df.itertuples(index=False)]
        return head + "\n".join(rows)

    rep = f"""# Run report

Generated by `scripts/run_pipeline.py{' --quick' if a.quick else ''}` on synthetic data ({cfg.n_customers:,} customers, {cfg.n_months} months, {len(claims):,} claims).
Train decision dates {TRAIN_FIRST}..{TRAIN_LAST}, test {TEST_FIRST}..{TEST_LAST} (label = claims in the next {HORIZON_MONTHS} months; windows do not overlap).

## Model (Poisson GLM, claim frequency)
| | mean Poisson deviance (test) |
|---|---|
| constant baseline | {res['deviance_baseline']:.5f} |
| GLM on point-in-time features | {res['deviance_model']:.5f} |

Deviance explained D2 = {res['d2']:.4f}. Coefficients (standardised features): {', '.join(f'{k} {v:+.3f}' for k, v in coefs.items())}.

![calibration](calibration.png)

{md(deciles)}

## Why point-in-time joins matter
The same model trained and tested on features taken {HORIZON_MONTHS} months too late (what a join on "latest data" produces: `claims_12m` then contains the claims being predicted):

| | D2 on test |
|---|---|
| point-in-time features (honest) | {res['d2']:.4f} |
| leaky features | {leaky_res['d2']:.4f} |

## Online store, serving, skew
Online vs offline values for {len(sample_ids)} customers at {as_of.date()}:

{md(skew)}

In-process FastAPI `/score` latency over {len(lat)} calls: median {np.median(lat):.1f} ms, p95 {np.percentile(lat, 95):.1f} ms (TestClient, same process, local SQLite online store; not a load test).

## Monitoring
PSI train vs test (stable period) and with an injected shift (age +12 years, 30% of km_12m missing):

![psi](psi.png)

{md(drift_same.assign(scenario='train vs test'))}

{md(drift_injected.assign(scenario='injected shift'))}

## Timings (seconds)
{md(pd.DataFrame({'step': list(times), 'seconds': list(times.values())}), '{:.1f}')}
"""
    (results / "REPORT.md").write_text(rep, encoding="utf-8")
    print(f"\nwritten {results / 'REPORT.md'}")
    print(f"D2 honest {res['d2']:.4f} | D2 leaky {leaky_res['d2']:.4f} | skew mismatches {int(skew.n_mismatch.sum())} | p95 {np.percentile(lat, 95):.1f} ms")


if __name__ == "__main__":
    main()
