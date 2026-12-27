# insurance-feature-store

[![ci](https://github.com/sn77mrk/insurance-feature-store/actions/workflows/ci.yml/badge.svg)](https://github.com/sn77mrk/insurance-feature-store/actions/workflows/ci.yml)

A small, complete feature-store workflow for a motor-insurance **claim-frequency** model, built on [Feast](https://feast.dev):

1. synthetic policyholder data with a known data-generating process,
2. an **offline store** (parquet) and an **online store** (SQLite) defined once in `feature_repo/definitions.py`,
3. **point-in-time correct training sets**, verified against an independent `pandas.merge_asof` implementation,
4. a Poisson GLM claim-frequency model evaluated **out of time** against a constant baseline,
5. materialisation to the online store and a **FastAPI scoring service** that reads from it,
6. monitoring: **PSI**, null rates and **online/offline skew** checks.

Everything runs locally and on synthetic data; no insurer data is involved.

## Results at a glance

| Question | Result |
|---|---|
| What does a wrong join cost? | features taken 3 months too late show D² = **0.455**; honest point-in-time features give **0.023**. The leak looks like a 20 times better model |
| Do online and offline features agree? | 0 mismatches for 200 customers and 6 features |
| Is an injected shift noticed? | age +12 years: PSI 1.72; 30% missing mileage: seen in the null rate, not in PSI (0.0002) |

![Predicted and observed claim frequency](results/calibration.png)

## Why a feature store for insurance

Pricing and claims models are trained on history and scored on live policies. Two things go wrong in practice:

- **Leakage in the training set.** Features such as "claims in the last 12 months" change over time. If the training join uses the latest value instead of the value known at the decision date, the model sees the claims it is supposed to predict.
- **Training/serving skew.** The batch pipeline and the scoring service compute features in two places and slowly disagree.

A feature store addresses both by defining each feature once, joining it **as of** the decision time offline, and serving the same definition online.

## What is in the repository

```
feature_repo/   feature_store.yaml, definitions.py   Entity, two FeatureViews (profile, activity), FeatureService
insfs/          data.py      synthetic customers, snapshots and claim events, label construction
                store.py     create a working repo, apply, point-in-time training_set, materialize, online_features
                training.py  dataset builder, Poisson GLM with exposure, deviance, decile calibration table
                serving.py   FastAPI app: GET /health, POST /score
                monitor.py   psi(), drift_report(), skew_report()
scripts/        run_pipeline.py (end-to-end run and report)
tests/          21 tests
.github/     CI: tests and a quick run on every push
```

### Data

Each customer has a hidden Gamma-distributed frailty, which is why the number of past claims is informative beyond the other features (experience rating). Profile attributes (age, region risk, vehicle age, bonus-malus) are snapshotted every January and July; activity features (claims in the last 12 months, annual mileage) every month. The true claim frequency is a product of age, region, vehicle, bonus-malus and frailty factors, so the signal is known.

### Feature definitions

| FeatureView | Features | TTL |
|---|---|---|
| `customer_profile` | age, region_risk, vehicle_age, bonus_malus | 400 days |
| `customer_activity` | claims_12m, km_12m | 45 days |

`claim_frequency_v1` is the FeatureService used by both training and serving, so the model has one contract.

### Evaluation design

A decision is made on the first of each month; the label is the number of claims in the following three months. The model is trained on decisions up to September 2025 and tested on decisions from December 2025: label windows of train and test do not overlap. The baseline is the training-set average. The metric is mean Poisson deviance and the share of deviance explained (D²).

`run_pipeline.py` also trains the same model on features joined **three months too late** to show how much a leaky join flatters a model.

## Run it

```bash
bash run_all_mac.sh            # needs Python 3.11+ (Feast); venv, install, tests, full pipeline (about a minute)
bash run_all_mac.sh --quick    # smaller smoke run
```

Open `results/REPORT.md`. It is written by your own run; this README deliberately contains no result numbers.

## Tests worth reading

- `test_point_in_time.py`: Feast's training set equals a `merge_asof` reference; a decision on 30 June does not see July snapshots; appending future rows does not change past training rows; the activity TTL returns nulls instead of stale values.
- `test_online.py`: online values equal the offline values at the materialisation time; an unknown customer returns nulls.
- `test_model_and_api.py`: the API prediction equals the batch prediction for the same customer; an unknown customer is a 404; deviance is no worse than the baseline.
- `test_monitor.py`: PSI is near zero for the same distribution, large for a shift, and zero for a constant feature.

## Honest limits

- Synthetic data. Real portfolios have policy changes, endorsements, late-reported claims, severity, and regulatory constraints on rating factors that are not modelled here.
- Frequency only: no severity, no pure premium, no GLM tariff relativities.
- Local file/SQLite stores. This shows the offline/online contract, not a production deployment (no Redis/Snowflake store, no scheduler, no authentication on the API).
- Latency numbers in the report are from an in-process test client, not a load test.
- PSI thresholds (0.1 / 0.25) are conventions, not guarantees.
- Feast is pinned to the version the tests were written against.
