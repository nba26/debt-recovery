# Model card: debt-recovery default-risk model

Version 2.0.0. All numbers below come from `reports/metrics.json` and `reports/benchmark_taiwan.json`, which `make train` and `make benchmark` regenerate.

## Intended use

Rank a retail loan book by probability of payment default and decide, client by client, whether an early recovery action (call, payment plan, formal notice) is worth its cost. It is a decision-support tool for a collections team in a UEMOA bank, not an automated credit decision.

Out of scope: loan origination / credit approval, pricing, any use on real clients without retraining and validating on that bank's own data.

## Data

| | Rows | Default rate | Source |
|---|---|---|---|
| Development | 5,000 | 15.3% | Simulated (`bank_recovery.data_generation`) |
| External benchmark | 30,000 | 22.1% | Default of Credit Card Clients, Taiwan (UCI / OpenML 42477) |

The simulated portfolio draws a hidden risk segment per client (65% low, 25% medium, 10% high). Every feature is generated from that segment, and the default outcome depends only on the segment, collateral and sector. The generator also writes the true default probability (`true_default_prob`). That column is never a model input; it is used to measure the best AUC any model could reach on this data. See [data_dictionary.md](data_dictionary.md).

Split: 3,000 fit / 1,000 calibration / 1,000 test, stratified, `random_state=42`.

## Model

```
27 raw features
  → ColumnTransformer: RobustScaler (25 numeric) + OneHotEncoder(drop="first") (2 categorical)
  → XGBClassifier(max_depth=4, n_estimators=200, learning_rate=0.03, min_child_weight=10,
                  subsample=0.8, colsample_bytree=0.9, scale_pos_weight=6)
  → Platt scaling (sigmoid) fit on the held-out calibration split
  → calibrated P(default)
```

### Why XGBoost when logistic regression ties it

5-fold CV on the development data:

| Model | ROC AUC | PR AUC | Precision at 70% recall |
|---|---|---|---|
| Logistic regression | 0.924 ± 0.014 | 0.763 | 0.651 |
| Random forest | 0.921 ± 0.016 | 0.762 | 0.643 |
| XGBoost | 0.921 ± 0.016 | 0.768 | 0.650 |

On simulated data the three are statistically tied, which is expected: the outcome is a simple function of a three-level hidden segment that every model recovers equally well. On the real Taiwan data the gap opens up:

| Model | ROC AUC | PR AUC | Precision at 70% recall |
|---|---|---|---|
| Logistic regression | 0.724 ± 0.006 | 0.502 | 0.329 |
| Random forest | 0.780 ± 0.007 | 0.555 | 0.409 |
| XGBoost | 0.784 ± 0.006 | 0.559 | 0.419 |

XGBoost is kept because it wins where the signal is non-linear, and it gives exact per-prediction SHAP values for free (`pred_contribs`).

## Performance (held-out test set, 1,000 clients)

| Metric | Value |
|---|---|
| ROC AUC | 0.893 |
| Best achievable ROC AUC (oracle, true probabilities) | 0.894 |
| PR AUC | 0.701 |
| Brier score, raw XGBoost | 0.101 |
| Brier score, calibrated | 0.077 |
| Recall (expected-value rule) | 79% |
| Precision (expected-value rule) | 45% |
| Share of clients flagged | 27% |

The model sits at the oracle ceiling, so more tuning on this dataset cannot help; better data can.

## Decision rule

`scale_pos_weight=6` inflates raw scores, so the model is calibrated before any decision is made. A client is flagged when

```
P(default) × remaining_balance × saved_share  >  intervention_cost
```

with `intervention_cost = 75,000 FCFA` and `saved_share = 10%` (both environment-configurable). Each prediction also returns the client's break-even probability, `intervention_cost / (balance × saved_share)`.

Cost of each policy on the test portfolio:

| Policy | Interventions | Missed-default loss | Total | Recall | Flagged |
|---|---|---|---|---|---|
| Contact no one | 0 | 148.1M | 148.1M FCFA | 0% | 0% |
| Contact everyone | 75.0M | 0 | 75.0M FCFA | 100% | 100% |
| Best single threshold (0.03) | 31.8M | 7.8M | 39.6M FCFA | 92% | 42% |
| **Expected-value rule** | 20.3M | 11.3M | **31.7M FCFA** | 79% | 27% |

The expected-value rule beats the best single threshold in all 12 combinations of the sensitivity grid (intervention cost 25k to 300k FCFA × saved share 5% to 15%). The best single threshold also jumps between 0.02 and 0.66 across that grid, which is why it is not used in production. The cost figures are illustrative; a bank would replace them with its own collection costs.

## Explainability

- Global: SHAP summary on the test set (`reports/figures/shap_summary.png`).
- Local: every API response carries the top 5 features by absolute SHAP contribution (log-odds). One-hot columns are summed back to their original categorical feature.

## Leakage checks

| Check | Result |
|---|---|
| Best single-feature AUC | 0.910 (`on_time_payment_rate`) |
| AUC with all features | 0.894 |
| AUC without delinquency-state features | 0.889 |
| AUC without `age` | 0.894 |

No single feature reproduces the label. Individual AUCs around 0.90 are high because every feature is a proxy for the hidden segment (see the data dictionary), not because one leaks the outcome. Dropping the five features that describe the current delinquency state (days since last payment, paid / unpaid installments, consecutive delays, max historical delay) costs only 0.005 AUC. On real data those features would need a strict point-in-time cut-off, because they are close to the definition of default.

## Fairness

Group metrics are computed on the test set for every group with at least 30 clients (`reports/metrics.json → groups`).

- **Age.** Default rates fall steeply with age in the simulated data (55% for 18-29, 1.5% for 50+), and the model mirrors that. Removing `age` does not change AUC (0.894 → 0.894). **Recommendation: drop `age` from the production feature set**; it adds legal and reputational risk for no predictive gain. It is kept in v2.0.0 only so the ablation stays reproducible.
- **Sector.** Flag rates follow sector default rates (TRADE 78% flagged vs. 44% defaults; PUBLIC_SECTOR 7% vs. 3%). Sector also drives the recovery-rate rules, so a bank should check this against its own loss history.
- **Sex (real data).** On the Taiwan benchmark, with sex excluded from the features, recall is 54.0% for women and 53.8% for men at the same threshold.

## Business rules layered on the model

Deterministic and documented in `src/bank_recovery/business_rules.py`:

- BCEAO classification by days overdue (PERFORMING 0-30, WATCH_LIST 31-90, SUBSTANDARD 91-180, DOUBTFUL 181-360, LOSS > 360) and provision rates (1 / 20 / 50 / 75 / 100%).
- 30-day projection of days overdue: a **heuristic** step function of the default probability, not a trained model.
- Recovery rate: a base rate per class, adjusted by collateral, sector, seniority, debt ratio, incidents, savings and payment history, clamped to [1%, 100%].
- Strategy, urgency and channel from the projected class.

## Monitoring

The model file stores a reference profile of the training data. `bank-recovery-drift new_batch.csv` (or `make drift`) reports the Population Stability Index for every feature and for the predicted score: below 0.1 is stable, 0.1 to 0.25 needs monitoring, above 0.25 calls for retraining.

## Limitations

- **Synthetic data.** Every headline number on the development set is measured on data whose generating process is known. The Taiwan benchmark shows the pipeline on real data, but its features differ from a UEMOA retail book.
- **Interest rate as a feature.** `avg_interest_rate` is often the strongest single driver of an individual score. In a real bank, rates are priced from an earlier risk assessment, so this feature partly encodes a previous model's opinion.
- **30-day projection and recovery rates** are expert heuristics. They have not been fit to observed outcomes.
- **Cost assumptions** (75,000 FCFA per intervention, 10% of the balance saved by acting early) are illustrative.
- **Age** is a protected-adjacent attribute in many jurisdictions; see the fairness section.
