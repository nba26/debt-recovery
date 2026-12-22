# Debt-Recovery Risk Scoring for BCEAO Banks

[![CI](https://github.com/nba26/debt-recovery/actions/workflows/ci.yml/badge.svg)](https://github.com/nba26/debt-recovery/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)

**Which overdue borrowers should a West African bank call this week, and is each call worth it?**

This project scores a retail loan book for default risk and maps every client to the BCEAO regulatory classes. It computes the provision to set, then recommends a recovery action only when the expected saving beats the cost of acting. On a 1,000-client test portfolio, that rule costs **58% less than contacting everyone** and 20% less than the best fixed probability cut-off.

**[Try the live demo](https://debt-recovery-nba26.streamlit.app)** (it may take a minute to wake up)

**Background:** I started this project as a Machine Learning Intern at **Innov4Africa** (Sep-Dec 2025), for I-SIB, the banking platform the company was building. I have extended it since. All portfolio data is simulated; no bank or client data is used. The first version reached 0.891 ROC AUC and 71% recall; the results below are from the current version.

![Home](assets/home.png)

---

## The problem

UEMOA banks must classify loans by days overdue (PERFORMING → WATCH_LIST → SUBSTANDARD → DOUBTFUL → LOSS) and provision 1% to 100% of the balance accordingly. Collections teams are small, so the practical question is not "who might default?" but **"where does an intervention today save more than it costs?"**

A 5-million-FCFA loan with a 10% default risk and a 200,000-FCFA loan with a 40% risk need very different treatment. A single probability threshold can't express that.

## What it does

| | |
|---|---|
| **Calibrated default probability** | XGBoost + Platt scaling on a held-out split, so 30% really means about 30%. Brier score 0.101 → 0.077. |
| **Cost-based decision** | Flag when `P(default) × balance × 10% > 75,000 FCFA`. Every client gets their own break-even probability. |
| **Per-client explanation** | Top 5 SHAP contributions in every API response. |
| **BCEAO rules** | Current and 30-day projected class, provision, recoverable amount, recovery strategy and channel. |
| **Monitoring** | Population Stability Index (PSI) drift report against a training profile stored inside the model file. |

![Single client assessment](assets/single_client.png)

## Results

Held-out test set, 1,000 clients ([full model card](docs/model_card.md)):

| ROC AUC | Best possible AUC on this data | Recall | Precision | Clients contacted |
|---|---|---|---|---|
| 0.893 | 0.894 | 79% | 45% | 27% |

**Business impact** (interventions + losses on missed defaults, FCFA):

| Policy | Total cost |
|---|---|
| Contact no one | 148.1M |
| Contact everyone | 75.0M |
| Best single probability threshold (0.03) | 39.6M |
| **Expected-value rule (production)** | **31.7M** |

The expected-value rule also wins in all 12 scenarios of a sensitivity grid (intervention cost 25k to 300k FCFA, saved share 5% to 15%).

![Cost of decision policies](assets/decision_cost.png)

**On real data.** The same pipeline on the 30,000-client [Taiwan credit default dataset](https://www.openml.org/d/42477) reaches a CV AUC of 0.784. XGBoost beats logistic regression there (0.784 vs. 0.724), while on the simulated data they tie (0.921 vs. 0.924). Calibration cuts the Brier score from 0.180 to 0.136, and recall is the same for women and men (54.0% vs. 53.8%) with sex excluded from the features.

## Key decisions

- **Expected value over a threshold.** The cost-optimal global threshold swings from 0.02 to 0.66 as the cost assumptions change. The per-client rule is stable and explainable to a credit officer ("acting pays off above 6% for this balance").
- **Calibrate before deciding.** `scale_pos_weight=6` makes raw XGBoost scores too high. Expected-value maths needs real probabilities, so a sigmoid calibrator is fit on data the trees never saw.
- **Measure the ceiling.** The generator writes each client's true default probability. Scoring with it gives an AUC of 0.894 and the model reaches 0.893, so more tuning would be wasted effort.
- **Check for leakage instead of assuming.** No single feature reproduces the label. Retraining without the five delinquency-state features costs only 0.005 AUC.
- **Age adds nothing.** Retraining without `age` gives the same AUC (0.894). The recommendation is to drop it in production; it is kept in v2.0.0 so the ablation stays reproducible.

## Architecture

```mermaid
flowchart LR
    gen[data_generation.py<br/>simulated portfolio] --> train[train.py<br/>CV · calibration · cost analysis]
    taiwan[(OpenML 42477<br/>Taiwan credit)] --> bench[benchmarks/taiwan_credit.py]
    train --> model[(models/recovery_model.joblib<br/>pipeline + calibrator + drift profile)]
    train --> reports[(reports/<br/>metrics.json · figures)]
    model --> api[FastAPI<br/>/predict · /predict/batch]
    api --> rules[business_rules.py<br/>BCEAO class · provision · strategy]
    api --> ui[Streamlit app]
    model -. fallback when API is down .-> ui
    reports --> ui
    model --> drift[monitoring.py<br/>PSI drift report]
```

```
src/bank_recovery/
  config.py           paths, features, BCEAO tables, cost assumptions (env-overridable)
  data_generation.py  simulated BCEAO/UEMOA portfolio
  model.py            pipeline, calibration, expected-value flagging, SHAP explanations
  business_rules.py   classification, provisions, recovery rate, strategy
  evaluation.py       metrics, policy costs, CV comparison, leakage and group checks
  train.py            end-to-end training; writes the model and reports/
  figures.py          ROC/PR, calibration, cost curve, confusion matrix, SHAP, groups
  monitoring.py       PSI drift report (CLI: bank-recovery-drift)
  schemas.py, api.py  FastAPI service
app/                  Streamlit multipage app (Home + 5 pages)
benchmarks/           real-data benchmark
tests/                112 tests: business rules, model, API, Streamlit pages
```

## Quick start

With Docker (the model is trained during the build):

```bash
docker compose up --build
# API  → http://localhost:8000/docs
# App  → http://localhost:8501
```

Locally (Python 3.12+):

```bash
python -m venv venv && source venv/bin/activate
make install
make train          # data + CV comparison + calibrated model + reports/figures
make serve          # API on :8000
make app            # Streamlit on :8501 (in another terminal)
```

Other targets: `make test`, `make lint`, `make typecheck`, `make benchmark`, `make drift`, `make help`.

## API

```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @- <<'EOF' | jq '{deterioration_probability, break_even_probability, flagged_for_action, strategy}'
{"age": 35, "seniority_months": 36, "monthly_income": 800000, "num_dependents": 2,
 "num_active_loans": 2, "total_loans_amount": 15000000, "remaining_balance": 5000000,
 "debt_ratio": 0.35, "main_account_balance": 150000, "num_accounts": 2,
 "transactions_3months": 45, "avg_transaction_amount": 75000, "overdrafts_6months": 0,
 "avg_loan_duration_months": 48, "avg_interest_rate": 0.08, "total_installments": 96,
 "paid_installments": 60, "unpaid_installments": 36, "days_since_last_payment": 45,
 "on_time_payment_rate": 0.85, "consecutive_delays": 1, "max_historical_delay_days": 60,
 "credit_requests_12months": 1, "credit_utilization_rate": 0.65, "payment_incidents": 0,
 "collateral_type": "GUARANTEE", "business_sector": "PUBLIC_SECTOR"}
EOF
```

```json
{
  "deterioration_probability": 0.0218,
  "break_even_probability": 0.15,
  "flagged_for_action": false,
  "strategy": "Active Monitoring"
}
```

Batch scoring (up to 500 clients), an optional API key, rate limiting and all response fields are covered in the [API reference](docs/api.md).

![API docs](assets/api_docs.png)

## Limitations

- **The development data is simulated.** Defaults depend only on a hidden risk segment, collateral and sector, so the 0.89 AUC says more about the generator than about real borrowers. The Taiwan benchmark is the honest real-world number; a bank would retrain on its own history.
- **Interest rate is a pricing proxy.** `avg_interest_rate` is often the strongest driver of an individual score. In practice rates are set from an earlier risk assessment, so this feature partly encodes a previous model.
- **The 30-day projection and recovery rates are heuristics** written from domain rules, not models fit to observed recoveries.
- **Cost assumptions are illustrative.** 75,000 FCFA per intervention and 10% of the balance saved are environment variables, and the sensitivity grid shows how results move.
- **Age** is a sensitive attribute; see [fairness](docs/model_card.md#fairness).

## Documentation

- [Model card](docs/model_card.md): data, training, metrics, calibration, decision rule, leakage, fairness, limitations
- [Data dictionary](docs/data_dictionary.md): every column and how the data is generated
- [API reference](docs/api.md): endpoints, configuration, request and response
- [Deployment](docs/deployment.md): Streamlit Community Cloud, Render, any container host

---

Ndeye Ba · v2.0.0
