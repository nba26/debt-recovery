# API reference

FastAPI service in `src/bank_recovery/api.py`. Interactive docs at `/docs` (Swagger) and `/redoc`.

```bash
make serve                       # or: bank-recovery-api / docker compose up
open http://localhost:8000/docs
```

## Configuration

| Variable | Default | Effect |
|---|---|---|
| `MODEL_PATH` | `models/recovery_model.joblib` | Model loaded at startup. `/health` returns 503 if it is missing. |
| `API_KEY` | unset | When set, `/predict*` require the header `X-API-Key: <value>`. |
| `RATE_LIMIT_PER_MINUTE` | 120 | Per-IP limit on `/predict*` (0 disables). Returns 429. |
| `CORS_ORIGINS` | `*` | Comma-separated allowed origins. |
| `INTERVENTION_COST_FCFA` | 75000 | Cost of one recovery action, used by the decision rule at training time. |
| `EARLY_ACTION_SAVED_SHARE` | 0.10 | Share of the balance saved by acting early. |
| `HOST` / `PORT` | 0.0.0.0 / 8000 | Used by `bank-recovery-api`. |
| `LOG_LEVEL` | INFO | One log line per request: method, path, status, latency, client IP. |

## Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/` | Status message and link to `/docs` |
| GET | `/health` | Liveness + model status (503 when no model is loaded) |
| GET | `/model/info` | Model version, test metrics, decision rule, cost assumptions |
| POST | `/predict` | Score one client |
| POST | `/predict/batch` | Score 1-500 clients: `{"clients": [...]}` |
| GET | `/classifications` | BCEAO classes, day ranges, provision rates |
| GET | `/sectors` | Accepted business sectors |
| GET | `/collaterals` | Accepted collateral types |

## Request

All 27 features are required; `client_id` and `account_id` are optional. Sector and collateral are case-insensitive (`"public sector"` → `PUBLIC_SECTOR`). Invalid input returns 422 with the failing field.

```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "client_id": "CLI000123",
    "age": 35, "seniority_months": 36, "monthly_income": 800000, "num_dependents": 2,
    "num_active_loans": 2, "total_loans_amount": 15000000, "remaining_balance": 5000000,
    "debt_ratio": 0.35, "main_account_balance": 150000, "num_accounts": 2,
    "transactions_3months": 45, "avg_transaction_amount": 75000, "overdrafts_6months": 0,
    "avg_loan_duration_months": 48, "avg_interest_rate": 0.08,
    "total_installments": 96, "paid_installments": 60, "unpaid_installments": 36,
    "days_since_last_payment": 45, "on_time_payment_rate": 0.85, "consecutive_delays": 1,
    "max_historical_delay_days": 60, "credit_requests_12months": 1,
    "credit_utilization_rate": 0.65, "payment_incidents": 0,
    "collateral_type": "GUARANTEE", "business_sector": "PUBLIC_SECTOR"
  }'
```

## Response

```json
{
  "client_id": "CLI000123",
  "current_delay_days": 45,
  "current_classification": "WATCH_LIST",
  "remaining_balance_fcfa": 5000000,
  "business_sector": "PUBLIC_SECTOR",
  "collateral_type": "GUARANTEE",
  "deterioration_probability": 0.0218,
  "expected_saving_fcfa": 10924,
  "intervention_cost_fcfa": 75000,
  "break_even_probability": 0.15,
  "flagged_for_action": false,
  "ml_risk": "Low",
  "estimated_delay_days_30d": 36,
  "future_classification_30d": "WATCH_LIST",
  "estimated_recoverable_amount": 5000000,
  "recovery_rate": 1.0,
  "provision_to_set": 1000000,
  "provision_rate": 0.2,
  "strategy": "Active Monitoring",
  "immediate_action": "Regular reminders + payment verification",
  "urgency": "Medium",
  "channel": "Email/SMS + Call if no response",
  "top_risk_factors": [
    {"feature": "avg_interest_rate", "value": 0.08, "contribution": -1.3394, "effect": "decreases risk"},
    {"feature": "business_sector", "value": "PUBLIC_SECTOR", "contribution": -0.5138, "effect": "decreases risk"}
  ]
}
```

| Field | Meaning |
|---|---|
| `deterioration_probability` | Calibrated P(default) |
| `expected_saving_fcfa` | P(default) × balance × saved share |
| `break_even_probability` | P(default) above which acting pays off for this balance |
| `flagged_for_action` | `expected_saving_fcfa > intervention_cost_fcfa` |
| `ml_risk` | Display band: Low < 10% ≤ Medium < 40% ≤ High. Independent of the action flag. |
| `estimated_delay_days_30d`, `future_classification_30d` | Heuristic 30-day projection |
| `provision_to_set`, `provision_rate` | BCEAO provision for the projected class |
| `top_risk_factors` | Top 5 SHAP contributions (log-odds); positive raises risk |

The batch endpoint returns `{"client_count", "flagged_count", "predictions": [...]}`. Predictions are in the same order as the input.
