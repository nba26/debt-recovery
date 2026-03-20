# Bank Recovery API I-SIB - Documentation

## Project Structure

```
bank-recovery/
├── bank_recovery_api.py       # Main FastAPI API
├── interface.py               # Streamlit demo interface
├── bank_recovery_model.py     # Business logic and ML model
├── recovery_model.pkl         # Saved ML pipeline (XGBoost)
├── dataset_bank_recovery.csv  # Simulated BCEAO/UEMOA dataset
├── requirements.txt           # API/Model dependencies
├── requirements_streamlit.txt # Interface dependencies
├── Dockerfile                 # Docker configuration
├── docker-compose.yml         # MLflow tracking server
└── README.md                  # This documentation
```

---

## File Descriptions

### 1. `bank_recovery_api.py`

**Role**: FastAPI REST API for ML predictions in production

**Endpoints**:
- `GET /` — Welcome message
- `GET /health` — API and model health check
- `POST /predict` — Predict risk for 1 client
- `POST /predict/batch` — Predict risk for up to 100 clients
- `GET /classifications` — BCEAO classification reference
- `GET /sectors` — List of business sectors
- `GET /collaterals` — Supported collateral types

**Usage**:
```bash
python bank_recovery_api.py
# Available at http://localhost:8000
# Swagger docs: http://localhost:8000/docs
```

---

### 2. `interface.py`

**Role**: Streamlit web interface for demo and testing

**Pages**:
- **Single Client Prediction** — Form for 1 client
- **Batch Analysis** — Upload CSV for batch analysis
- **Decision Process** — Model decision flow
- **Statistics** — Visualizations and metrics
- **About** — Project description

**Usage**:
```bash
streamlit run interface.py
# Available at http://localhost:8501
```

---

### 3. `bank_recovery_model.py`

**Role**: ML business logic — main model class

**Class `BankRecoveryModel`**:
- Data preprocessing (imputation, encoding, scaling)
- XGBoost training with GridSearchCV
- Default probability prediction
- BCEAO classification (5 categories by delay days)
- Recovery strategy recommendations
- Provision and recoverable amount calculation

**Main methods**:
- `train(X, y)` — Train the model
- `predict_recovery(client_df)` — Predict and classify
- `_classify_by_delay(days_late)` — Map BCEAO category
- `_determine_strategy(...)` — Recovery strategy

**Pipeline architecture**:
```
Raw data
    ↓
[ColumnTransformer]
├─ Numerical : Imputation + RobustScaler
└─ Categorical : Imputation + OneHotEncoder
    ↓
[XGBoost Classifier]
    ↓
Default probability (0–1)
    ↓
[BCEAO business logic]
    ↓
Classification + Recommendations
```

---

### 4. `recovery_model.pkl`

**Role**: Saved ML pipeline (trained model)

**Contents**:
- Full sklearn pipeline (preprocessing + XGBoost)
- Feature names list
- Categorical and numerical feature lists

**Loading**:
```python
import joblib
data = joblib.load("recovery_model.pkl")
pipeline = data["pipeline"]
feature_names = data["feature_names"]
predictions = pipeline.predict(X_test)
```

**Performance**:
- Recall: 70% (default detection)
- AUC-ROC: 0.89
- Precision: 85%
- Trained on 5,000 simulated clients

---

### 5. `dataset_bank_recovery.csv`

**Role**: Simulated BCEAO/UEMOA dataset for development

**Contents**: 5,000 simulated retail clients, 28 features + 1 target

**Columns**:

| Column | Description |
|--------|-------------|
| `client_id` | Unique client identifier |
| `account_id` | Account identifier |
| `age` | Client age |
| `seniority_months` | Banking seniority (months) |
| `monthly_income` | Monthly income (FCFA) |
| `num_dependents` | Number of dependents |
| `num_active_loans` | Number of active loans |
| `total_loans_amount` | Total loan amount (FCFA) |
| `remaining_balance` | Remaining balance due (FCFA) |
| `debt_ratio` | Debt-to-income ratio |
| `main_account_balance` | Main account balance (FCFA) |
| `num_accounts` | Number of bank accounts |
| `transactions_3months` | Transactions in last 3 months |
| `avg_transaction_amount` | Average transaction amount (FCFA) |
| `overdrafts_6months` | Overdrafts in last 6 months |
| `avg_loan_duration_months` | Average loan duration (months) |
| `avg_interest_rate` | Average interest rate |
| `total_installments` | Total number of installments |
| `paid_installments` | Number of paid installments |
| `unpaid_installments` | Number of unpaid installments |
| `days_since_last_payment` | Days since last payment |
| `on_time_payment_rate` | On-time payment rate (0–1) |
| `consecutive_delays` | Number of consecutive delays |
| `max_historical_delay_days` | Maximum historical delay (days) |
| `credit_requests_12months` | Credit requests in last 12 months |
| `credit_utilization_rate` | Credit utilization rate (0–1+) |
| `payment_incidents` | Number of payment incidents |
| `collateral_type` | MORTGAGE, GUARANTEE, PLEDGE, NONE |
| `business_sector` | PUBLIC_SECTOR, REGULATED_SECTOR, INDUSTRY, TELECOMS, SERVICES, TRADE, CONSTRUCTION, TRANSPORT, AGRICULTURE, INFORMAL |
| `PAYMENT_DEFAULT` | Target: 0 (no default) or 1 (default) |

---

## Quick Start

### Option 1 — Local

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Start API
python bank_recovery_api.py
# → API available at http://localhost:8000

# 3. (Optional) Start interface
pip install -r requirements_streamlit.txt
streamlit run interface.py
# → Interface available at http://localhost:8501
```

### Option 2 — Docker

```bash
# 1. Build image
docker build -t bank-recovery-api:1.0.0 .

# 2. Run container
docker run -d -p 8000:8000 --name bank-recovery-api bank-recovery-api:1.0.0

# 3. Check logs
docker logs bank-recovery-api

# 4. Test API
curl http://localhost:8000/health
```

---

## API Usage Example

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 35,
    "seniority_months": 36,
    "monthly_income": 800000,
    "num_dependents": 2,
    "num_active_loans": 2,
    "total_loans_amount": 15000000,
    "remaining_balance": 5000000,
    "debt_ratio": 0.35,
    "main_account_balance": 150000,
    "num_accounts": 2,
    "transactions_3months": 45,
    "avg_transaction_amount": 75000,
    "overdrafts_6months": 0,
    "avg_loan_duration_months": 48,
    "avg_interest_rate": 0.08,
    "total_installments": 96,
    "paid_installments": 60,
    "unpaid_installments": 36,
    "days_since_last_payment": 45,
    "on_time_payment_rate": 0.85,
    "consecutive_delays": 1,
    "max_historical_delay_days": 60,
    "credit_requests_12months": 1,
    "credit_utilization_rate": 0.65,
    "payment_incidents": 0,
    "collateral_type": "GUARANTEE",
    "business_sector": "PUBLIC_SECTOR"
  }'
```

---

## BCEAO Classifications

| Class | Delay (days) | Provision rate |
|-------|-------------|----------------|
| HEALTHY | 0–30 | 1% |
| UNDER_WATCH | 31–90 | 20% |
| PRE_DOUBTFUL | 91–180 | 50% |
| DOUBTFUL | 181–360 | 75% |
| COMPROMISED | > 360 | 100% |

---

**Version**: 1.0.0
**Author**: Ndeye BA
