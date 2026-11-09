"""Central configuration: paths, feature lists, regulatory tables and cost assumptions."""

from __future__ import annotations

import logging
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = Path(os.getenv("DATA_PATH", PROJECT_ROOT / "data" / "dataset_bank_recovery.csv"))
MODEL_PATH = Path(os.getenv("MODEL_PATH", PROJECT_ROOT / "models" / "recovery_model.joblib"))
REPORTS_DIR = Path(os.getenv("REPORTS_DIR", PROJECT_ROOT / "reports"))
FIGURES_DIR = REPORTS_DIR / "figures"

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI")  # tracking is skipped when unset
MLFLOW_EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "bank_recovery")

RANDOM_STATE = 42
TARGET = "PAYMENT_DEFAULT"

# Never used as model inputs. `true_default_prob` is the generator's ground-truth
# probability, kept only to measure how close the model gets to the best possible score.
NON_FEATURE_COLUMNS = ["client_id", "account_id", TARGET, "true_default_prob"]

CATEGORICAL_FEATURES = ["collateral_type", "business_sector"]
NUMERICAL_FEATURES = [
    "age",
    "seniority_months",
    "monthly_income",
    "num_dependents",
    "num_active_loans",
    "total_loans_amount",
    "remaining_balance",
    "debt_ratio",
    "main_account_balance",
    "num_accounts",
    "transactions_3months",
    "avg_transaction_amount",
    "overdrafts_6months",
    "avg_loan_duration_months",
    "avg_interest_rate",
    "total_installments",
    "paid_installments",
    "unpaid_installments",
    "days_since_last_payment",
    "on_time_payment_rate",
    "consecutive_delays",
    "max_historical_delay_days",
    "credit_requests_12months",
    "credit_utilization_rate",
    "payment_incidents",
]
FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

# Features that describe the current delinquency state. In a real bank these are close
# to the definition of default itself, so the leakage ablation retrains without them.
DELINQUENCY_STATE_FEATURES = [
    "days_since_last_payment",
    "unpaid_installments",
    "paid_installments",
    "consecutive_delays",
    "max_historical_delay_days",
]

SECTORS = [
    "PUBLIC_SECTOR",
    "REGULATED_SECTOR",
    "INDUSTRY",
    "TELECOMS",
    "SERVICES",
    "TRADE",
    "CONSTRUCTION",
    "TRANSPORT",
    "AGRICULTURE",
    "INFORMAL",
]
COLLATERALS = ["MORTGAGE", "GUARANTEE", "PLEDGE", "NONE"]

# BCEAO classification by days overdue (inclusive bounds) and regulatory provision rates
CLASSIFICATION_THRESHOLDS: dict[str, tuple[float, float]] = {
    "PERFORMING": (0, 30),
    "WATCH_LIST": (31, 90),
    "SUBSTANDARD": (91, 180),
    "DOUBTFUL": (181, 360),
    "LOSS": (361, float("inf")),
}
PROVISION_RATES = {
    "PERFORMING": 0.01,
    "WATCH_LIST": 0.20,
    "SUBSTANDARD": 0.50,
    "DOUBTFUL": 0.75,
    "LOSS": 1.00,
}
CLASSIFICATION_DESCRIPTIONS = {
    "PERFORMING": "Sound receivable, no significant delay",
    "WATCH_LIST": "Receivable requiring enhanced monitoring",
    "SUBSTANDARD": "Weakened receivable, repayment at risk",
    "DOUBTFUL": "Impaired receivable, recovery unlikely without action",
    "LOSS": "Unrecoverable receivable, full provision required",
}

XGB_PARAMS = {
    "colsample_bytree": 0.9,
    "learning_rate": 0.03,
    "max_depth": 4,
    "min_child_weight": 10,
    "n_estimators": 200,
    "subsample": 0.8,
    "scale_pos_weight": 6.0,
    "random_state": RANDOM_STATE,
}

# Business cost assumptions used to pick the decision threshold (FCFA).
# A missed default (false negative) loses the share of the balance that an early
# intervention would have saved; a false alarm (false positive) costs one intervention.
INTERVENTION_COST_FCFA = float(os.getenv("INTERVENTION_COST_FCFA", 75_000))
EARLY_ACTION_SAVED_SHARE = float(os.getenv("EARLY_ACTION_SAVED_SHARE", 0.10))

# Display bands on the calibrated default probability (independent of the action threshold)
RISK_BANDS = {"Medium": 0.10, "High": 0.40}


def setup_logging(level: str | None = None) -> None:
    logging.basicConfig(
        level=level or os.getenv("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
