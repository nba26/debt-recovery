"""Request / response schemas shared by the API and the Streamlit app."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from bank_recovery.config import COLLATERALS, SECTORS

MAX_BATCH_SIZE = 500

EXAMPLE_CLIENT: dict[str, Any] = {
    "client_id": "CLI000123",
    "account_id": "CPT000123",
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
    "business_sector": "PUBLIC_SECTOR",
}


def _normalize(value: str) -> str:
    return value.strip().replace(" ", "_").replace("-", "_").upper()


class ClientInput(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": EXAMPLE_CLIENT})

    client_id: str | None = Field(None, description="Unique client identifier")
    account_id: str | None = Field(None, description="Account identifier")

    age: int = Field(..., ge=18, le=100)
    seniority_months: int = Field(..., ge=0, description="Banking seniority (months)")
    monthly_income: float = Field(..., gt=0, description="Monthly income (FCFA)")
    num_dependents: int = Field(..., ge=0)

    num_active_loans: int = Field(..., ge=0)
    total_loans_amount: float = Field(..., ge=0, description="FCFA")
    remaining_balance: float = Field(..., ge=0, description="FCFA")
    debt_ratio: float = Field(..., ge=0, description="Debt-to-income ratio (can exceed 1)")

    main_account_balance: float = Field(..., description="FCFA, negative when overdrawn")
    num_accounts: int = Field(..., ge=1)
    transactions_3months: int = Field(..., ge=0)
    avg_transaction_amount: float = Field(..., ge=0, description="FCFA")
    overdrafts_6months: int = Field(..., ge=0)

    avg_loan_duration_months: float = Field(..., ge=0)
    avg_interest_rate: float = Field(..., ge=0, le=1, description="Fraction, e.g. 0.12 for 12%")
    total_installments: int = Field(..., ge=0)
    paid_installments: int = Field(..., ge=0)
    unpaid_installments: int = Field(..., ge=0)

    days_since_last_payment: int = Field(..., ge=0)
    on_time_payment_rate: float = Field(..., ge=0, le=1)
    consecutive_delays: int = Field(..., ge=0)
    max_historical_delay_days: int = Field(..., ge=0)
    credit_requests_12months: int = Field(..., ge=0)
    credit_utilization_rate: float = Field(..., ge=0, description="Can exceed 1 when over the limit")
    payment_incidents: int = Field(..., ge=0)

    collateral_type: str = Field(..., description=" | ".join(COLLATERALS))
    business_sector: str = Field(..., description=" | ".join(SECTORS))

    @field_validator("business_sector")
    @classmethod
    def validate_sector(cls, v: str) -> str:
        v = _normalize(v)
        if v not in SECTORS:
            raise ValueError(f"Sector must be one of: {', '.join(SECTORS)}")
        return v

    @field_validator("collateral_type")
    @classmethod
    def validate_collateral(cls, v: str) -> str:
        v = _normalize(v)
        if v not in COLLATERALS:
            raise ValueError(f"Collateral must be one of: {', '.join(COLLATERALS)}")
        return v


class RiskFactor(BaseModel):
    feature: str
    value: Any
    contribution: float
    effect: Literal["increases risk", "decreases risk"]


class PredictionOutput(BaseModel):
    client_id: str | None = None
    current_delay_days: int
    current_classification: str
    remaining_balance_fcfa: int
    business_sector: str
    collateral_type: str

    deterioration_probability: float = Field(..., description="Calibrated probability of payment default")
    expected_saving_fcfa: int = Field(..., description="P(default) x balance x share saved by early action")
    intervention_cost_fcfa: int
    break_even_probability: float = Field(..., description="Probability above which acting pays off for this balance")
    flagged_for_action: bool = Field(..., description="Expected saving exceeds the intervention cost")
    ml_risk: Literal["Low", "Medium", "High"]
    estimated_delay_days_30d: int
    future_classification_30d: str

    estimated_recoverable_amount: int
    recovery_rate: float
    provision_to_set: int
    provision_rate: float

    strategy: str
    immediate_action: str
    urgency: str
    channel: str
    top_risk_factors: list[RiskFactor] = []


class BatchPredictionInput(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": {"clients": [EXAMPLE_CLIENT]}})
    clients: list[ClientInput] = Field(..., min_length=1, max_length=MAX_BATCH_SIZE)


class BatchPredictionOutput(BaseModel):
    client_count: int
    flagged_count: int
    predictions: list[PredictionOutput]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str | None
    api_version: str
    timestamp: str
