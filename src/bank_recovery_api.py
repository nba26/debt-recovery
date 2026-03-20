from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from typing import Optional, List
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
import logging
import uvicorn
from bank_recovery_model import BankRecoveryModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Bank Recovery API ISIB",
    description="ML prediction system for loan debt recovery ",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # in production, specify allowed domains
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

try:
    data = joblib.load("recovery_model.pkl")
    model = BankRecoveryModel()

    model.pipeline = data["pipeline"]
    model.feature_names = data["feature_names"]
    model.categorical_features = data["categorical_features"]
    model.numerical_features = data["numerical_features"]

    logger.info("Model loaded successfully.")
except FileNotFoundError:
    logger.error("File recovery_model.pkl not found")
    model = None
except Exception as e:
    logger.error(f"Error loading model: {str(e)}")
    model = None


class ClientInput(BaseModel):

    # Identifiers
    client_id: Optional[str] = Field(None, description="Unique client identifier")
    account_id: Optional[str] = Field(None, description="Account identifier")

    # Client profile
    age: int = Field(..., ge=18, le=100, description="Client age")
    seniority_months: int = Field(..., ge=0, description="Account seniority (months)")
    monthly_income: float = Field(..., gt=0, description="Monthly income (FCFA)")
    num_dependents: int = Field(..., ge=0, description="Number of dependents")

    # Loan information
    num_active_loans: int = Field(..., ge=0, description="Number of active loans")
    total_loans_amount: float = Field(..., ge=0, description="Total amount of all loans (FCFA)")
    remaining_balance: float = Field(..., ge=0, description="Remaining balance due (FCFA)")
    debt_ratio: float = Field(..., ge=0, description="Debt ratio (may exceed 1.0 in case of over-indebtedness)")

    # Banking information
    main_account_balance: float = Field(..., description="Main account balance (FCFA)")
    num_accounts: int = Field(..., ge=1, description="Number of bank accounts")
    transactions_3months: int = Field(..., ge=0, description="Number of transactions over 3 months")
    avg_transaction_amount: float = Field(..., ge=0, description="Average transaction amount (FCFA)")
    overdrafts_6months: int = Field(..., ge=0, description="Number of overdrafts over 6 months")

    # Installment information
    avg_loan_duration_months: float = Field(..., gt=0, description="Average loan duration (months)")
    avg_interest_rate: float = Field(..., ge=0, le=1, description="Average interest rate (0-1)")
    total_installments: int = Field(..., ge=1, description="Total number of installments")
    paid_installments: int = Field(..., ge=0, description="Number of paid installments")
    unpaid_installments: int = Field(..., ge=0, description="Number of unpaid installments")

    # Payment history
    days_since_last_payment: int = Field(..., ge=0, description="Days since last payment")
    on_time_payment_rate: float = Field(..., ge=0, le=1, description="On-time payment rate (0-1)")
    consecutive_delays: int = Field(..., ge=0, description="Number of consecutive delays")
    max_historical_delay_days: int = Field(..., ge=0, description="Maximum historical delay (days)")
    credit_requests_12months: int = Field(..., ge=0, description="Number of credit requests over 12 months")
    credit_utilization_rate: float = Field(..., ge=0, description="Credit utilization rate (may exceed 1.0 if limit is exceeded)")
    payment_incidents: int = Field(..., ge=0, description="Number of payment incidents")

    # Sector and collateral information
    collateral_type: str = Field(..., description="Loan collateral type")
    business_sector: str = Field(..., description="Client business sector")

    @field_validator('business_sector')
    def validate_sector(cls, v):
        valid_sectors = [
            'PUBLIC_SECTOR', 'REGULATED_SECTOR', 'INDUSTRY',
            'TELECOMS', 'SERVICES', 'TRADE', 'CONSTRUCTION', 'TRANSPORT',
            'AGRICULTURE', 'INFORMAL'
        ]
        v_normalized = v.replace(' ', '_').replace('-', '_').upper()
        if v_normalized not in valid_sectors:
            raise ValueError(f"Sector must be one of: {', '.join(valid_sectors)}")
        return v_normalized

    @field_validator('collateral_type')
    def validate_collateral(cls, v):
        valid_collaterals = ['MORTGAGE', 'GUARANTEE', 'PLEDGE', 'NONE']
        v_normalized = v.replace(' ', '_').replace('-', '_').upper()
        if v_normalized not in valid_collaterals:
            raise ValueError(f"Collateral must be one of: {', '.join(valid_collaterals)}")
        return v_normalized

    class Config:
        json_schema_extra = {
            "example": {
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
                "business_sector": "PUBLIC_SECTOR"
            }
        }


class PredictionOutput(BaseModel):
    # Current state
    current_delay_days: int
    current_classification: str
    remaining_balance_fcfa: int
    business_sector: str
    collateral_type: str

    # ML predictions
    deterioration_probability: float
    ml_risk: str
    estimated_delay_days_30d: int
    future_classification_30d: str

    # Financials
    estimated_recoverable_amount: int
    recovery_rate: float
    provision_to_set: int
    provision_rate: float

    # Recommended actions
    strategy: str
    immediate_action: str
    urgency: str
    channel: str


class HealthResponse(BaseModel):
    status: str
    message: str
    timestamp: str
    model_loaded: bool


class BatchPredictionInput(BaseModel):
    clients: List[ClientInput] = Field(..., min_items=1, max_items=100)

    model_config = {
        "json_schema_extra": {
            "example": {
                "clients": [
                    {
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
                        "days_since_last_payment": 20,
                        "on_time_payment_rate": 0.92,
                        "consecutive_delays": 0,
                        "max_historical_delay_days": 15,
                        "credit_requests_12months": 1,
                        "credit_utilization_rate": 0.40,
                        "payment_incidents": 0,
                        "collateral_type": "GUARANTEE",
                        "business_sector": "PUBLIC_SECTOR"
                    },
                    {
                        "client_id": "CLI000456",
                        "account_id": "CPT000456",
                        "age": 29,
                        "seniority_months": 14,
                        "monthly_income": 320000,
                        "num_dependents": 5,
                        "num_active_loans": 3,
                        "total_loans_amount": 9000000,
                        "remaining_balance": 7500000,
                        "debt_ratio": 0.88,
                        "main_account_balance": -45000,
                        "num_accounts": 1,
                        "transactions_3months": 9,
                        "avg_transaction_amount": 18000,
                        "overdrafts_6months": 6,
                        "avg_loan_duration_months": 24,
                        "avg_interest_rate": 0.17,
                        "total_installments": 24,
                        "paid_installments": 8,
                        "unpaid_installments": 16,
                        "days_since_last_payment": 95,
                        "on_time_payment_rate": 0.38,
                        "consecutive_delays": 7,
                        "max_historical_delay_days": 110,
                        "credit_requests_12months": 4,
                        "credit_utilization_rate": 1.10,
                        "payment_incidents": 9,
                        "collateral_type": "NONE",
                        "business_sector": "INFORMAL"
                    }
                ]
            }
        }
    }


# API Endpoints


@app.get("/")
async def root():
    return {
        "message": "Bank Recovery API ISIB is operational"
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded"
        )

    return {
        "status": "healthy",
        "message": "API and model are operational",
        "timestamp": datetime.now().isoformat(),
        "model_loaded": True
    }


@app.post("/predict", response_model=PredictionOutput, tags=["Prediction"])
async def predict_recovery(client: ClientInput):
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded"
        )

    try:
        client_dict = client.model_dump()
        client_df = pd.DataFrame([client_dict])

        result = model.predict_recovery(client_df)

        logger.info(f"Prediction successful for client {client.client_id}")

        return result

    except Exception as e:
        logger.error(f"Error during prediction: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error during prediction: {str(e)}"
        )


@app.post("/predict/batch", tags=["Batch Predictions"])
async def predict_batch(batch: BatchPredictionInput):
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded"
        )

    try:
        results = []

        for client in batch.clients:
            client_dict = client.model_dump()
            client_df = pd.DataFrame([client_dict])
            result = model.predict_recovery(client_df)

            result['client_id'] = client.client_id
            results.append(result)

        logger.info(f"Batch predictions successful for {len(results)} clients")

        return {
            "client_count": len(results),
            "predictions": results
        }

    except Exception as e:
        logger.error(f"Error during batch predictions: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error during batch predictions: {str(e)}"
        )


@app.get("/classifications", tags=["Reference"])
async def get_classifications():
    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded"
        )

    return {
        "classifications": {
            "PERFORMING": {
                "days_overdue": "0-30 days",
                "provision_rate": "1%",
                "description": "Sound receivable, no significant delay"
            },
            "WATCH_LIST": {
                "days_overdue": "31-90 days",
                "provision_rate": "20%",
                "description": "Receivable requiring enhanced monitoring"
            },
            "SUBSTANDARD": {
                "days_overdue": "91-180 days",
                "provision_rate": "50%",
                "description": "Weakened receivable, repayment at risk"
            },
            "DOUBTFUL": {
                "days_overdue": "181-360 days",
                "provision_rate": "75%",
                "description": "Impaired receivable, recovery unlikely without action"
            },
            "LOSS": {
                "days_overdue": ">360 days",
                "provision_rate": "100%",
                "description": "Unrecoverable receivable, full provision required"
            }
        }
    }


@app.get("/sectors", tags=["Reference"])
async def get_sectors():
    return {
        "sectors": [
            "PUBLIC_SECTOR",
            "REGULATED_SECTOR",
            "INDUSTRY",
            "TELECOMS",
            "SERVICES",
            "TRADE",
            "CONSTRUCTION",
            "TRANSPORT",
            "AGRICULTURE",
            "INFORMAL"
        ]
    }


@app.get("/collaterals", tags=["Reference"])
async def get_collaterals():
    return {
        "collaterals": [
            "MORTGAGE",
            "GUARANTEE",
            "PLEDGE",
            "NONE"
        ]
    }


if __name__ == "__main__":
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000,
        log_level="info"
    )
