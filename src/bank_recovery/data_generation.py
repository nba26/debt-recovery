"""Simulated BCEAO/UEMOA retail loan portfolio.

Each client gets a hidden risk segment (low / medium / high) that drives every feature
and the default outcome. The ground-truth default probability is kept in
`true_default_prob` so the model can be compared against the best achievable score.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from bank_recovery.config import DATA_PATH, RANDOM_STATE, setup_logging

logger = logging.getLogger(__name__)

N_CLIENTS = 5000


def generate_ml_dataset(n: int = N_CLIENTS, seed: int = RANDOM_STATE) -> pd.DataFrame:
    np.random.seed(seed)

    data = []

    for i in range(n):
        client_id = f"CLI{str(i + 1).zfill(6)}"
        account_id = f"CPT{str(i + 1).zfill(6)}"

        # Hidden segmentation for consistency
        actual_risk = np.random.choice(["low", "medium", "high"], p=[0.65, 0.25, 0.10])

        # Realistic West Africa distribution according to risk profile
        if actual_risk == "low":
            # Low-risk clients → stable sectors
            business_sector = np.random.choice(
                ["PUBLIC_SECTOR", "REGULATED_SECTOR", "INDUSTRY", "TELECOMS", "SERVICES"],
                p=[0.40, 0.20, 0.15, 0.10, 0.15],
            )
        elif actual_risk == "medium":
            # Medium-risk clients → mixed sectors
            business_sector = np.random.choice(
                ["PUBLIC_SECTOR", "SERVICES", "TRADE", "CONSTRUCTION", "TRANSPORT", "INDUSTRY"],
                p=[0.15, 0.20, 0.30, 0.15, 0.10, 0.10],
            )
        else:
            # High-risk clients → volatile sectors
            business_sector = np.random.choice(
                ["TRADE", "AGRICULTURE", "TRANSPORT", "INFORMAL", "CONSTRUCTION"], p=[0.30, 0.25, 0.20, 0.15, 0.10]
            )

        # 1. AGE
        if actual_risk == "low":
            age = np.random.randint(35, 65)
        elif actual_risk == "medium":
            age = np.random.randint(28, 50)
        else:
            age = np.random.randint(25, 38)

        # 2. BANKING SENIORITY
        if actual_risk == "low":
            seniority = np.random.randint(60, 240)
        elif actual_risk == "medium":
            seniority = np.random.randint(18, 72)
        else:
            seniority = np.random.randint(3, 24)

        # 3. MONTHLY INCOME
        if business_sector == "PUBLIC_SECTOR":
            base_income = np.random.randint(600000, 3000000)
        elif business_sector == "REGULATED_SECTOR":
            base_income = np.random.randint(800000, 3500000)
        elif business_sector in ["INDUSTRY", "TELECOMS"]:
            base_income = np.random.randint(500000, 2500000)
        elif business_sector == "SERVICES":
            base_income = np.random.randint(300000, 1500000)
        elif business_sector == "TRADE":
            base_income = np.random.randint(200000, 1200000)
        elif business_sector == "CONSTRUCTION":
            base_income = np.random.randint(250000, 1500000)
        elif business_sector == "TRANSPORT":
            base_income = np.random.randint(200000, 1000000)
        elif business_sector == "AGRICULTURE":
            base_income = np.random.randint(150000, 800000)
        else:  # INFORMAL
            base_income = np.random.randint(100000, 500000)

        income = base_income

        # 4. NUMBER OF DEPENDENTS
        num_dependents = np.random.choice([0, 1, 2, 3, 4, 5, 6], p=[0.12, 0.18, 0.25, 0.22, 0.13, 0.07, 0.03])

        # 5. NUMBER OF ACTIVE LOANS (80% have at least 1 loan)
        if actual_risk == "low":
            num_loans = np.random.choice([0, 1, 2], p=[0.10, 0.75, 0.15])
        elif actual_risk == "medium":
            num_loans = np.random.choice([1, 2, 3], p=[0.40, 0.45, 0.15])
        else:
            num_loans = np.random.choice([2, 3, 4, 5], p=[0.30, 0.35, 0.25, 0.10])

        if num_loans == 0:
            # Client with no loans: all loan variables set to 0
            total_loans_amount = 0
            remaining_balance = 0
            debt_ratio = 0.0
            avg_duration = 0
            interest_rate = 0.0
            total_installments = 0
            paid_installments = 0
            unpaid_installments = 0
            days_since_payment = 0
            on_time_payment_rate = 1.0
            consecutive_delays = 0
            max_historical_delay = 0
            credit_utilization = 0.0
            num_incidents = 0
            collateral_type = "NONE"
            adjusted_default_prob = 0.0
            default_val = 0  # IMPOSSIBLE to be in default without a loan

        else:
            # Stable sectors → better collateral accessible
            if business_sector in ["PUBLIC_SECTOR", "REGULATED_SECTOR", "INDUSTRY"]:
                if actual_risk == "low":
                    collateral_type = np.random.choice(
                        ["MORTGAGE", "PLEDGE", "GUARANTEE", "NONE"], p=[0.50, 0.30, 0.15, 0.05]
                    )
                elif actual_risk == "medium":
                    collateral_type = np.random.choice(
                        ["MORTGAGE", "PLEDGE", "GUARANTEE", "NONE"], p=[0.35, 0.35, 0.20, 0.10]
                    )
                else:
                    collateral_type = np.random.choice(
                        ["MORTGAGE", "PLEDGE", "GUARANTEE", "NONE"], p=[0.20, 0.25, 0.30, 0.25]
                    )

            # Trade, Construction, Services → average collateral
            elif business_sector in ["TRADE", "CONSTRUCTION", "SERVICES", "TRANSPORT"]:
                if actual_risk == "low":
                    collateral_type = np.random.choice(
                        ["MORTGAGE", "PLEDGE", "GUARANTEE", "NONE"], p=[0.35, 0.30, 0.25, 0.10]
                    )
                elif actual_risk == "medium":
                    collateral_type = np.random.choice(
                        ["MORTGAGE", "PLEDGE", "GUARANTEE", "NONE"], p=[0.20, 0.30, 0.35, 0.15]
                    )
                else:
                    collateral_type = np.random.choice(
                        ["MORTGAGE", "PLEDGE", "GUARANTEE", "NONE"], p=[0.10, 0.20, 0.30, 0.40]
                    )

            # Agriculture, Informal → little collateral
            else:  # AGRICULTURE, INFORMAL, TELECOMS
                if actual_risk == "low":
                    collateral_type = np.random.choice(
                        ["MORTGAGE", "PLEDGE", "GUARANTEE", "NONE"], p=[0.25, 0.25, 0.30, 0.20]
                    )
                elif actual_risk == "medium":
                    collateral_type = np.random.choice(
                        ["MORTGAGE", "PLEDGE", "GUARANTEE", "NONE"], p=[0.15, 0.20, 0.35, 0.30]
                    )
                else:
                    collateral_type = np.random.choice(
                        ["MORTGAGE", "PLEDGE", "GUARANTEE", "NONE"], p=[0.05, 0.15, 0.25, 0.55]
                    )

            # 6. TOTAL LOANS AMOUNT
            total_loans_amount = int(income * np.random.uniform(5, 30) * num_loans / 2)

            # 7. REMAINING BALANCE
            if actual_risk == "low":
                pct_remaining = np.random.uniform(0.10, 0.45)
            elif actual_risk == "medium":
                pct_remaining = np.random.uniform(0.40, 0.75)
            else:
                pct_remaining = np.random.uniform(0.70, 0.98)
            remaining_balance = int(total_loans_amount * pct_remaining)

            # 8. DEBT RATIO
            if actual_risk == "low":
                debt_ratio = np.random.uniform(0.10, 0.35)
            elif actual_risk == "medium":
                debt_ratio = np.random.uniform(0.30, 0.55)
            else:
                debt_ratio = np.random.uniform(0.50, 0.85)

            # 14. AVERAGE LOAN DURATION
            avg_duration = np.random.choice([12, 24, 36, 48, 60, 72], p=[0.10, 0.20, 0.30, 0.20, 0.15, 0.05])

            # 15. AVERAGE INTEREST RATE
            # Solid collateral = lower rate
            if collateral_type == "MORTGAGE":
                base_rate = np.random.uniform(7.0, 13.0)
            elif collateral_type == "PLEDGE":
                base_rate = np.random.uniform(9.0, 16.0)
            elif collateral_type == "GUARANTEE":
                base_rate = np.random.uniform(11.0, 18.0)
            else:  # NONE
                base_rate = np.random.uniform(15.0, 24.0)

            # Adjustment by sector (BCEAO sectoral risk premium)
            if business_sector in ["PUBLIC_SECTOR", "REGULATED_SECTOR"]:
                base_rate *= 0.85  # Preferential rate
            elif business_sector in ["INDUSTRY", "TELECOMS"]:
                base_rate *= 0.95
            elif business_sector in ["TRADE", "SERVICES"]:
                base_rate *= 1.05
            elif business_sector in ["CONSTRUCTION", "TRANSPORT"]:
                base_rate *= 1.15
            else:  # AGRICULTURE, INFORMAL
                base_rate *= 1.25  # High risk premium

            # Adjustment by actual risk
            if actual_risk == "low":
                interest_rate = base_rate * np.random.uniform(0.85, 1.0)
            elif actual_risk == "medium":
                interest_rate = base_rate * np.random.uniform(0.95, 1.15)
            else:
                interest_rate = base_rate * np.random.uniform(1.10, 1.30)

            # Stored as a fraction (0.12 = 12%), the unit the API accepts
            interest_rate /= 100

            # 16. TOTAL NUMBER OF INSTALLMENTS
            total_installments = avg_duration * num_loans

            # 17. NUMBER OF PAID INSTALLMENTS (consistent with default)
            if actual_risk == "low":
                pct_paid = np.random.uniform(0.85, 1.0)
            elif actual_risk == "medium":
                pct_paid = np.random.uniform(0.60, 0.88)
            else:
                pct_paid = np.random.uniform(0.20, 0.65)
            paid_installments = int(total_installments * pct_paid)

            # 18. NUMBER OF UNPAID INSTALLMENTS
            unpaid_installments = total_installments - paid_installments

            # 19. LAST PAYMENT
            if actual_risk == "low":
                days_since_payment = np.random.randint(1, 35)
            elif actual_risk == "medium":
                days_since_payment = np.random.randint(15, 65)
            else:
                days_since_payment = np.random.randint(45, 180)

            # 19a. ON-TIME PAYMENT RATE
            # Measures punctuality (how many installments paid on time)
            if actual_risk == "low":
                # Excellent history: 90-100% on time
                on_time_payment_rate = np.random.uniform(0.90, 1.0)
            elif actual_risk == "medium":
                # Average history: 65-85% on time
                on_time_payment_rate = np.random.uniform(0.65, 0.85)
            else:
                # Poor history: 30-65% on time
                on_time_payment_rate = np.random.uniform(0.30, 0.65)

            # 19b. NUMBER OF CONSECUTIVE DELAYS
            # 3+ consecutive delays = strong alarm signal
            if actual_risk == "low":
                consecutive_delays = np.random.choice([0, 1], p=[0.90, 0.10])
            elif actual_risk == "medium":
                consecutive_delays = np.random.choice([0, 1, 2, 3], p=[0.40, 0.30, 0.20, 0.10])
            else:
                # High risk: high probability of consecutive delays
                consecutive_delays = np.random.choice([2, 3, 4, 5, 6, 7], p=[0.15, 0.25, 0.25, 0.20, 0.10, 0.05])

            # 19c. MAXIMUM HISTORICAL DELAY (worst-case behavior)
            # Indicates the worst behavior ever observed for the client
            if actual_risk == "low":
                # Low risk: light maximum delay
                max_historical_delay = np.random.randint(0, 20)
            elif actual_risk == "medium":
                # Medium risk: moderate maximum delay
                max_historical_delay = np.random.randint(15, 75)
            else:
                # High risk: significant maximum delay
                max_historical_delay = np.random.randint(60, 200)

            # Max delay must be >= current delay (consistency)
            max_historical_delay = max(max_historical_delay, days_since_payment)

            # 21. CREDIT UTILIZATION RATE
            if actual_risk == "low":
                credit_utilization = np.random.uniform(0.10, 0.50)
            elif actual_risk == "medium":
                credit_utilization = np.random.uniform(0.45, 0.80)
            else:
                credit_utilization = np.random.uniform(0.75, 1.0)

            # 23. INCIDENT HISTORY
            if actual_risk == "low":
                num_incidents = np.random.choice([0, 1], p=[0.90, 0.10])
            elif actual_risk == "medium":
                num_incidents = np.random.choice([0, 1, 2, 3], p=[0.45, 0.35, 0.15, 0.05])
            else:
                num_incidents = np.random.choice([1, 2, 3, 4, 5], p=[0.15, 0.25, 0.30, 0.20, 0.10])

            # TARGET VARIABLE: Default only possible if active loan
            base_default_prob = {"low": [0.95, 0.05], "medium": [0.75, 0.25], "high": [0.35, 0.65]}

            # Modify probability based on collateral
            if collateral_type == "MORTGAGE":
                # Mortgage strongly reduces default risk
                collateral_factor = 0.6
            elif collateral_type == "PLEDGE":
                collateral_factor = 0.75
            elif collateral_type == "GUARANTEE":
                collateral_factor = 0.85
            else:  # NONE
                collateral_factor = 1.15

            # Modify based on sector (very strong impact per BCEAO)
            if business_sector == "PUBLIC_SECTOR":
                sector_factor = 0.5  # Very stable, guaranteed salary
            elif business_sector == "REGULATED_SECTOR":
                sector_factor = 0.6  # Pharmacies, hydrocarbons → stable income
            elif business_sector in ["INDUSTRY", "TELECOMS"]:
                sector_factor = 0.8  # Predictable cash flow
            elif business_sector == "SERVICES":
                sector_factor = 1.0  # Neutral
            elif business_sector == "TRADE":
                sector_factor = 1.3  # Significant volatility
            elif business_sector == "CONSTRUCTION":
                sector_factor = 1.4  # Dependency on payments (possibly government)
            elif business_sector == "TRANSPORT":
                sector_factor = 1.5  # Fuel, expensive maintenance
            elif business_sector == "AGRICULTURE":
                sector_factor = 1.8  # Seasonality, climate risks
            else:  # INFORMAL
                sector_factor = 2.0  # No income guarantee

            # Combine factors
            total_factor = collateral_factor * sector_factor

            base_default_prob_val = base_default_prob[actual_risk][1]
            adjusted_default_prob = min(0.95, base_default_prob_val * total_factor)
            adjusted_healthy_prob = 1 - adjusted_default_prob

            default_val = np.random.choice([0, 1], p=[adjusted_healthy_prob, adjusted_default_prob])

        # 9. MAIN ACCOUNT BALANCE
        if actual_risk == "low":
            balance = np.random.randint(300000, 8000000)
        elif actual_risk == "medium":
            balance = np.random.randint(50000, 1500000)
        else:
            balance = np.random.randint(-300000, 300000)

        # 10. NUMBER OF BANK ACCOUNTS
        num_accounts = np.random.choice([1, 2, 3], p=[0.70, 0.25, 0.05])

        # 11. NUMBER OF TRANSACTIONS (last 3 months)
        if actual_risk == "low":
            num_transactions = np.random.randint(20, 80)
        elif actual_risk == "medium":
            num_transactions = np.random.randint(10, 40)
        else:
            num_transactions = np.random.randint(3, 20)

        # 12. AVERAGE TRANSACTION AMOUNT
        avg_transaction_amt = int(income * np.random.uniform(0.15, 0.45))

        # 13. NUMBER OF OVERDRAFTS (last 6 months)
        if actual_risk == "low":
            overdrafts = np.random.choice([0, 1], p=[0.85, 0.15])
        elif actual_risk == "medium":
            overdrafts = np.random.choice([0, 1, 2, 3], p=[0.40, 0.35, 0.20, 0.05])
        else:
            overdrafts = np.random.choice([1, 2, 3, 4, 5, 6], p=[0.15, 0.20, 0.25, 0.20, 0.15, 0.05])

        # 20. NUMBER OF CREDIT REQUESTS (last 12 months)
        if actual_risk == "low":
            num_requests = np.random.choice([0, 1], p=[0.70, 0.30])
        elif actual_risk == "medium":
            num_requests = np.random.choice([0, 1, 2, 3], p=[0.20, 0.40, 0.30, 0.10])
        else:
            num_requests = np.random.choice([2, 3, 4, 5, 6], p=[0.25, 0.30, 0.25, 0.15, 0.05])

        data.append(
            {
                "client_id": client_id,
                "account_id": account_id,
                "age": age,
                "seniority_months": seniority,
                "monthly_income": income,
                "num_dependents": num_dependents,
                "num_active_loans": num_loans,
                "total_loans_amount": total_loans_amount,
                "remaining_balance": remaining_balance,
                "debt_ratio": round(debt_ratio, 2),
                "main_account_balance": balance,
                "num_accounts": num_accounts,
                "transactions_3months": num_transactions,
                "avg_transaction_amount": avg_transaction_amt,
                "overdrafts_6months": overdrafts,
                "avg_loan_duration_months": avg_duration,
                "avg_interest_rate": round(interest_rate, 4),
                "total_installments": total_installments,
                "paid_installments": paid_installments,
                "unpaid_installments": unpaid_installments,
                "days_since_last_payment": days_since_payment,
                "on_time_payment_rate": round(on_time_payment_rate, 2),
                "consecutive_delays": consecutive_delays,
                "max_historical_delay_days": max_historical_delay,
                "credit_requests_12months": num_requests,
                "credit_utilization_rate": round(credit_utilization, 2),
                "payment_incidents": num_incidents,
                "collateral_type": collateral_type,
                "business_sector": business_sector,
                "true_default_prob": round(float(adjusted_default_prob), 4),
                "PAYMENT_DEFAULT": default_val,
            }
        )
    return pd.DataFrame(data)


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Generate the simulated loan portfolio")
    parser.add_argument("-n", "--n-clients", type=int, default=N_CLIENTS)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument("-o", "--output", default=str(DATA_PATH))
    args = parser.parse_args()

    df = generate_ml_dataset(args.n_clients, args.seed)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    logger.info("Generated %d clients (default rate %.1f%%) -> %s", len(df), 100 * df["PAYMENT_DEFAULT"].mean(), out)


if __name__ == "__main__":
    main()
