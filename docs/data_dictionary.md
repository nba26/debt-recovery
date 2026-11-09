# Data dictionary

`python -m bank_recovery.data_generation` (or `make data`) writes `data/dataset_bank_recovery.csv`: 5,000 simulated retail clients by default (`-n`, `--seed`, `-o` to change). Amounts are in FCFA.

## Identifiers and target (not model inputs)

| Column | Description |
|---|---|
| `client_id` | Client identifier, `CLI000001` … |
| `account_id` | Account identifier, `CPT000001` … |
| `PAYMENT_DEFAULT` | Target: 1 if the client defaults, 0 otherwise |
| `true_default_prob` | Probability the generator used to draw `PAYMENT_DEFAULT`. Used only to compute the oracle AUC. |

## Features (27)

### Profile

| Column | Type | Description |
|---|---|---|
| `age` | int | Age in years (18-100 accepted by the API) |
| `seniority_months` | int | Months since the client opened their first account |
| `monthly_income` | float | Monthly income |
| `num_dependents` | int | Number of dependents |
| `business_sector` | category | PUBLIC_SECTOR, REGULATED_SECTOR, INDUSTRY, TELECOMS, SERVICES, TRADE, CONSTRUCTION, TRANSPORT, AGRICULTURE, INFORMAL |

### Loans

| Column | Type | Description |
|---|---|---|
| `num_active_loans` | int | Active loans (0 is allowed; all loan fields are then 0) |
| `total_loans_amount` | float | Sum of original loan amounts |
| `remaining_balance` | float | Outstanding balance. Also the exposure in the expected-value rule. |
| `debt_ratio` | float | Debt service / income; can exceed 1 |
| `avg_loan_duration_months` | float | Average contractual duration |
| `avg_interest_rate` | float | **Fraction**, e.g. 0.12 for 12% (v1 stored percentages; fixed in v2) |
| `total_installments` | int | Contractual installments across loans |
| `paid_installments` | int | Installments paid |
| `unpaid_installments` | int | Installments still due |
| `credit_utilization_rate` | float | Used / authorised credit; can exceed 1 |
| `collateral_type` | category | MORTGAGE, GUARANTEE, PLEDGE, NONE |

### Account activity

| Column | Type | Description |
|---|---|---|
| `main_account_balance` | float | Current balance; negative when overdrawn |
| `num_accounts` | int | Accounts held (≥ 1) |
| `transactions_3months` | int | Transactions in the last 3 months |
| `avg_transaction_amount` | float | Average transaction amount |
| `overdrafts_6months` | int | Overdraft events in the last 6 months |
| `credit_requests_12months` | int | New credit applications in the last 12 months |

### Payment behaviour

| Column | Type | Description |
|---|---|---|
| `days_since_last_payment` | int | Days overdue today. Drives the current BCEAO class. |
| `on_time_payment_rate` | float | Share of installments paid on time (0-1) |
| `consecutive_delays` | int | Current streak of late installments |
| `max_historical_delay_days` | int | Worst delay ever observed |
| `payment_incidents` | int | Recorded payment incidents (rejected debits, etc.) |

`days_since_last_payment`, `paid_installments`, `unpaid_installments`, `consecutive_delays` and `max_historical_delay_days` form the **delinquency-state** group used in the leakage ablation (see the [model card](model_card.md#leakage-checks)).

## How the data is generated

1. Draw a hidden risk segment: low (65%), medium (25%), high (10%).
2. Draw the sector from a segment-specific mix (e.g. high-risk clients are mostly TRADE, AGRICULTURE, TRANSPORT, INFORMAL).
3. Draw every other feature from segment- and sector-specific ranges, with consistency constraints (paid + unpaid = total installments, balances ≤ loan amounts, no-loan clients have all loan fields at 0).
4. Start from a segment base default probability (5% / 25% / 65%), multiply it by a collateral factor (0.6 for MORTGAGE to 1.15 for NONE) and a sector factor (0.5 for PUBLIC_SECTOR to 2.0 for INFORMAL), cap at 95%, store it as `true_default_prob`, and draw `PAYMENT_DEFAULT` from it. Clients without a loan never default.

So the outcome depends only on the hidden segment, collateral and sector. Payment behaviour, age, income and the other features are informative only because they were drawn from the same segment. The model's real job here is to infer the hidden segment from its fingerprints. That is why single features already reach an AUC of about 0.91 and why the model hits the oracle ceiling.

Bugs fixed in v2: interest rates were stored as percentages while the API expected fractions; clients without a loan inherited the previous client's payment history; an unused base probability was removed.
