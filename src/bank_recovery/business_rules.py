"""BCEAO classification, provisioning, recovery-rate and strategy rules.

These are deterministic business rules layered on top of the ML default probability.
"""

from __future__ import annotations

import numpy as np

from bank_recovery.config import CLASSIFICATION_THRESHOLDS, PROVISION_RATES

Strategy = dict[str, str]


def expected_saving(prob: np.ndarray | float, balance: np.ndarray | float, saved_share: float) -> np.ndarray:
    """Expected FCFA saved by intervening now: P(default) x balance x share saved by early action."""
    return np.asarray(prob, dtype=float) * np.asarray(balance, dtype=float) * saved_share


def should_act(
    prob: np.ndarray | float, balance: np.ndarray | float, intervention_cost: float, saved_share: float
) -> np.ndarray:
    """Expected-value decision rule: act when the expected saving exceeds the intervention cost."""
    return expected_saving(prob, balance, saved_share) > intervention_cost


def break_even_probability(balance: float, intervention_cost: float, saved_share: float) -> float:
    """Default probability above which an intervention pays for itself for this balance."""
    exposure = balance * saved_share
    return 1.0 if exposure <= 0 else min(1.0, intervention_cost / exposure)


def classify_by_delay(delay_days: float) -> str:
    """Map days overdue to the BCEAO classification."""
    for classification, (min_d, max_d) in CLASSIFICATION_THRESHOLDS.items():
        if min_d <= delay_days <= max_d:
            return classification
    return "LOSS"


def provision_rate(classification: str) -> float:
    """Regulatory provision rate; unknown classifications are fully provisioned."""
    return PROVISION_RATES.get(classification, 1.0)


def project_delay_30d(deterioration_prob: float, current_delay_days: int) -> int:
    """Heuristic projection of days overdue in 30 days from the default probability."""
    if deterioration_prob < 0.2:
        degradation = -int(10 * (1 - deterioration_prob))
    elif deterioration_prob < 0.4:
        degradation = int(25 * deterioration_prob)
    elif deterioration_prob < 0.7:
        degradation = int(60 * deterioration_prob)
    else:
        degradation = int(90 * deterioration_prob)
    return max(0, current_delay_days + degradation)


def determine_strategy(current_classification: str, future_classification: str, current_delay_days: int) -> Strategy:
    """Recovery strategy driven by the projected classification."""
    if future_classification == "LOSS":
        return {
            "strategy": "Immediate Litigation",
            "action": "Urgent Legal Proceedings",
            "urgency": "Critical",
            "channel": "Lawyer / Court",
        }
    if future_classification == "DOUBTFUL":
        return {
            "strategy": "Pre-litigation Procedures",
            "action": "Collateral activation / Formal notice + Bailiff",
            "urgency": "Very High",
            "channel": "Legal Department",
        }
    if future_classification == "SUBSTANDARD":
        return {
            "strategy": "Urgent Preventive Intervention",
            "action": "Strict payment plan negotiation + weekly follow-up",
            "urgency": "High",
            "channel": "Phone Call + Branch Appointment",
        }
    if future_classification == "WATCH_LIST":
        if current_classification == "PERFORMING":
            return {
                "strategy": "Proactive Prevention",
                "action": "Preventive contact + installment reminder",
                "urgency": "Medium",
                "channel": "Courtesy Phone Call + Email",
            }
        # Already on the watch list, or improving from a worse class
        if current_delay_days >= 60:
            return {
                "strategy": "Enhanced Monitoring",
                "action": "Proactive reminders + payment plan proposal",
                "urgency": "Medium-High",
                "channel": "Phone Call + Email",
            }
        return {
            "strategy": "Active Monitoring",
            "action": "Regular reminders + payment verification",
            "urgency": "Medium",
            "channel": "Email/SMS + Call if no response",
        }
    return {
        "strategy": "Standard Follow-up",
        "action": "Routine monthly monitoring",
        "urgency": "Low",
        "channel": "Automated Email/SMS",
    }


BASE_RECOVERY_RATE = {
    "PERFORMING": 0.95,
    "WATCH_LIST": 0.80,
    "SUBSTANDARD": 0.60,
    "DOUBTFUL": 0.35,
    "LOSS": 0.15,
}
COLLATERAL_FACTOR = {
    "MORTGAGE": 1.30,  # tangible asset
    "PLEDGE": 1.20,  # deposit / securities
    "GUARANTEE": 1.10,  # third-party commitment
    "NONE": 0.70,  # nothing to seize
}
SECTOR_FACTOR = {
    "PUBLIC_SECTOR": 1.15,
    "REGULATED_SECTOR": 1.10,
    "INDUSTRY": 1.00,
    "TELECOMS": 1.00,
    "SERVICES": 0.95,
    "TRADE": 0.90,
    "CONSTRUCTION": 0.85,
    "TRANSPORT": 0.80,
    "AGRICULTURE": 0.70,
    "INFORMAL": 0.60,
}


def recovery_rate(
    classification: str,
    collateral: str,
    sector: str | None,
    debt_ratio: float,
    seniority_months: float,
    monthly_income: float,
    num_incidents: int,
    account_balance: float,
    on_time_payment_rate: float,
    consecutive_delays: int,
) -> float:
    """Estimated share of the balance that can be recovered, clamped to [1%, 100%]."""
    rate = BASE_RECOVERY_RATE.get(classification, 0.50)
    rate *= COLLATERAL_FACTOR.get(collateral, 1.0)
    if sector:
        rate *= SECTOR_FACTOR.get(sector, 1.0)

    if seniority_months >= 120:
        rate *= 1.10
    elif seniority_months >= 60:
        rate *= 1.05
    elif seniority_months < 12:
        rate *= 0.90

    if debt_ratio > 0.80:
        rate *= 0.75
    elif debt_ratio > 0.60:
        rate *= 0.85
    elif debt_ratio < 0.30:
        rate *= 1.10

    if num_incidents >= 3:
        rate *= 0.80
    elif num_incidents >= 1:
        rate *= 0.90

    savings_ratio = account_balance / monthly_income if monthly_income > 0 else 0
    if savings_ratio >= 3.0:
        rate *= 1.15
    elif savings_ratio >= 2.0:
        rate *= 1.10
    elif savings_ratio >= 1.0:
        rate *= 1.05
    elif savings_ratio < 0:
        rate *= 0.85

    if on_time_payment_rate >= 0.90:
        rate *= 1.12
    elif on_time_payment_rate >= 0.75:
        rate *= 1.05
    elif on_time_payment_rate < 0.50:
        rate *= 0.75

    if consecutive_delays >= 5:
        rate *= 0.70
    elif consecutive_delays >= 3:
        rate *= 0.80
    elif consecutive_delays >= 2:
        rate *= 0.90

    return min(1.0, max(0.01, rate))
