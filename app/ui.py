"""Shared Streamlit helpers: page setup, backend (API or in-process model), charts."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

# Shared hosts report every core of the machine but grant only a small share of them.
# Must be set before XGBoost loads, or training there can stall on too many threads.
os.environ.setdefault("OMP_NUM_THREADS", "2")

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from bank_recovery.config import (  # noqa: E402
    CLASSIFICATION_THRESHOLDS,
    COLLATERALS,
    DATA_PATH,
    FEATURES,
    MODEL_PATH,
    PROVISION_RATES,
    REPORTS_DIR,
    SECTORS,
    XGB_PARAMS,
)
from bank_recovery.model import BankRecoveryModel  # noqa: E402
from bank_recovery.schemas import MAX_BATCH_SIZE, ClientInput  # noqa: E402

__all__ = ["COLLATERALS", "FEATURES", "MAX_BATCH_SIZE", "SECTORS", "XGB_PARAMS", "ClientInput"]


def _setting(name: str, default: str | None = None) -> str | None:
    if os.getenv(name):
        return os.getenv(name)
    try:
        return str(st.secrets[name])
    except Exception:
        return default


API_URL = _setting("API_URL", "http://localhost:8000")
API_KEY = _setting("API_KEY")

CLASS_COLORS = {
    "PERFORMING": "#10b981",
    "WATCH_LIST": "#f59e0b",
    "SUBSTANDARD": "#ef4444",
    "DOUBTFUL": "#b91c1c",
    "LOSS": "#111827",
}
RISK_COLORS = {"Low": "#10b981", "Medium": "#f59e0b", "High": "#ef4444"}
URGENCY_COLORS = {
    "Low": "#10b981",
    "Medium": "#f59e0b",
    "Medium-High": "#f97316",
    "High": "#ef4444",
    "Very High": "#dc2626",
    "Critical": "#991b1b",
}

CSS = """
<style>
  .card { padding: 18px 20px; border-radius: 10px; color: white; margin: 6px 0;
          box-shadow: 0 4px 6px rgba(0,0,0,.08); }
  .card h3 { margin: 0 0 6px 0; font-size: 1rem; font-weight: 600; opacity: .9; }
  .card h2 { margin: 0; font-size: 1.6rem; }
  .card p  { margin: 4px 0 0 0; opacity: .9; }
  .card-blue  { background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 100%); }
  .card-green { background: linear-gradient(135deg, #047857 0%, #10b981 100%); }
  .card-red   { background: linear-gradient(135deg, #991b1b 0%, #ef4444 100%); }
  .muted { color: #64748b; }
</style>
"""


# ── Page setup ────────────────────────────────────────────────────────────
def setup_page(title: str) -> None:
    st.set_page_config(page_title=f"{title} · Bank Recovery", page_icon="🏦", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    with st.sidebar:
        if api_available():
            st.success(f"Connected to API at {API_URL}")
        else:
            st.info("Scoring with the built-in model.")
        st.markdown("#### BCEAO classification")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Class": name,
                        "Days overdue": f"{int(lo)}+" if hi == float("inf") else f"{int(lo)}-{int(hi)}",
                        "Provision": f"{PROVISION_RATES[name]:.0%}",
                    }
                    for name, (lo, hi) in CLASSIFICATION_THRESHOLDS.items()
                ]
            ),
            hide_index=True,
            width="stretch",
        )


# ── Backend ───────────────────────────────────────────────────────────────
@st.cache_data(ttl=30, show_spinner=False)
def api_available() -> bool:
    try:
        return requests.get(f"{API_URL}/health", timeout=1.5).status_code == 200
    except requests.RequestException:
        return False


@st.cache_resource(show_spinner="Loading model...")
def local_model() -> BankRecoveryModel:
    if not MODEL_PATH.exists():
        from bank_recovery.train import run

        # First boot on a fresh deploy: train quickly without touching the committed reports
        run(DATA_PATH, MODEL_PATH, Path(tempfile.mkdtemp()), fast=True)
    return BankRecoveryModel.load(MODEL_PATH)


def predict(clients: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Validate with the API schema, then score through the API or the local model.

    Raises pydantic.ValidationError on invalid input and requests.HTTPError on API errors.
    """
    validated = [ClientInput(**c).model_dump() for c in clients]
    if api_available():
        headers = {"X-API-Key": API_KEY} if API_KEY else {}
        r = requests.post(f"{API_URL}/predict/batch", json={"clients": validated}, headers=headers, timeout=30)
        r.raise_for_status()
        return list(r.json()["predictions"])
    return local_model().predict_recovery(pd.DataFrame(validated))


@st.cache_data(show_spinner=False)
def load_report(name: str = "metrics.json") -> dict[str, Any]:
    path = REPORTS_DIR / name
    return json.loads(path.read_text()) if path.exists() else {}


def figure_path(name: str) -> Path | None:
    path = REPORTS_DIR / "figures" / name
    return path if path.exists() else None


# ── Formatting & charts ───────────────────────────────────────────────────
def fcfa(amount: float) -> str:
    return f"{amount:,.0f}".replace(",", " ") + " FCFA"


def stat(label: str, value: str, color: str = "#0f172a", note: str = "") -> None:
    """Compact metric that wraps long values instead of truncating them like st.metric."""
    note_html = f'<div class="muted" style="font-size:.85rem">{note}</div>' if note else ""
    st.markdown(
        f'<div class="muted" style="font-size:.9rem">{label}</div>'
        f'<div style="font-size:1.2rem;font-weight:700;color:{color};line-height:1.3;'
        f'overflow-wrap:normal;word-break:keep-all">{value}</div>{note_html}',
        unsafe_allow_html=True,
    )


def card(title: str, value: str, style: str = "blue", note: str = "") -> None:
    note_html = f"<p>{note}</p>" if note else ""
    st.markdown(
        f'<div class="card card-{style}"><h3>{title}</h3><h2>{value}</h2>{note_html}</div>', unsafe_allow_html=True
    )


def probability_gauge(prob: float, break_even: float) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            number={"suffix": "%", "valueformat": ".1f"},
            title={"text": "Default probability (calibrated)"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#1e3a8a"},
                "steps": [
                    {"range": [0, 10], "color": "#d1fae5"},
                    {"range": [10, 40], "color": "#fef3c7"},
                    {"range": [40, 100], "color": "#fee2e2"},
                ],
                "threshold": {"line": {"color": "#111827", "width": 3}, "value": break_even * 100},
            },
        )
    )
    fig.update_layout(height=260, margin={"l": 40, "r": 40, "t": 60, "b": 10})
    return fig


def delay_projection(current_days: int, future_days: int) -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            x=["Today", "In 30 days"],
            y=[current_days, future_days],
            mode="lines+markers",
            line={"color": "#3b82f6", "width": 3},
            marker={"size": 14},
        )
    )
    for days, name in [(30, "WATCH_LIST"), (90, "SUBSTANDARD"), (180, "DOUBTFUL"), (360, "LOSS")]:
        if days <= max(current_days, future_days) * 1.4 + 10:
            fig.add_hline(y=days, line_dash="dash", line_color=CLASS_COLORS[name], annotation_text=f"{name} > {days}d")
    fig.update_layout(title="Projected days overdue", yaxis_title="Days overdue", height=300, margin={"t": 50, "b": 20})
    return fig


def risk_factors_chart(factors: list[dict[str, Any]]) -> go.Figure:
    df = pd.DataFrame(factors).iloc[::-1]
    labels = [f"{f} = {v}" for f, v in zip(df["feature"], df["value"], strict=True)]
    colors = ["#ef4444" if c > 0 else "#10b981" for c in df["contribution"]]
    fig = go.Figure(go.Bar(x=df["contribution"], y=labels, orientation="h", marker_color=colors))
    fig.update_layout(
        title="Why this score?",
        xaxis_title="SHAP: red raises risk, green lowers it",
        height=300,
        margin={"l": 10, "r": 10, "t": 50, "b": 40},
    )
    return fig


# ── Sample clients ────────────────────────────────────────────────────────
def _client(cid: str, **kw: Any) -> dict[str, Any]:
    return {"client_id": cid, "account_id": cid.replace("CLI", "CPT"), **kw}


SAMPLE_CLIENTS: dict[str, dict[str, Any]] = {
    "Excellent client": _client(
        "CLI000001", age=45, seniority_months=120, monthly_income=1500000, num_dependents=2,
        num_active_loans=1, total_loans_amount=15000000, remaining_balance=3000000, debt_ratio=0.20,
        credit_utilization_rate=0.20, main_account_balance=500000, num_accounts=2, transactions_3months=45,
        avg_transaction_amount=120000, overdrafts_6months=0, avg_loan_duration_months=60,
        avg_interest_rate=0.09, total_installments=60, paid_installments=55, unpaid_installments=5,
        days_since_last_payment=15, on_time_payment_rate=0.95, consecutive_delays=0,
        max_historical_delay_days=20, credit_requests_12months=0, payment_incidents=0,
        collateral_type="GUARANTEE", business_sector="PUBLIC_SECTOR",
    ),
    "Moderate risk": _client(
        "CLI000002", age=38, seniority_months=84, monthly_income=1100000, num_dependents=3,
        num_active_loans=2, total_loans_amount=12000000, remaining_balance=6000000, debt_ratio=0.45,
        credit_utilization_rate=0.55, main_account_balance=150000, num_accounts=1, transactions_3months=32,
        avg_transaction_amount=85000, overdrafts_6months=1, avg_loan_duration_months=48,
        avg_interest_rate=0.14, total_installments=96, paid_installments=70, unpaid_installments=26,
        days_since_last_payment=45, on_time_payment_rate=0.80, consecutive_delays=2,
        max_historical_delay_days=50, credit_requests_12months=1, payment_incidents=1,
        collateral_type="PLEDGE", business_sector="SERVICES",
    ),
    "Elevated risk": _client(
        "CLI000003", age=34, seniority_months=30, monthly_income=700000, num_dependents=4,
        num_active_loans=3, total_loans_amount=18000000, remaining_balance=12000000, debt_ratio=0.62,
        credit_utilization_rate=0.85, main_account_balance=40000, num_accounts=1, transactions_3months=18,
        avg_transaction_amount=60000, overdrafts_6months=3, avg_loan_duration_months=36,
        avg_interest_rate=0.18, total_installments=108, paid_installments=55, unpaid_installments=53,
        days_since_last_payment=70, on_time_payment_rate=0.62, consecutive_delays=3,
        max_historical_delay_days=90, credit_requests_12months=3, payment_incidents=3,
        collateral_type="GUARANTEE", business_sector="TRADE",
    ),
    "High risk": _client(
        "CLI000007", age=29, seniority_months=14, monthly_income=320000, num_dependents=5,
        num_active_loans=3, total_loans_amount=9000000, remaining_balance=7500000, debt_ratio=0.80,
        credit_utilization_rate=0.97, main_account_balance=-45000, num_accounts=1, transactions_3months=9,
        avg_transaction_amount=18000, overdrafts_6months=5, avg_loan_duration_months=24,
        avg_interest_rate=0.25, total_installments=72, paid_installments=30, unpaid_installments=42,
        days_since_last_payment=95, on_time_payment_rate=0.45, consecutive_delays=5,
        max_historical_delay_days=140, credit_requests_12months=4, payment_incidents=4,
        collateral_type="NONE", business_sector="INFORMAL",
    ),
    "Critical client": _client(
        "CLI000010", age=31, seniority_months=8, monthly_income=250000, num_dependents=6,
        num_active_loans=4, total_loans_amount=8000000, remaining_balance=7600000, debt_ratio=0.85,
        credit_utilization_rate=1.0, main_account_balance=-150000, num_accounts=1, transactions_3months=5,
        avg_transaction_amount=25000, overdrafts_6months=6, avg_loan_duration_months=24,
        avg_interest_rate=0.27, total_installments=96, paid_installments=25, unpaid_installments=71,
        days_since_last_payment=170, on_time_payment_rate=0.32, consecutive_delays=7,
        max_historical_delay_days=190, credit_requests_12months=6, payment_incidents=5,
        collateral_type="NONE", business_sector="AGRICULTURE",
    ),
}  # fmt: skip
