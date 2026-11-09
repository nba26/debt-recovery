import requests
import streamlit as st
from pydantic import ValidationError

import ui

SECTORS, COLLATERALS = ui.SECTORS, ui.COLLATERALS

ui.setup_page("Single Client")
st.title("🔍 Single client assessment")

profile_name = st.selectbox("Start from a preset profile", list(ui.SAMPLE_CLIENTS), index=2)
d = ui.SAMPLE_CLIENTS[profile_name]

with st.form("client"):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("##### 👤 Profile")
        client_id = st.text_input("Client ID", d["client_id"])
        age = st.number_input("Age", 18, 100, d["age"])
        seniority_months = st.number_input("Banking seniority (months)", 0, 600, d["seniority_months"])
        monthly_income = st.number_input("Monthly income (FCFA)", 1, 50_000_000, d["monthly_income"], step=50_000)
        num_dependents = st.number_input("Dependents", 0, 20, d["num_dependents"])
        business_sector = st.selectbox("Business sector", SECTORS, SECTORS.index(d["business_sector"]))
    with c2:
        st.markdown("##### 💰 Loans")
        num_active_loans = st.number_input("Active loans", 0, 20, d["num_active_loans"])
        total_loans_amount = st.number_input(
            "Total loans (FCFA)", 0, 500_000_000, d["total_loans_amount"], step=500_000
        )
        remaining_balance = st.number_input(
            "Remaining balance (FCFA)", 0, 500_000_000, d["remaining_balance"], step=500_000
        )
        debt_ratio = st.slider("Debt ratio", 0.0, 2.0, float(d["debt_ratio"]), 0.01)
        credit_utilization_rate = st.slider("Credit utilization", 0.0, 1.5, float(d["credit_utilization_rate"]), 0.01)
        interest_pct = st.number_input("Average interest rate (%)", 0.0, 100.0, d["avg_interest_rate"] * 100, 0.5)
        collateral_type = st.selectbox("Collateral", COLLATERALS, COLLATERALS.index(d["collateral_type"]))
    with c3:
        st.markdown("##### 📊 Payment behaviour")
        days_since_last_payment = st.number_input("Days since last payment", 0, 2000, d["days_since_last_payment"])
        on_time_payment_rate = st.slider("On-time payment rate", 0.0, 1.0, float(d["on_time_payment_rate"]), 0.01)
        consecutive_delays = st.number_input("Consecutive delays", 0, 100, d["consecutive_delays"])
        payment_incidents = st.number_input("Payment incidents", 0, 100, d["payment_incidents"])
        max_historical_delay_days = st.number_input(
            "Max historical delay (days)", 0, 2000, d["max_historical_delay_days"]
        )
        main_account_balance = st.number_input(
            "Account balance (FCFA)", -50_000_000, 500_000_000, d["main_account_balance"], step=10_000
        )

    with st.expander("More fields"):
        e1, e2 = st.columns(2)
        with e1:
            num_accounts = st.number_input("Bank accounts", 1, 20, d["num_accounts"])
            transactions_3months = st.number_input("Transactions (3 months)", 0, 1000, d["transactions_3months"])
            avg_transaction_amount = st.number_input(
                "Avg transaction (FCFA)", 0, 50_000_000, d["avg_transaction_amount"], step=5_000
            )
            overdrafts_6months = st.number_input("Overdrafts (6 months)", 0, 100, d["overdrafts_6months"])
        with e2:
            avg_loan_duration_months = st.number_input(
                "Avg loan duration (months)", 0, 360, d["avg_loan_duration_months"]
            )
            total_installments = st.number_input("Total installments", 0, 2000, d["total_installments"])
            paid_installments = st.number_input("Paid installments", 0, 2000, d["paid_installments"])
            unpaid_installments = st.number_input("Unpaid installments", 0, 2000, d["unpaid_installments"])
            credit_requests_12months = st.number_input(
                "Credit requests (12 months)", 0, 50, d["credit_requests_12months"]
            )

    submitted = st.form_submit_button("Assess client", type="primary", width="stretch")

if not submitted:
    st.stop()

client = {
    "client_id": client_id, "account_id": d["account_id"], "age": age, "seniority_months": seniority_months,
    "monthly_income": monthly_income, "num_dependents": num_dependents, "num_active_loans": num_active_loans,
    "total_loans_amount": total_loans_amount, "remaining_balance": remaining_balance, "debt_ratio": debt_ratio,
    "main_account_balance": main_account_balance, "num_accounts": num_accounts,
    "transactions_3months": transactions_3months, "avg_transaction_amount": avg_transaction_amount,
    "overdrafts_6months": overdrafts_6months, "avg_loan_duration_months": avg_loan_duration_months,
    "avg_interest_rate": interest_pct / 100, "total_installments": total_installments,
    "paid_installments": paid_installments, "unpaid_installments": unpaid_installments,
    "days_since_last_payment": days_since_last_payment, "on_time_payment_rate": on_time_payment_rate,
    "consecutive_delays": consecutive_delays, "max_historical_delay_days": max_historical_delay_days,
    "credit_requests_12months": credit_requests_12months, "credit_utilization_rate": credit_utilization_rate,
    "payment_incidents": payment_incidents, "collateral_type": collateral_type, "business_sector": business_sector,
}  # fmt: skip

try:
    r = ui.predict([client])[0]
except ValidationError as exc:
    st.error("Invalid input:\n\n" + "\n".join(f"- `{e['loc'][0]}`: {e['msg']}" for e in exc.errors()))
    st.stop()
except requests.RequestException as exc:
    st.error(f"API error: {exc}")
    st.stop()

st.divider()
m1, m2, m3, m4 = st.columns(4)
with m1:
    ui.stat(
        "Current class",
        r["current_classification"],
        ui.CLASS_COLORS[r["current_classification"]],
        f"{r['current_delay_days']} days overdue",
    )
with m2:
    ui.stat(
        "Class in 30 days",
        r["future_classification_30d"],
        ui.CLASS_COLORS[r["future_classification_30d"]],
        f"{r['estimated_delay_days_30d']} days overdue (projected)",
    )
with m3:
    ui.stat(
        "Risk level",
        r["ml_risk"],
        ui.RISK_COLORS[r["ml_risk"]],
        f"{r['deterioration_probability']:.0%} default probability",
    )
with m4:
    ui.stat(
        "Action needed",
        "Yes" if r["flagged_for_action"] else "No",
        "#dc2626" if r["flagged_for_action"] else "#059669",
        "saving exceeds cost" if r["flagged_for_action"] else "cost exceeds saving",
    )

g1, g2 = st.columns(2)
with g1:
    st.plotly_chart(ui.probability_gauge(r["deterioration_probability"], r["break_even_probability"]), width="stretch")
    st.caption(
        f"Expected saving from acting now: **{ui.fcfa(r['expected_saving_fcfa'])}** vs. intervention cost "
        f"**{ui.fcfa(r['intervention_cost_fcfa'])}**. For this balance, acting pays off above "
        f"**{r['break_even_probability']:.0%}** default probability (black marker)."
    )
g2.plotly_chart(ui.risk_factors_chart(r["top_risk_factors"]), width="stretch")

st.subheader("💰 Financial impact")
f1, f2, f3 = st.columns(3)
with f1:
    ui.card("Remaining balance", ui.fcfa(r["remaining_balance_fcfa"]), "blue")
with f2:
    ui.card(
        "Estimated recoverable",
        ui.fcfa(r["estimated_recoverable_amount"]),
        "green",
        f"Recovery rate {r['recovery_rate']:.0%}",
    )
with f3:
    ui.card(
        "Provision to set",
        ui.fcfa(r["provision_to_set"]),
        "red",
        f"BCEAO rate {r['provision_rate']:.0%} ({r['future_classification_30d']})",
    )

st.subheader("🎯 Recommended action")
s1, s2 = st.columns([3, 2])
color = ui.URGENCY_COLORS.get(r["urgency"], "#6b7280")
s1.markdown(
    f"""<div style="padding:20px;border-radius:10px;border-left:6px solid {color};background:#f8fafc">
    <h3 style="color:{color};margin-top:0">{r["strategy"]}</h3>
    <p><b>Action:</b> {r["immediate_action"]}</p>
    <p><b>Channel:</b> {r["channel"]}</p>
    <p><b>Urgency:</b> <span style="color:{color};font-weight:700">{r["urgency"]}</span></p></div>""",
    unsafe_allow_html=True,
)
s2.plotly_chart(ui.delay_projection(r["current_delay_days"], r["estimated_delay_days_30d"]), width="stretch")

with st.expander("Raw response"):
    st.json(r)
