import json
from datetime import datetime

import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from pydantic import ValidationError

import ui

ui.setup_page("Batch Analysis")
st.title("📊 Portfolio batch analysis")

FEATURES = ui.FEATURES
COLUMNS = ["client_id", "account_id", *FEATURES]


def score(clients: list[dict]) -> list[dict]:
    results: list[dict] = []
    for start in range(0, len(clients), ui.MAX_BATCH_SIZE):
        results += ui.predict(clients[start : start + ui.MAX_BATCH_SIZE])
    return results


def render(results: list[dict]) -> None:
    df = pd.DataFrame(results)
    st.success(f"{len(df)} clients scored")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clients", len(df))
    c2.metric("Flagged for action", int(df["flagged_for_action"].sum()), f"{df['flagged_for_action'].mean():.0%}")
    c3.metric("Total balance", ui.fcfa(df["remaining_balance_fcfa"].sum()))
    c4.metric("Provisions to set", ui.fcfa(df["provision_to_set"].sum()))

    g1, g2 = st.columns(2)
    g1.plotly_chart(
        px.pie(df, names="ml_risk", title="Risk level", color="ml_risk", color_discrete_map=ui.RISK_COLORS),
        width="stretch",
    )
    counts = df["future_classification_30d"].value_counts().reindex(ui.CLASS_COLORS).dropna().reset_index()
    counts.columns = ["classification", "clients"]
    g2.plotly_chart(
        px.bar(
            counts,
            x="classification",
            y="clients",
            color="classification",
            color_discrete_map=ui.CLASS_COLORS,
            title="Projected BCEAO class in 30 days",
        ),
        width="stretch",
    )

    st.subheader("Action list (highest risk first)")
    table = df.sort_values("deterioration_probability", ascending=False)[
        [
            "client_id",
            "deterioration_probability",
            "flagged_for_action",
            "ml_risk",
            "current_classification",
            "future_classification_30d",
            "urgency",
            "strategy",
            "remaining_balance_fcfa",
            "provision_to_set",
        ]
    ]
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            "deterioration_probability": st.column_config.ProgressColumn(
                "Default prob.", format="%.2f", min_value=0, max_value=1
            ),
            "remaining_balance_fcfa": st.column_config.NumberColumn("Balance (FCFA)", format="%d"),
            "provision_to_set": st.column_config.NumberColumn("Provision (FCFA)", format="%d"),
        },
    )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    flat = df.drop(columns=["top_risk_factors"], errors="ignore")
    d1, d2 = st.columns(2)
    d1.download_button(
        "Download CSV", flat.to_csv(index=False), f"batch_results_{stamp}.csv", "text/csv", width="stretch"
    )
    d2.download_button(
        "Download JSON",
        json.dumps(results, indent=2, default=str),
        f"batch_results_{stamp}.json",
        "application/json",
        width="stretch",
    )


source = st.radio("Data source", ["Sample clients", "Upload CSV"], horizontal=True)

if source == "Sample clients":
    clients = list(ui.SAMPLE_CLIENTS.values())
    st.dataframe(pd.DataFrame(clients)[COLUMNS], hide_index=True, width="stretch")
else:
    st.download_button(
        "Download CSV template", pd.DataFrame(columns=COLUMNS).to_csv(index=False), "batch_template.csv", "text/csv"
    )
    upload = st.file_uploader("CSV with one client per row", type="csv")
    if upload is None:
        st.stop()
    raw = pd.read_csv(upload)
    missing = [c for c in FEATURES if c not in raw.columns]
    if missing:
        st.error(f"Missing columns: {', '.join(missing)}")
        st.stop()

    clients, errors = [], []
    for i, row in enumerate(raw.to_dict(orient="records")):
        row = {k: (None if pd.isna(v) else v) for k, v in row.items() if k in COLUMNS}
        if row.get("client_id") is not None:
            row["client_id"] = str(row["client_id"])
        try:
            ui.ClientInput(**row)
            clients.append(row)
        except ValidationError as exc:
            errors.append(
                {
                    "row": i + 2,
                    "client_id": row.get("client_id"),
                    "error": "; ".join(f"{e['loc'][0]}: {e['msg']}" for e in exc.errors()),
                }
            )
    st.info(f"{len(clients)} valid rows, {len(errors)} rejected")
    if errors:
        with st.expander("Rejected rows"):
            st.dataframe(pd.DataFrame(errors), hide_index=True, width="stretch")
    if not clients:
        st.stop()

if st.button("Run analysis", type="primary", width="stretch"):
    with st.spinner("Scoring..."):
        try:
            render(score(clients))
        except requests.RequestException as exc:
            st.error(f"API error: {exc}")
