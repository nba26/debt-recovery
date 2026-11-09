import streamlit as st

import ui

ui.setup_page("Home")

st.title("🏦 Debt-Recovery Risk Scoring")
st.markdown(
    "Predicts which retail borrowers are likely to default, maps them to the **BCEAO** "
    "classification, estimates provisions and recoverable amounts, and recommends a recovery action. "
    "Built for UEMOA banking rules; trained on a simulated portfolio and benchmarked on real credit data."
)

report = ui.load_report()
metrics = report.get("test_metrics", {})
if metrics:
    st.subheader("Model on the held-out test set")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("AUC-ROC", f"{metrics['auc_roc']:.3f}", help="Ranking quality, 0.5 = random")
    c2.metric("Recall", f"{metrics['recall']:.0%}", help="Share of actual defaults flagged for action")
    c3.metric("Precision", f"{metrics['precision']:.0%}", help="Share of flagged clients who default")
    c4.metric("Brier score", f"{metrics['brier']:.3f}", help="Probability accuracy, lower is better")
    impact = report["business_impact_test_set_fcfa"]
    saving = 1 - impact["expected_value_rule"]["total_cost"] / impact["contact_everyone"]["total_cost"]
    c5.metric(
        "Cost saved",
        f"{saving:.0%}",
        help="Interventions + losses on missed defaults vs. contacting every client (test portfolio)",
    )

    oracle = report.get("oracle_auc_test")
    if oracle:
        st.caption(
            f"Best achievable AUC on this simulated data (using the generator's true probabilities): "
            f"**{oracle:.3f}**. The model is at that ceiling, so further tuning cannot help; the data is the limit. "
            "See *Model Performance* for the real-data benchmark."
        )
else:
    st.warning("No training report found. Run `make train` to generate `reports/metrics.json`.")

st.divider()
col1, col2 = st.columns(2)
with col1:
    st.markdown(
        """
### What it does
- **Calibrated default probability** (XGBoost + Platt scaling)
- **Cost-based decision**: act only when the expected saving beats the cost of intervening
- **Per-client explanation**: the five features that moved the score most (SHAP)
- **BCEAO classification**, today and projected in 30 days
- **Provision and recoverable amount** in FCFA
- **Recovery strategy**, urgency and contact channel
"""
    )
with col2:
    st.markdown(
        """
### Try it
- **Single Client**: score one borrower from a preset profile or your own inputs
- **Batch Analysis**: score a CSV portfolio and export the results
- **Model Performance**: calibration, cost curve, fairness, real-data benchmark
- **How It Works**: from raw data to recommendation
"""
    )
