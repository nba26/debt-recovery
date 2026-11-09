import pandas as pd
import streamlit as st

import ui

ui.setup_page("Model Performance")
st.title("📈 Model performance")

report = ui.load_report()
if not report:
    st.warning("No training report found. Run `make train`.")
    st.stop()

m = report["test_metrics"]
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("AUC-ROC", f"{m['auc_roc']:.3f}")
c2.metric("PR-AUC", f"{m['pr_auc']:.3f}", help=f"Base rate {report['dataset']['default_rate']:.0%}")
c3.metric("Recall", f"{m['recall']:.0%}")
c4.metric("Precision", f"{m['precision']:.0%}")
c5.metric("Clients flagged", f"{m['flagged_rate']:.0%}")

tabs = st.tabs(["Model choice", "Calibration", "Decision & cost", "Explainability", "Fairness", "Leakage checks"])

with tabs[0]:
    st.markdown("#### Simulated BCEAO portfolio (5-fold CV on the training set)")
    if "cv_comparison" in report:
        st.dataframe(pd.DataFrame(report["cv_comparison"]).round(4), hide_index=True, width="stretch")
    oracle = report.get("oracle_auc_test")
    if oracle:
        st.info(
            f"All three models are within noise of each other, and the test AUC ({m['auc_roc']:.3f}) matches the "
            f"best achievable AUC ({oracle:.3f}) computed from the generator's true probabilities. "
            "The simulated data is close to additive, so it cannot tell the models apart."
        )
    bench = ui.load_report("benchmark_taiwan.json")
    if bench:
        st.markdown(f"#### Real data: {bench['dataset']['name']} ({bench['dataset']['rows']:,} clients)")
        st.dataframe(pd.DataFrame(bench["cv_comparison"]).round(4), hide_index=True, width="stretch")
        st.success(
            "On real repayment data XGBoost clearly beats logistic regression, which is why it is the production "
            "model. Run `make benchmark` to reproduce."
        )

with tabs[1]:
    cal = report["calibration"]
    st.markdown(
        f"`scale_pos_weight` makes XGBoost catch more defaults but inflates its scores. Platt scaling on a held-out "
        f"split fixes the probabilities that provisions are based on: Brier score **{cal['brier_raw_xgboost']:.3f} "
        f"→ {cal['brier_calibrated']:.3f}**."
    )
    if path := ui.figure_path("calibration.png"):
        st.image(str(path), width=520)

with tabs[2]:
    costs = report["cost_assumptions"]
    impact = report["business_impact_test_set_fcfa"]
    st.markdown(
        f"A client is flagged when **P(default) × balance × {costs['early_action_saved_share']:.0%} > "
        f"{ui.fcfa(costs['intervention_cost_fcfa'])}**: the expected saving from acting early must beat the cost "
        "of one intervention. Large exposures are therefore flagged at lower probabilities. Both cost figures are "
        "illustrative and configurable (`INTERVENTION_COST_FCFA`, `EARLY_ACTION_SAVED_SHARE`)."
    )
    if path := ui.figure_path("cost_curve.png"):
        st.image(str(path))
    labels = {
        "contact_no_one": "Contact no one",
        "contact_everyone": "Contact everyone",
        "global_threshold": f"Model, best single threshold ({impact['global_threshold']['threshold']:.2f})",
        "expected_value_rule": "Model, expected-value rule (production)",
    }
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Policy": label,
                    "Total cost": ui.fcfa(impact[key]["total_cost"]),
                    "Defaults caught": f"{impact[key]['recall']:.0%}",
                    "Clients contacted": f"{impact[key]['flagged_rate']:.0%}",
                }
                for key, label in labels.items()
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    st.markdown("**Sensitivity to the cost assumptions** (test portfolio)")
    st.dataframe(pd.DataFrame(report["cost_sensitivity"]).round(3), hide_index=True, width="stretch")
    if path := ui.figure_path("confusion_matrix.png"):
        st.image(str(path), width=380)

with tabs[3]:
    st.markdown(
        "Global feature impact (SHAP on the test set). Every API response also returns the top five "
        "factors for that client."
    )
    if path := ui.figure_path("shap_summary.png"):
        st.image(str(path), width=700)
    if path := ui.figure_path("roc_pr.png"):
        st.image(str(path))

with tabs[4]:
    leak = report["leakage"]
    st.markdown(
        "Flag rate vs. observed default rate per group. Sector is a legitimate risk driver here. **Age** is a model "
        "input, and young clients are flagged far more often. Retraining without age changes test AUC from "
        f"**{leak['auc_all_features']:.3f}** to **{leak['auc_without_age']:.3f}**, so a real deployment could drop "
        "it at little cost, which is what a regulator would likely ask for."
    )
    if path := ui.figure_path("group_metrics.png"):
        st.image(str(path))
    for key, label in [("business_sector", "Business sector"), ("age_band", "Age band")]:
        st.markdown(f"**{label}**")
        st.dataframe(pd.DataFrame(report["groups"][key]).round(3), hide_index=True, width="stretch")
    bench = ui.load_report("benchmark_taiwan.json")
    if bench:
        st.markdown("**Real data, by sex (not a model input)**")
        st.dataframe(pd.DataFrame(bench["fairness_by_sex"]["groups"]).round(3), hide_index=True, width="stretch")

with tabs[5]:
    leak = report["leakage"]
    st.markdown(
        f"Dropping the current-delinquency features (days since last payment, unpaid installments, consecutive "
        f"delays...) only moves test AUC from **{leak['auc_all_features']:.3f}** to "
        f"**{leak['auc_without_delinquency_state']:.3f}**. In the simulated data every feature is driven by the "
        f"same hidden risk segment, so any single one carries most of the signal:"
    )
    st.dataframe(pd.DataFrame(leak["top_single_feature_auc"]).round(3), hide_index=True, width="stretch")
