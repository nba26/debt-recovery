import plotly.graph_objects as go
import streamlit as st

import ui

FEATURES, XGB_PARAMS = ui.FEATURES, ui.XGB_PARAMS

ui.setup_page("How It Works")
st.title("🎯 How a recommendation is made")

steps = [
    ("Client data", f"{len(FEATURES)} features", "#3B82F6"),
    ("Preprocessing", "scaling + one-hot", "#8B5CF6"),
    ("XGBoost", "risk score", "#EC4899"),
    ("Calibration", "true probability", "#0EA5E9"),
    ("BCEAO class", "today + 30 days", "#F59E0B"),
    ("Provision &\nrecovery", "FCFA amounts", "#10B981"),
    ("Strategy", "action + channel", "#EF4444"),
]
fig = go.Figure(
    go.Scatter(
        x=list(range(len(steps))), y=[1] * len(steps), mode="markers+text",
        marker={"size": 64, "color": [s[2] for s in steps], "line": {"color": "white", "width": 3}},
        text=[str(i + 1) for i in range(len(steps))], textfont={"color": "white", "size": 18},
        hoverinfo="skip",
    )
)  # fmt: skip
for i, (title, sub, _) in enumerate(steps):
    fig.add_annotation(x=i, y=0.45, text=f"<b>{title.replace(chr(10), '<br>')}</b><br>{sub}", showarrow=False)
    if i:
        fig.add_annotation(
            x=i - 0.36,
            y=1,
            ax=i - 0.64,
            ay=1,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            arrowhead=2,
            arrowwidth=2,
            arrowcolor="#94A3B8",
        )
fig.update_layout(
    height=260,
    xaxis={"visible": False, "range": [-0.6, len(steps) - 0.4]},
    yaxis={"visible": False, "range": [0.05, 1.5]},
    plot_bgcolor="white",
    margin={"t": 10, "b": 10},
)
st.plotly_chart(fig, width="stretch")

c1, c2 = st.columns(2)
with c1:
    st.markdown(
        f"""
#### 1-2. Data and preprocessing
{len(FEATURES)} features: profile, loans, account activity, payment history, collateral and sector.
Numeric features use `RobustScaler` (FCFA amounts are heavy-tailed); categoricals are one-hot encoded.

#### 3. XGBoost
{XGB_PARAMS["n_estimators"]} trees, depth {XGB_PARAMS["max_depth"]}, learning rate {XGB_PARAMS["learning_rate"]},
`scale_pos_weight={XGB_PARAMS["scale_pos_weight"]}` to favour recall (a missed default costs far more than a call).

#### 4. Calibration
Platt scaling on a held-out quarter of the training data, so a score of 0.30 means about 30% of such
clients default. Provisions and the cost model need real probabilities.
"""
    )
with c2:
    st.markdown(
        """
#### 5. BCEAO classification
Days overdue today give the current class. A rule-based projection driven by the default probability
estimates days overdue in 30 days, which gives the future class and its provision rate
(1% / 20% / 50% / 75% / 100%).

#### 6. Provision and recovery
Provision = balance × regulatory rate of the projected class. The recoverable amount uses a recovery-rate
formula from the class, collateral, sector, debt ratio, savings and payment history.

#### 7. Strategy
Projected class and current delay map to a strategy, urgency and contact channel, from automated SMS to
litigation. A client is flagged for action when P(default) × balance × share saved by early action is
larger than the cost of an intervention, so large exposures are flagged at lower probabilities.
"""
    )

st.caption(
    "Steps 5-7 are deterministic business rules on top of the model; they are unit-tested in "
    "`tests/test_business_rules.py`."
)
