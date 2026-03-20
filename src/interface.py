import streamlit as st
import pandas as pd
import requests
import json
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px


st.set_page_config(
    page_title="Bank Recovery I-SIB",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* General style */
    .main {
        background-color: #f8f9fa;
    }
    
    /* Cards */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin: 10px 0;
    }
    
    .success-card {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    .warning-card {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    .danger-card {
        background: linear-gradient(135deg, #fa709a 0%, #fee140 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    /* Titles */
    .big-title {
        font-size: 3rem;
        font-weight: bold;
        color: #1e3a8a;
        text-align: center;
        margin-bottom: 10px;
    }
    
    .subtitle {
        font-size: 1.2rem;
        color: #64748b;
        text-align: center;
        margin-bottom: 30px;
    }
    
    /* Badges */
    .badge-healthy {
        background-color: #10b981;
        color: white;
        padding: 5px 15px;
        border-radius: 20px;
        font-weight: bold;
        display: inline-block;
    }
    
    .badge-under-watch {
        background-color: #f59e0b;
        color: white;
        padding: 5px 15px;
        border-radius: 20px;
        font-weight: bold;
        display: inline-block;
    }
    
    .badge-pre-doubtful {
        background-color: #ef4444;
        color: white;
        padding: 5px 15px;
        border-radius: 20px;
        font-weight: bold;
        display: inline-block;
    }
    
    .badge-doubtful {
        background-color: #991b1b;
        color: white;
        padding: 5px 15px;
        border-radius: 20px;
        font-weight: bold;
        display: inline-block;
    }
    
    .badge-compromised {
        background-color: #000000;
        color: white;
        padding: 5px 15px;
        border-radius: 20px;
        font-weight: bold;
        display: inline-block;
    }
    
    /* Divider */
    .divider {
        margin: 30px 0;
        border-top: 2px solid #e5e7eb;
    }
    
    /* Info box */
    .info-box {
        background-color: #f0fdf4;
        border-left: 4px solid #16a34a;
        padding: 15px;
        border-radius: 5px;
        margin: 15px 0;
        color: #15803d;
    }
</style>
""", unsafe_allow_html=True)

API_URL = "http://localhost:8000"


def get_classification_badge(classification):
    """Returns a styled HTML badge based on the classification"""
    badges = {
        "PERFORMING": "badge-healthy",
        "WATCH_LIST": "badge-under-watch",
        "SUBSTANDARD": "badge-pre-doubtful",
        "DOUBTFUL": "badge-doubtful",
        "LOSS": "badge-compromised"
    }
    badge_class = badges.get(classification, "badge-healthy")
    return f'<span class="{badge_class}">{classification}</span>'


def get_urgency_color(urgency):
    """Returns a color based on the urgency level"""
    colors = {
        "Low": "#10b981",
        "Medium": "#f59e0b",
        "Medium-High": "#f97316",
        "High": "#ef4444",
        "Very High": "#dc2626",
        "Critical": "#991b1b"
    }
    return colors.get(urgency, "#6b7280")

def format_amount(amount):
    """Formats an amount in FCFA"""
    return f"{amount:,.0f}".replace(",", " ") + " FCFA"

def create_gauge_chart(value, title, max_value=1):
    """Creates a gauge chart"""
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=value * 100,
        title={'text': title, 'font': {'size': 20}},
        delta={'reference': 50},
        gauge={
            'axis': {'range': [None, max_value * 100]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, 30], 'color': "#10b981"},
                {'range': [30, 60], 'color': "#f59e0b"},
                {'range': [60, 100], 'color': "#ef4444"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 60
            }
        }
    ))
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=50, b=20))
    return fig

def create_process_decision_flow():

    nodes = [
        {"step": "1", "label": "Client Data\n(38 features)",  "x": 0, "color": "#3B82F6"},
        {"step": "2", "label": "Preprocessing\nPipeline",     "x": 1, "color": "#8B5CF6"},
        {"step": "3", "label": "XGBoost\nModel",              "x": 2, "color": "#EC4899"},
        {"step": "4", "label": "BCEAO\nClassification",       "x": 3, "color": "#F59E0B"},
        {"step": "5", "label": "Provision\nCalculation",      "x": 4, "color": "#10B981"},
        {"step": "6", "label": "Recovery\nStrategy",          "x": 5, "color": "#EF4444"},
        {"step": "7", "label": "Final\nRecommendation",       "x": 6, "color": "#6366F1"},
    ]

    fig = go.Figure()

    # Circles with step numbers inside
    fig.add_trace(go.Scatter(
        x=[n["x"] for n in nodes],
        y=[1] * len(nodes),
        mode="markers+text",
        marker=dict(size=70, color=[n["color"] for n in nodes],
                    line=dict(color="white", width=3)),
        text=[n["step"] for n in nodes],
        textposition="middle center",
        textfont=dict(color="white", size=18, family="Arial Black"),
        showlegend=False,
        hoverinfo="skip",
    ))

    # Labels below each circle
    for node in nodes:
        fig.add_annotation(
            x=node["x"], y=0.45,
            text=node["label"].replace("\n", "<br>"),
            showarrow=False,
            font=dict(size=11, color="#1e293b", family="Arial"),
            align="center",
        )

    # Arrows between circles
    for i in range(len(nodes) - 1):
        fig.add_annotation(
            x=nodes[i + 1]["x"] - 0.38, y=1,
            ax=nodes[i]["x"] + 0.38,    ay=1,
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True,
            arrowhead=2, arrowsize=1.4, arrowwidth=2,
            arrowcolor="#94A3B8",
        )

    fig.update_layout(
        title=dict(text="Recovery System Decision Flow",
                   font=dict(size=15, color="#1e3a8a"), x=0.5, xanchor="center"),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False,
                   range=[-0.6, 6.6]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False,
                   range=[0.1, 1.6]),
        height=280,
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(l=20, r=20, t=50, b=10),
    )

    return fig

def create_evolution_chart(current_days, future_days):
    """Creates a chart showing the evolution of delay days"""
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=["Today", "In 30 days"],
        y=[current_days, future_days],
        mode='lines+markers',
        name='Evolution',
        line=dict(color='#3b82f6', width=3),
        marker=dict(size=15, color=['#10b981', '#ef4444'] if future_days > current_days else ['#10b981', '#10b981'])
    ))
    
    # Add BCEAO thresholds
    fig.add_hline(y=30, line_dash="dash", line_color="orange",
                  annotation_text="WATCH_LIST threshold (30d)")
    fig.add_hline(y=90, line_dash="dash", line_color="red",
                  annotation_text="SUBSTANDARD threshold (90d)")
    fig.add_hline(y=180, line_dash="dash", line_color="darkred",
                  annotation_text="DOUBTFUL threshold (180d)")
    
    fig.update_layout(
        title="Projected Delay Evolution",
        xaxis_title="Period",
        yaxis_title="Delay days",
        height=400,
        hovermode='x unified'
    )
    
    return fig

def create_feature_importance_chart():
    
    # Top 15 important features
    features_importance = {
        'on_time_payment_rate': 290,
        'seniority_months': 175,
        'credit_utilization_rate': 140,
        'unpaid_installments': 110,
        'debt_ratio': 95,
        'business_sector_PUBLIC_SECTOR': 85,
        'avg_interest_rate': 75,
        'business_sector_TRANSPORT': 70,
        'max_historical_delay_days': 65,
        'collateral_type_MORTGAGE': 60,
        'overdrafts_6months': 60,
        'business_sector_REGULATED_SECTOR': 55,
        'days_since_last_payment': 55,
        'monthly_income': 50,
        'business_sector_TELECOMS': 45
    }
    
    df_importance = pd.DataFrame({
        'Feature': list(features_importance.keys()),
        'Importance': list(features_importance.values())
    })
    
    df_importance = df_importance.sort_values('Importance', ascending=True)
    
    fig = go.Figure(go.Bar(
        x=df_importance['Importance'],
        y=df_importance['Feature'],
        orientation='h',
        marker=dict(
            color=df_importance['Importance'],
            colorscale='Blues',
            showscale=True,
            colorbar=dict(title="Importance")
        ),
        text=df_importance['Importance'],
        textposition='outside',
        textfont=dict(size=10)
    ))
    
    fig.update_layout(
        title="Top 15 Important Variables (XGBoost)",
        xaxis_title="Importance",
        yaxis_title="",
        height=600,
        showlegend=False,
        margin=dict(l=250, r=50, t=50, b=50)
    )
    
    return fig



st.markdown('<div class="big-title">🏦 Bank Recovery System</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">ML Platform for recovery prediction and management</div>', unsafe_allow_html=True)

with st.sidebar:
    st.image("https://via.placeholder.com/300x100/1e3a8a/ffffff?text=ISIB+BANK", width=True)
    
    st.markdown("### 📋 Navigation")
    page = st.radio(
        "",
        ["🏠 Home", "🔍 Single Client Prediction", "📊 Batch Analysis", "🎯 Decision Process", "📈 Statistics", "ℹ️ About"],
        label_visibility="collapsed"
    )
    
    st.markdown("---")
    
    st.markdown("### ⚙️ Configuration")
    api_status = st.empty()
    
    # API connection test
    try:
        response = requests.get(f"{API_URL}/health", timeout=2)
        if response.status_code == 200:
            api_status.success(" API connected")
        else:
            api_status.error(" API unavailable")
    except:
        api_status.error(" API unavailable")
    
    st.markdown("---")
    
    st.markdown("### 📊 BCEAO Standards")
    st.info("""
    **Classifications:**
    - PERFORMING: 0-30 days
    - WATCH_LIST: 31-90 days
    - SUBSTANDARD: 91-180 days
    - DOUBTFUL: 181-360 days
    - LOSS: 360+ days
    """)

# PAGE 1: HOME

if page == "🏠 Home":
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
            <h2>🎯 Intelligent Prediction</h2>
            <p>Anticipate payment defaults with 89% accuracy</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="success-card">
            <h2>💰 Financial Optimization</h2>
            <p>Reduce provisions and maximize the recovery rate</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="warning-card">
            <h2>⚡ Preventive Actions</h2>
            <p>Tailored strategies based on risk profile</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    
    st.markdown("## 🚀 Key Features")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 🔍 Individual Analysis
        - Deterioration risk prediction
        - Automatic BCEAO classification
        - Personalized recovery strategy
        - Recoverable amount estimation
        - Automatic provision calculation
        
        ### 📊 Batch Analysis
        - Process multiple clients simultaneously
        - Export results to CSV
        - Comparative visualizations
        - Automatic action prioritization
        """)
    
    with col2:
        st.markdown("""
        ### 🎯 ML Model
        - XGBoost optimized with 38 features
        - AUC score of 0.89 on the default class
        - Complete pipeline
        - Real-time updates
        
        ### 🏦 BCEAO Compliance
        - Regulatory classifications
        - Provision rates per standards
        - Strategies per UEMOA thresholds
        - Complete documentation
        """)
    
    
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    
    st.markdown("## 📈 Model Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    col1.metric("Recall", "70%", help="Default detection rate")
    col2.metric("Precision", "55%", help="Reliability of positive predictions")
    col3.metric("F1-Score", "61%", help="Precision/Recall balance")
    col4.metric("AUC-ROC", "0.89", help="Model discriminative capacity")


# PAGE 2: SINGLE PREDICTION

elif page == "🔍 Single Client Prediction":
    
    st.markdown("## 🔍 Client Analysis")
    
    st.markdown('<div class="info-box">💡 <b>Tip:</b> Fill in the client information or use a pre-defined profile</div>', unsafe_allow_html=True)
    
    # Pre-defined profile selection
    profile_type = st.selectbox(
        "Load a pre-defined profile",
        ["Custom", "Excellent Client (PERFORMING)", "Moderate Risk Client", "High Risk Client", "Critical Client"]
    )
    
    # Pre-defined profiles
    profiles = {
        "Excellent Client (PERFORMING)": {
            "client_id": "CLI000001",
            "age": 45,
            "seniority_months": 120,
            "monthly_income": 1500000,
            "num_dependents": 2,
            "days_since_last_payment": 15,
            "on_time_payment_rate": 0.95,
            "collateral_type": "GUARANTEE",
            "business_sector": "PUBLIC_SECTOR"
        },
        "Moderate Risk Client": {
            "client_id": "CLI000003",
            "age": 42,
            "seniority_months": 90,
            "monthly_income": 1200000,
            "num_dependents": 4,
            "days_since_last_payment": 65,
            "on_time_payment_rate": 0.78,
            "collateral_type": "PLEDGE",
            "business_sector": "TRADE"
        },
        "High Risk Client": {
            "client_id": "CLI000007",
            "age": 33,
            "seniority_months": 36,
            "monthly_income": 650000,
            "num_dependents": 4,
            "days_since_last_payment": 85,
            "on_time_payment_rate": 0.55,
            "collateral_type": "NONE",
            "business_sector": "INFORMAL"
        },
        "Critical Client": {
            "client_id": "CLI000010",
            "age": 31,
            "seniority_months": 18,
            "monthly_income": 400000,
            "num_dependents": 6,
            "days_since_last_payment": 380,
            "on_time_payment_rate": 0.25,
            "collateral_type": "NONE",
            "business_sector": "INFORMAL"
        }
    }
    
    # Form
    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("### 👤 Client Profile")
            default_vals = profiles.get(profile_type, {})
            
            client_id = st.text_input("Client ID", value=default_vals.get("client_id", "CLI000999"))
            account_id = st.text_input("Account ID", value="CPT000999")
            age = st.number_input("Age", 18, 100, value=default_vals.get("age", 35))
            seniority_months = st.number_input("Seniority (months)", 0, 500, value=default_vals.get("seniority_months", 48))
            monthly_income = st.number_input("Monthly income (FCFA)", 0, 10000000, value=default_vals.get("monthly_income", 800000), step=50000)
            num_dependents = st.number_input("Number of dependents", 0, 20, value=default_vals.get("num_dependents", 3))
        
        with col2:
            st.markdown("### 💰 Financial Information")
            num_active_loans = st.number_input("Number of active loans", 0, 10, value=2)
            total_loans_amount = st.number_input("Total loans amount (FCFA)", 0, 100000000, value=10000000, step=500000)
            remaining_balance = st.number_input("Remaining balance (FCFA)", 0, 100000000, value=5000000, step=500000)
            debt_ratio = st.slider("Debt ratio", 0.0, 2.0, value=0.38, step=0.01)
            credit_utilization_rate = st.slider("Credit utilization rate", 0.0, 1.5, value=0.50, step=0.01)
            main_account_balance = st.number_input("Account balance (FCFA)", -5000000, 10000000, value=180000, step=10000)
        
        with col3:
            st.markdown("### 📊 Payment Behavior")
            days_since_last_payment = st.number_input("Days since last payment", 0, 500, value=default_vals.get("days_since_last_payment", 25))
            on_time_payment_rate = st.slider("On-time payment rate", 0.0, 1.0, value=default_vals.get("on_time_payment_rate", 0.92), step=0.01)
            consecutive_delays = st.number_input("Consecutive delays", 0, 50, value=1)
            payment_incidents = st.number_input("Payment incidents", 0, 50, value=0)
            collateral_type = st.selectbox("Collateral type", ["MORTGAGE", "GUARANTEE", "PLEDGE", "NONE"], 
                                        index=["MORTGAGE", "GUARANTEE", "PLEDGE", "NONE"].index(default_vals.get("collateral_type", "GUARANTEE")))
            business_sector = st.selectbox("Business sector", ["PUBLIC_SECTOR", "REGULATED_SECTOR", "INDUSTRY", "TELECOMS", "SERVICES", "TRADE", "CONSTRUCTION", "TRANSPORT", "AGRICULTURE", "INFORMAL"],
                                           index=["PUBLIC_SECTOR", "REGULATED_SECTOR", "INDUSTRY", "TELECOMS", "SERVICES", "TRADE", "CONSTRUCTION", "TRANSPORT", "AGRICULTURE", "INFORMAL"].index(default_vals.get("business_sector", "SERVICES")))
        
        # Remaining fields (hidden in an expander)
        with st.expander("➕ Additional Information"):
            col1, col2 = st.columns(2)
            
            with col1:
                num_accounts = st.number_input("Number of accounts", 1, 10, value=1)
                transactions_3months = st.number_input("Transactions (3 months)", 0, 200, value=28)
                avg_transaction_amount = st.number_input("Avg transaction amount (FCFA)", 0, 5000000, value=75000, step=5000)
                overdrafts_6months = st.number_input("Overdrafts (6 months)", 0, 50, value=1)
                avg_loan_duration_months = st.number_input("Avg loan duration (months)", 1, 360, value=48)
            
            with col2:
                avg_interest_rate = st.number_input("Avg interest rate (%)", 0.0, 0.50, value=0.13, step=0.1)
                total_installments = st.number_input("Total installments", 0, 500, value=48)
                paid_installments = st.number_input("Paid installments", 0, 500, value=42)
                unpaid_installments = st.number_input("Unpaid installments", 0, 500, value=6)
                max_historical_delay_days = st.number_input("Max historical delay (days)", 0, 500, value=30)
                credit_requests_12months = st.number_input("Credit requests (12 months)", 0, 20, value=1)
        
        submit_button = st.form_submit_button("🚀 Run Prediction", use_container_width=True, type="primary")
    
    # Prediction processing
    if submit_button:
        with st.spinner("⏳ Analysis in progress..."):
            
            # Prepare data
            client_data = {
                "client_id": client_id,
                "account_id": account_id,
                "age": age,
                "seniority_months": seniority_months,
                "monthly_income": monthly_income,
                "num_dependents": num_dependents,
                "num_active_loans": num_active_loans,
                "total_loans_amount": total_loans_amount,
                "remaining_balance": remaining_balance,
                "debt_ratio": debt_ratio,
                "credit_utilization_rate": credit_utilization_rate,
                "main_account_balance": main_account_balance,
                "num_accounts": num_accounts,
                "transactions_3months": transactions_3months,
                "avg_transaction_amount": avg_transaction_amount,
                "overdrafts_6months": overdrafts_6months,
                "avg_loan_duration_months": avg_loan_duration_months,
                "avg_interest_rate": avg_interest_rate,
                "total_installments": total_installments,
                "paid_installments": paid_installments,
                "unpaid_installments": unpaid_installments,
                "days_since_last_payment": days_since_last_payment,
                "on_time_payment_rate": on_time_payment_rate,
                "consecutive_delays": consecutive_delays,
                "max_historical_delay_days": max_historical_delay_days,
                "credit_requests_12months": credit_requests_12months,
                "payment_incidents": payment_incidents,
                "collateral_type": collateral_type,
                "business_sector": business_sector
            }
            
            try:
                # API call
                response = requests.post(f"{API_URL}/predict", json=client_data)
                
                if response.status_code == 200:
                    result = response.json()
                    
                    st.success("✅ Analysis completed successfully!")
                    
                    st.markdown("---")
                    
                    # SECTION 1: Overview
                    st.markdown("## 📊 Overview")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric(
                            "Current Classification",
                            result['current_classification'],
                            help="BCEAO classification based on current delay days"
                        )
                    
                    with col2:
                        st.metric(
                            "Future Classification (30d)",
                            result['future_classification_30d'],
                            delta=f"{result['estimated_delay_days_30d'] - result['current_delay_days']}d",
                            delta_color="inverse",
                            help="Projected classification in 30 days"
                        )
                    
                    with col3:
                        st.metric(
                            "ML Risk",
                            result['ml_risk'],
                            help="Risk level predicted by the model"
                        )
                    
                    with col4:
                        urgency_color = get_urgency_color(result['urgency'])
                        st.markdown(f"""
                        <div style="text-align: center;">
                            <p style="color: #64748b; font-size: 0.875rem; margin-bottom: 0.25rem;">Urgency</p>
                            <p style="color: {urgency_color}; font-size: 1.875rem; font-weight: bold; margin: 0;">{result['urgency']}</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    st.markdown("---")
                    
                    # SECTION 2: Charts
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        # Probability gauge
                        fig_prob = create_gauge_chart(
                            result['deterioration_probability'],
                            "Deterioration Probability"
                        )
                        st.plotly_chart(fig_prob, use_container_width=True)
                    
                    with col2:
                        # Delay evolution
                        fig_evolution = create_evolution_chart(
                            result['current_delay_days'],
                            result['estimated_delay_days_30d']
                        )
                        st.plotly_chart(fig_evolution, use_container_width=True)
                    
                    st.markdown("---")
                    
                    # SECTION 3: Financial Analysis
                    st.markdown("## 💰 Financial Analysis")
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.markdown(f"""
                        <div class="metric-card">
                            <h3>Remaining Balance</h3>
                            <h2>{format_amount(result['remaining_balance_fcfa'])}</h2>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col2:
                        st.markdown(f"""
                        <div class="success-card">
                            <h3>Recoverable Amount</h3>
                            <h2>{format_amount(result['estimated_recoverable_amount'])}</h2>
                            <p>Rate: {result['recovery_rate']*100:.1f}%</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col3:
                        st.markdown(f"""
                        <div class="warning-card">
                            <h3>Provision to Set</h3>
                            <h2>{format_amount(result['provision_to_set'])}</h2>
                            <p>Rate: {result['provision_rate']*100:.0f}%</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    st.markdown("---")
                    
                    # SECTION 4: Recovery Strategy
                    st.markdown("## 🎯 Recovery Strategy")
                    
                    col1, col2 = st.columns([3, 2])

                    with col1:
                        st.markdown(f"""
                        <div style="background-color: white; padding: 25px; border-radius: 10px;
                                    border-left: 5px solid {urgency_color}; height: 100%;">
                            <h3 style="color: {urgency_color}; margin-top: 0;">{result['strategy']}</h3>
                            <p style="font-size: 1.1rem; color: #1e293b; margin-bottom: 15px;">
                                <strong>Immediate action:</strong> {result['immediate_action']}
                            </p>
                            <p style="color: #64748b;">
                                <strong>Recommended channel:</strong> {result['channel']}
                            </p>
                        </div>
                        """, unsafe_allow_html=True)

                    with col2:
                        recoverable = result['estimated_recoverable_amount']
                        provision   = result['provision_to_set']
                        total       = recoverable + provision
                        fig_pie = go.Figure(data=[go.Pie(
                            labels=['Recoverable', 'Provision'],
                            values=[recoverable, provision],
                            hole=0.45,
                            marker_colors=['#10b981', '#ef4444'],
                            textinfo='label+percent',
                            textfont=dict(size=13),
                            hovertemplate='<b>%{label}</b><br>%{value:,.0f} FCFA<br>%{percent}<extra></extra>'
                        )])
                        fig_pie.update_layout(
                            title=dict(
                                text="Financial Breakdown",
                                x=0.5, xanchor="center",
                                font=dict(size=14)
                            ),
                            height=380,
                            showlegend=True,
                            legend=dict(orientation="h", yanchor="bottom", y=-0.15,
                                        xanchor="center", x=0.5),
                            margin=dict(l=10, r=10, t=50, b=40),
                            annotations=[dict(
                                text=f"{recoverable/total*100:.0f}%<br>recoverable",
                                x=0.5, y=0.5, font_size=13,
                                showarrow=False, font_color="#1e293b"
                            )]
                        )
                        st.plotly_chart(fig_pie, use_container_width=True)
                    
                    st.markdown("---")
                    
                    # SECTION 5: Full Details
                    with st.expander("📋 View all details"):
                        st.json(result)
                
                else:
                    st.error(f"❌ API Error: {response.status_code}")
                    st.json(response.json())
                    
            except requests.exceptions.ConnectionError:
                st.error("❌ Unable to connect to the API. Please verify it is running.")
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")


# PAGE 3: BATCH ANALYSIS

elif page == "📊 Batch Analysis":
    
    st.markdown("## 📊 Analysis of Multiple Clients")
    
    st.markdown('<div class="info-box">💡 <b>Tip:</b> Upload a CSV file or use the sample data</div>', unsafe_allow_html=True)
    
    # Option 1: Use sample data
    use_sample = st.checkbox("Use the 5 sample clients", value=True)
    
    if use_sample:
        st.info("📂 Using sample data (5 clients)")
        
        # Data for the 5 essential cases
        sample_clients = [
            {
                "client_id": "CLI000001",
                "account_id": "CPT000001",
                "age": 45,
                "seniority_months": 120,
                "monthly_income": 1500000,
                "num_dependents": 2,
                "num_active_loans": 1,
                "total_loans_amount": 15000000,
                "remaining_balance": 3000000,
                "debt_ratio": 0.20,
                "credit_utilization_rate": 0.20,
                "main_account_balance": 500000,
                "num_accounts": 2,
                "transactions_3months": 45,
                "avg_transaction_amount": 120000,
                "overdrafts_6months": 0,
                "avg_loan_duration_months": 60,
                "avg_interest_rate": 0.12,
                "total_installments": 60,
                "paid_installments": 55,
                "unpaid_installments": 5,
                "days_since_last_payment": 15,
                "on_time_payment_rate": 0.95,
                "consecutive_delays": 0,
                "max_historical_delay_days": 20,
                "credit_requests_12months": 0,
                "payment_incidents": 0,
                "collateral_type": "GUARANTEE",
                "business_sector": "PUBLIC_SECTOR"
            },
            {
                "client_id": "CLI000002",
                "account_id": "CPT000002",
                "age": 38,
                "seniority_months": 84,
                "monthly_income": 1100000,
                "num_dependents": 3,
                "num_active_loans": 2,
                "total_loans_amount": 12000000,
                "remaining_balance": 6000000,
                "debt_ratio": 0.55,
                "credit_utilization_rate": 0.50,
                "main_account_balance": 150000,
                "num_accounts": 1,
                "transactions_3months": 32,
                "avg_transaction_amount": 85000,
                "overdrafts_6months": 1,
                "avg_loan_duration_months": 48,
                "avg_interest_rate": 0.14,
                "total_installments": 48,
                "paid_installments": 42,
                "unpaid_installments": 6,
                "days_since_last_payment": 45,
                "on_time_payment_rate": 0.85,
                "consecutive_delays": 2,
                "max_historical_delay_days": 50,
                "credit_requests_12months": 1,
                "payment_incidents": 2,
                "collateral_type": "PLEDGE",
                "business_sector": "SERVICES"
            },
            {
                "client_id": "CLI000003",
                "account_id": "CPT000003",
                "age": 42,
                "seniority_months": 90,
                "monthly_income": 1200000,
                "num_dependents": 4,
                "num_active_loans": 2,
                "total_loans_amount": 18000000,
                "remaining_balance": 10000000,
                "debt_ratio": 0.83,
                "credit_utilization_rate": 0.85,
                "main_account_balance": 80000,
                "num_accounts": 2,
                "transactions_3months": 28,
                "avg_transaction_amount": 95000,
                "overdrafts_6months": 3,
                "avg_loan_duration_months": 60,
                "avg_interest_rate": 0.14,
                "total_installments": 60,
                "paid_installments": 48,
                "unpaid_installments": 12,
                "days_since_last_payment": 65,
                "on_time_payment_rate": 0.78,
                "consecutive_delays": 4,
                "max_historical_delay_days": 70,
                "credit_requests_12months": 2,
                "payment_incidents": 4,
                "collateral_type": "PLEDGE",
                "business_sector": "TRADE"
            },
            {
                "client_id": "CLI000007",
                "account_id": "CPT000007",
                "age": 33,
                "seniority_months": 36,
                "monthly_income": 650000,
                "num_dependents": 4,
                "num_active_loans": 2,
                "total_loans_amount": 8000000,
                "remaining_balance": 6500000,
                "debt_ratio": 1.00,
                "credit_utilization_rate": 0.95,
                "main_account_balance": -50000,
                "num_accounts": 1,
                "transactions_3months": 18,
                "avg_transaction_amount": 45000,
                "overdrafts_6months": 5,
                "avg_loan_duration_months": 36,
                "avg_interest_rate": 0.16,
                "total_installments": 36,
                "paid_installments": 24,
                "unpaid_installments": 12,
                "days_since_last_payment": 85,
                "on_time_payment_rate": 0.55,
                "consecutive_delays": 6,
                "max_historical_delay_days": 90,
                "credit_requests_12months": 3,
                "payment_incidents": 8,
                "collateral_type": "NONE",
                "business_sector": "INFORMAL"
            },
            {
                "client_id": "CLI000010",
                "account_id": "CPT000010",
                "age": 31,
                "seniority_months": 18,
                "monthly_income": 400000,
                "num_dependents": 6,
                "num_active_loans": 1,
                "total_loans_amount": 5000000,
                "remaining_balance": 4800000,
                "debt_ratio": 1.20,
                "credit_utilization_rate": 1.10,
                "main_account_balance": -150000,
                "num_accounts": 1,
                "transactions_3months": 8,
                "avg_transaction_amount": 25000,
                "overdrafts_6months": 8,
                "avg_loan_duration_months": 24,
                "avg_interest_rate": 0.18,
                "total_installments": 24,
                "paid_installments": 6,
                "unpaid_installments": 18,
                "days_since_last_payment": 380,
                "on_time_payment_rate": 0.25,
                "consecutive_delays": 12,
                "max_historical_delay_days": 400,
                "credit_requests_12months": 5,
                "payment_incidents": 15,
                "collateral_type": "NONE",
                "business_sector": "INFORMAL"
            }
        ]
        
        # Display data
        df_sample = pd.DataFrame(sample_clients)
        st.dataframe(
            df_sample[['client_id', 'age', 'monthly_income', 'days_since_last_payment', 'collateral_type', 'business_sector']],
            use_container_width=True
        )
        
        if st.button("🚀 Run Batch Analysis", type="primary", use_container_width=True):
            with st.spinner("⏳ Analyzing 5 clients..."):
                
                results = []
                try:
                    response = requests.post(f"{API_URL}/predict/batch", json={"clients": sample_clients})
                    
                    if response.status_code == 200:
                        results = response.json()["predictions"]
                    else:
                        st.error(f"API Error: {response.status_code} - {response.text}")
                except Exception as e:
                    st.error(f"Connection error: {str(e)}")
                
                if results:
                    st.success(f"✅ Analysis completed: {len(results)} clients processed")
                    
                    # Create results DataFrame
                    df_results = pd.DataFrame(results)
                    
                    st.markdown("---")
                    
                    # SECTION 1: Overview
                    st.markdown("## 📊 Overview")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    
                    col1.metric(
                        "Clients Analyzed",
                        len(results)
                    )
                    
                    col2.metric(
                        "High Risk",
                        len(df_results[df_results['ml_risk'] == 'High']),
                        delta=f"{len(df_results[df_results['ml_risk'] == 'High'])/len(results)*100:.0f}%"
                    )
                    
                    col3.metric(
                        "Total Remaining Balance",
                        format_amount(df_results['remaining_balance_fcfa'].sum())
                    )
                    
                    col4.metric(
                        "Total Recoverable",
                        format_amount(df_results['estimated_recoverable_amount'].sum())
                    )
                    
                    st.markdown("---")
                    
                    # SECTION 2: Charts
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        # Risk distribution
                        fig_risk = px.pie(
                            df_results,
                            names='ml_risk',
                            title='ML Risk Distribution',
                            color='ml_risk',
                            color_discrete_map={
                                'Low': '#10b981',
                                'Medium': '#f59e0b',
                                'High': '#ef4444'
                            }
                        )
                        st.plotly_chart(fig_risk, use_container_width=True)
                    
                    with col2:
                        # Classification distribution
                        fig_class = px.bar(
                            df_results.groupby('future_classification_30d').size().reset_index(name='count'),
                            x='future_classification_30d',
                            y='count',
                            title='Future Classifications (30d)',
                            color='future_classification_30d',
                            color_discrete_map={
                                'PERFORMING': '#10b981',
                                'WATCH_LIST': '#f59e0b',
                                'SUBSTANDARD': '#ef4444',
                                'DOUBTFUL': '#dc2626',
                                'LOSS': '#110505'
                            }
                        )
                        st.plotly_chart(fig_class, use_container_width=True)
                    
                    st.markdown("---")
                    
                    # SECTION 3: Detailed table
                    st.markdown("## 📋 Detailed Results")
                    
                    # Prepare display table
                    df_display = df_results[[
                        'client_id',
                        'current_classification',
                        'future_classification_30d',
                        'deterioration_probability',
                        'ml_risk',
                        'urgency',
                        'remaining_balance_fcfa',
                        'estimated_recoverable_amount',
                        'strategy'
                    ]].copy()
                    
                    df_display['deterioration_probability'] = df_display['deterioration_probability'].apply(lambda x: f"{x*100:.0f}%")
                    df_display['remaining_balance_fcfa'] = df_display['remaining_balance_fcfa'].apply(lambda x: f"{x:,.0f}".replace(",", " "))
                    df_display['estimated_recoverable_amount'] = df_display['estimated_recoverable_amount'].apply(lambda x: f"{x:,.0f}".replace(",", " "))
                    
                    st.dataframe(
                        df_display,
                        use_container_width=True,
                        height=400
                    )
                    
                    # SECTION 4: Export
                    st.markdown("---")
                    st.markdown("## 💾 Export Results")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        # CSV Export
                        csv = df_results.to_csv(index=False)
                        st.download_button(
                            label="📥 Download as CSV",
                            data=csv,
                            file_name=f"batch_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                            mime="text/csv",
                            use_container_width=True
                        )
                    
                    with col2:
                        # JSON Export
                        json_str = json.dumps(results, indent=2, ensure_ascii=False)
                        st.download_button(
                            label="📥 Download as JSON",
                            data=json_str,
                            file_name=f"batch_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                            mime="application/json",
                            use_container_width=True
                        )
    
    else:
        # Option 2: Upload CSV
        all_required_cols = [
            'client_id', 'account_id', 'age', 'seniority_months', 'monthly_income',
            'num_dependents', 'num_active_loans', 'total_loans_amount', 'remaining_balance',
            'debt_ratio', 'main_account_balance', 'num_accounts', 'transactions_3months',
            'avg_transaction_amount', 'overdrafts_6months', 'avg_loan_duration_months',
            'avg_interest_rate', 'total_installments', 'paid_installments',
            'unpaid_installments', 'days_since_last_payment', 'on_time_payment_rate',
            'consecutive_delays', 'max_historical_delay_days', 'credit_requests_12months',
            'credit_utilization_rate', 'payment_incidents', 'collateral_type', 'business_sector'
        ]

        # Download CSV template
        template_df = pd.DataFrame(columns=all_required_cols)
        st.download_button(
            label="📄 Download CSV Template",
            data=template_df.to_csv(index=False),
            file_name="batch_template.csv",
            mime="text/csv",
            help="Download an empty CSV with the correct column headers"
        )

        uploaded_file = st.file_uploader("Choose a CSV file", type=['csv'])

        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.success(f"✅ File loaded: {len(df)} clients")
                st.dataframe(df.head(10), use_container_width=True)

                missing_cols = [col for col in all_required_cols if col not in df.columns]

                if missing_cols:
                    st.error(f"❌ Missing columns: {', '.join(missing_cols)}")
                else:
                    # Enforce correct types to avoid JSON serialisation errors
                    int_cols   = ['age', 'seniority_months', 'num_dependents', 'num_active_loans',
                                  'num_accounts', 'transactions_3months', 'overdrafts_6months',
                                  'total_installments', 'paid_installments', 'unpaid_installments',
                                  'days_since_last_payment', 'consecutive_delays',
                                  'max_historical_delay_days', 'credit_requests_12months',
                                  'payment_incidents']
                    float_cols = ['monthly_income', 'total_loans_amount', 'remaining_balance',
                                  'debt_ratio', 'main_account_balance', 'avg_transaction_amount',
                                  'avg_loan_duration_months', 'avg_interest_rate',
                                  'on_time_payment_rate', 'credit_utilization_rate']
                    for col in int_cols:
                        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype(int)
                    for col in float_cols:
                        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0).astype(float)

                    if st.button("🚀 Run Batch Analysis", type="primary", use_container_width=True):
                        with st.spinner(f"⏳ Analysing {len(df)} clients..."):
                            results = []
                            try:
                                clients_list = df[all_required_cols].to_dict(orient="records")
                                response = requests.post(
                                    f"{API_URL}/predict/batch",
                                    json={"clients": clients_list}
                                )
                                if response.status_code == 200:
                                    results = response.json()["predictions"]
                                else:
                                    st.error(f"API Error {response.status_code}: {response.text}")
                            except requests.exceptions.ConnectionError:
                                st.error("❌ Cannot reach API. Make sure it is running on port 8000.")
                            except Exception as e:
                                st.error(f"Connection error: {str(e)}")

                        if results:
                            st.success(f"✅ {len(results)}/{len(df)} clients processed")
                            df_results = pd.DataFrame(results)

                            st.markdown("---")
                            st.markdown("## 📊 Overview")
                            c1, c2, c3, c4 = st.columns(4)
                            c1.metric("Clients Analysed", len(results))
                            c2.metric("High Risk", len(df_results[df_results['ml_risk'] == 'High']),
                                      delta=f"{len(df_results[df_results['ml_risk']=='High'])/len(results)*100:.0f}%")
                            c3.metric("Total Remaining Balance",
                                      format_amount(df_results['remaining_balance_fcfa'].sum()))
                            c4.metric("Total Recoverable",
                                      format_amount(df_results['estimated_recoverable_amount'].sum()))

                            st.markdown("---")
                            col1, col2 = st.columns(2)
                            with col1:
                                fig_risk = px.pie(df_results, names='ml_risk',
                                                  title='ML Risk Distribution',
                                                  color='ml_risk',
                                                  color_discrete_map={'Low':'#10b981','Medium':'#f59e0b','High':'#ef4444'})
                                st.plotly_chart(fig_risk, use_container_width=True)
                            with col2:
                                fig_class = px.bar(
                                    df_results.groupby('future_classification_30d').size().reset_index(name='count'),
                                    x='future_classification_30d', y='count',
                                    title='Future Classifications (30d)',
                                    color='future_classification_30d',
                                    color_discrete_map={
                                        'PERFORMING':'#10b981','WATCH_LIST':'#f59e0b',
                                        'SUBSTANDARD':'#ef4444','DOUBTFUL':'#dc2626','LOSS':'#110505'
                                    })
                                st.plotly_chart(fig_class, use_container_width=True)

                            st.markdown("---")
                            st.markdown("## 📋 Detailed Results")
                            df_display = df_results[[
                                'client_id','current_classification','future_classification_30d',
                                'deterioration_probability','ml_risk','urgency',
                                'remaining_balance_fcfa','estimated_recoverable_amount','strategy'
                            ]].copy()
                            df_display['deterioration_probability'] = df_display['deterioration_probability'].apply(lambda x: f"{x*100:.0f}%")
                            df_display['remaining_balance_fcfa']     = df_display['remaining_balance_fcfa'].apply(lambda x: f"{x:,.0f}".replace(",", " "))
                            df_display['estimated_recoverable_amount'] = df_display['estimated_recoverable_amount'].apply(lambda x: f"{x:,.0f}".replace(",", " "))
                            st.dataframe(df_display, use_container_width=True, height=400)

                            st.markdown("---")
                            st.markdown("## 💾 Export Results")
                            col1, col2 = st.columns(2)
                            with col1:
                                st.download_button(
                                    label="📥 Download as CSV",
                                    data=df_results.to_csv(index=False),
                                    file_name=f"batch_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                                    mime="text/csv",
                                    use_container_width=True
                                )
                            with col2:
                                st.download_button(
                                    label="📥 Download as JSON",
                                    data=json.dumps(results, indent=2, ensure_ascii=False),
                                    file_name=f"batch_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                                    mime="application/json",
                                    use_container_width=True
                                )

            except Exception as e:
                st.error(f"❌ Error loading file: {str(e)}")
                

# PAGE: DECISION PROCESS

elif page == "🎯 Decision Process":
    
    st.markdown("## 🎯 Model Decision Process")
    
    st.markdown("""
    <div class="info-box">
    🔄 <b>Complete visualization</b> of the decision process from data collection to the final recommendation
    </div>
    """, unsafe_allow_html=True)
    
    # Flow diagram
    st.markdown("### 📊 Flow Diagram")
    
    fig_flow = create_process_decision_flow()
    st.plotly_chart(fig_flow, use_container_width=True)
    
    st.markdown("---")
    
    # Detailed explanation
    st.markdown("### 📝 Detailed Process Explanation")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        <div class="process-box">
            <h4>1️⃣ Data Collection</h4>
            <p><b>38 features collected</b> from I-SIB:</p>
            <ul>
                <li>Client information (age, sector, type)</li>
                <li>Payment history (on-time rate, delays)</li>
                <li>Financial data (amounts, income, debt)</li>
                <li>Collateral and guarantees</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="process-box">
            <h4>3️⃣ XGBoost Model</h4>
            <p><b>Default probability prediction</b></p>
            <ul>
                <li>150 decision trees</li>
                <li>Max depth: 5</li>
                <li>Optimized to maximize recall (70%)</li>
                <li>Feature importance calculated</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="process-box">
            <h4>5️⃣ Financial Calculation</h4>
            <p><b>Provision and recovery estimation</b></p>
            <ul>
                <li>Recoverable amount = (1 - proba) × outstanding_amount</li>
                <li>Provision = proba × outstanding_amount</li>
                <li>BCEAO standards compliance</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="process-box">
            <h4>2️⃣ Preprocessing</h4>
            <p><b>Automated sklearn pipeline</b></p>
            <ul>
                <li>Missing value imputation</li>
                <li>Numerical feature scaling</li>
                <li>Categorical feature encoding</li>
                <li>Feature engineering (ratios, aggregations)</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="process-box">
            <h4>4️⃣ BCEAO Classification</h4>
            <p><b>4 regulatory categories</b></p>
            <ul>
                <li>Healthy: Provision 1%</li>
                <li>Under Watch (healthy sub-category): Provision 20%</li>
                <li>Pre-Doubtful (doubtful sub-category): Provision 50%</li>
                <li>Doubtful: Provision 75%</li>
                <li>Compromised: Provision 100%</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="process-box">
            <h4>6️⃣ Strategy & Actions</h4>
            <p><b>Personalized recommendations</b></p>
            <ul>
                <li>Friendly reminder / Formal notice</li>
                <li>Repayment plan negotiation / Legal action</li>
                <li>Optimal channel (email, phone, mail)</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    

# PAGE 6: STATISTICS

elif page == "📈 Statistics":
    
    st.markdown("## 📈 Model Statistics")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🎯 Performance")
        
        metrics_data = {
            'Metric': ['Recall', 'Precision', 'F1-Score', 'AUC-ROC'],
            'Value': [0.70, 0.55, 0.61, 0.89]
        }
        
        fig = px.bar(
            metrics_data,
            x='Metric',
            y='Value',
            color='Value',
            color_continuous_scale='RdYlGn',
            text='Value'
        )
        fig.update_traces(texttemplate='%{text:.2%}', textposition='outside')
        fig.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### 📊 Confusion Matrix")
        
        confusion_data = [[758, 89], [46, 107]]
        
        fig = go.Figure(data=go.Heatmap(
            z=confusion_data,
            x=['Predicted Healthy', 'Predicted Default'],
            y=['Actual Healthy', 'Actual Default'],
            colorscale='Blues',
            text=confusion_data,
            texttemplate='%{text}',
            textfont={"size": 20}
        ))
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    st.markdown("### 📋 Metric Details")
    
    st.markdown("""
    | Metric | Value | Interpretation |
    |--------|-------|----------------|
    | **Recall** | 70% | The model detects 70% of true defaults |
    | **Precision** | 55% | Out of 100 alerts, 55 are justified |
    | **F1-Score** | 61% | Good overall balance (Precision-Recall tradeoff) |
    | **AUC-ROC** | 0.89 | Excellent discriminative capacity |
    """)

# PAGE 7: ABOUT

elif page == "ℹ️ About":
    
    st.markdown("## ℹ️ About the Project")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 🎓 Internship Project
        
        **Title:** Design and development of a machine learning-based bank recovery platform
        
        **Author:** Ndeye Ba
        
        **Institution:** I-SIB 
        
        **Year:** 2025
        
        **Internship:** 3 months
        """)
    
    with col2:
        st.markdown("""
        ### 🛠️ Technologies Used
        
        **Backend:**
        - FastAPI
        - Python 3.10
        - Scikit-learn
        - XGBoost
        
        **Frontend:**
        - Streamlit
        - Plotly
        - Pandas
        
        **Infrastructure:**
        - Docker
        - Docker Compose
        """)
    
    st.markdown("---")
    
    st.markdown("""
    ### 📊 Model Characteristics
    
    - **38 features** including demographic, financial, and behavioral data
    - **BCEAO classification** compliant with UEMOA standards
    - **Recovery strategies** tailored by risk level
    - **Automatic calculation** of provisions per regulation
    - **Recovery rate** estimated based on collateral and profile
    """)
    

# FOOTER

st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #64748b; padding: 20px;">
    🏦 I-SIB - Bank Recovery ML Module | Version 1.0.0 | © 2025
</div>
""", unsafe_allow_html=True)
