import streamlit as st

import ui

ui.setup_page("About")
st.title("ℹ️ About")

c1, c2 = st.columns(2)
with c1:
    st.markdown(
        """
#### Project
Machine-learning platform for retail debt recovery, built during a 3-month internship at **I-SIB** (2025)
and extended afterwards.

**Author:** Ndeye Ba

#### Data
The BCEAO portfolio is **simulated**: real bank data is confidential. The generator encodes UEMOA banking
patterns (sector risk, collateral, FCFA income ranges). The modelling approach is also benchmarked on the
public *Default of Credit Card Clients* dataset (30,000 real borrowers).
"""
    )
with c2:
    st.markdown(
        """
#### Stack
- **ML:** scikit-learn, XGBoost, SHAP, MLflow (optional tracking)
- **API:** FastAPI, Pydantic, Uvicorn
- **UI:** Streamlit, Plotly
- **Quality:** pytest, ruff, mypy, GitHub Actions
- **Ops:** Docker, Docker Compose, PSI drift monitoring
"""
    )
