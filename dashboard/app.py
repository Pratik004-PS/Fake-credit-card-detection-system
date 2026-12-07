"""
dashboard/app.py
----------------
AI-Powered Credit Card Fraud Detection & Predictive Risk Analytics
Enterprise 9-Page Dark-Themed Data Science Dashboard (Streamlit + Plotly).
"""

import sys
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import streamlit as st

from dashboard.helpers import load_inference_bundle, load_json_artifact
from dashboard.pages_eda import (
    render_data_cleaning,
    render_data_exploration,
    render_feature_analysis,
    render_overview,
)
from dashboard.pages_ml import (
    render_analytics_report,
    render_batch_prediction,
    render_explainable_ai,
    render_fraud_detection,
    render_model_evaluation,
)

st.set_page_config(
    page_title="FinShield AI — Fraud Risk Analytics",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .stApp {
        background-color: #0b0e17;
        color: #e2e8f0;
    }
    [data-testid="stSidebar"] {
        background-color: #111625;
        border-right: 1px solid #1e263d;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #1d4ed8 100%);
        border: 1px solid rgba(96, 165, 250, 0.25);
        padding: 1.8rem 2.2rem;
        border-radius: 14px;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
        color: #f8fafc;
    }
    .hero-banner p {
        margin: 0.4rem 0 0 0;
        color: #cbd5e1;
        font-size: 1rem;
    }
    .kpi-card {
        background: #14192b;
        border: 1px solid #222b45;
        border-radius: 10px;
        padding: 1.1rem 1.2rem;
        margin-bottom: 0.8rem;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2);
    }
    .kpi-title {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
        margin-bottom: 0.3rem;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #f8fafc;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #94a3b8;
        margin-top: 0.2rem;
    }
</style>
""",
    unsafe_allow_html=True,
)

st.sidebar.markdown(
    "<h2 style='text-align:center; color:#f8fafc; margin-bottom:0;'>FinShield AI</h2>"
    "<p style='text-align:center; color:#94a3b8; font-size:0.82rem;'>Predictive Risk & Fraud Analytics</p>",
    unsafe_allow_html=True,
)
st.sidebar.markdown("---")

PAGES = {
    "1. Overview": render_overview,
    "2. Data Exploration": render_data_exploration,
    "3. Data Cleaning": render_data_cleaning,
    "4. Feature Analysis": render_feature_analysis,
    "5. Fraud Detection": render_fraud_detection,
    "6. Batch Prediction": render_batch_prediction,
    "7. Model Evaluation": render_model_evaluation,
    "8. Explainable AI": render_explainable_ai,
    "9. Analytics Report": render_analytics_report,
}

selected_page = st.sidebar.radio("Navigation", list(PAGES.keys()))

st.sidebar.markdown("---")
model, _, _, threshold = load_inference_bundle()
eval_metrics = load_json_artifact("artifacts/evaluation/evaluation_metrics.json")
st.sidebar.markdown("### Pipeline Status")
if model is not None:
    model_name = (eval_metrics or {}).get("model_name", type(model).__name__)
    st.sidebar.success(f"Model Active: **{model_name}**\nThreshold: `{threshold:.4f}`")
else:
    st.sidebar.warning("Model artifacts missing. Run `python run_pipeline.py`.")

PAGES[selected_page]()
