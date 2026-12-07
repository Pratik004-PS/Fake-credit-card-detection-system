"""
dashboard/helpers.py
--------------------
Shared artifact loaders, standalone inference helpers, and consistent Plotly
dark-theme styling for the Enterprise Fraud Analytics Streamlit Dashboard.
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yaml

from src.explainability.explain import FraudExplainer
from src.feature_engineering.features import FeatureEngineer
from src.preprocessing.preprocessor import DataPreprocessor

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_yaml_config() -> Dict[str, Any]:
    with open(PROJECT_ROOT / "config" / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@st.cache_data(ttl=300)
def load_json_artifact(rel_path: str) -> Optional[Dict[str, Any]]:
    path = PROJECT_ROOT / rel_path
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(ttl=300)
def load_csv_artifact(rel_path: str, nrows: Optional[int] = None) -> Optional[pd.DataFrame]:
    path = PROJECT_ROOT / rel_path
    if not path.exists():
        return None
    return pd.read_csv(path, nrows=nrows)


@st.cache_resource
def load_inference_bundle() -> Tuple[Optional[Any], Optional[DataPreprocessor], Optional[FraudExplainer], float]:
    """Load trained model, preprocessor, SHAP explainer, and tuned threshold locally."""
    model_path = PROJECT_ROOT / "artifacts" / "models" / "best_model.joblib"
    prep_path = PROJECT_ROOT / "artifacts" / "models" / "preprocessor.joblib"
    metrics_path = PROJECT_ROOT / "artifacts" / "evaluation" / "evaluation_metrics.json"

    model = joblib.load(model_path) if model_path.exists() else None

    prep: Optional[DataPreprocessor] = None
    if prep_path.exists():
        prep = DataPreprocessor(str(PROJECT_ROOT / "config" / "config.yaml"))
        payload = joblib.load(prep_path)
        prep.pipeline = payload["pipeline"]
        prep.feature_names_out_ = payload["feature_names_out"]

    explainer: Optional[FraudExplainer] = None
    if model is not None:
        try:
            explainer = FraudExplainer(str(PROJECT_ROOT / "config" / "config.yaml"))
            explainer.model = model
            explainer.estimator = explainer._unwrap_estimator(model)
            import shap
            explainer.explainer = shap.TreeExplainer(explainer.estimator)
        except Exception:
            explainer = None

    threshold = 0.5
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            threshold = float(json.load(f).get("best_threshold", 0.5))

    return model, prep, explainer, threshold


def score_single_transaction(record: Dict[str, Any]) -> Dict[str, Any]:
    """Run local feature engineering, inference, and SHAP explanation for 1 transaction."""
    model, prep, explainer, threshold = load_inference_bundle()
    if model is None or prep is None:
        raise RuntimeError("Trained model or preprocessor artifacts not found. Run `python run_pipeline.py` first.")

    fe = FeatureEngineer()
    eng = fe.transform_dict(record)
    X_vec = prep.transform_single_record(eng)
    prob = float(model.predict_proba(X_vec)[:, 1][0])
    is_fraud = bool(prob >= threshold)

    shap_result = None
    narrative = []
    if explainer is not None:
        shap_result = explainer.get_local_explanation(X_vec, prep.feature_names_out_)
        narrative = FraudExplainer.generate_human_explanation(
            shap_result["impacts"], prob, threshold, record
        )

    return {
        "probability": prob,
        "is_fraud": is_fraud,
        "threshold": threshold,
        "engineered": eng,
        "shap": shap_result,
        "narrative": narrative,
    }


def score_batch_dataframe(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Run vectorized feature engineering and fraud risk scoring on an uploaded DataFrame."""
    model, prep, _, threshold = load_inference_bundle()
    if model is None or prep is None:
        raise RuntimeError("Trained model or preprocessor artifacts not found.")

    fe = FeatureEngineer()
    eng_df = fe.transform_df(df_raw)
    X_mat = prep.transform(eng_df)
    probs = model.predict_proba(X_mat)[:, 1]
    preds = (probs >= threshold).astype(int)

    out_df = df_raw.copy()
    out_df["fraud_probability"] = np.round(probs, 6)
    out_df["predicted_is_fraud"] = preds
    out_df["risk_tier"] = np.select(
        [
            (probs >= threshold) & (probs >= 0.995),
            probs >= threshold,
            probs >= 0.20,
        ],
        ["Critical", "High", "Medium"],
        default="Low",
    )
    return out_df


def apply_dark_plotly_layout(fig: go.Figure, title: str = "", height: int = 420) -> go.Figure:
    """Apply uniform enterprise dark theme styling to any Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#f1f5f9")),
        paper_bgcolor="rgba(15, 17, 26, 0)",
        plot_bgcolor="rgba(22, 25, 37, 0.85)",
        font=dict(color="#cbd5e1", family="Inter, Segoe UI, sans-serif"),
        height=height,
        margin=dict(l=40, r=25, t=55, b=40),
        xaxis=dict(gridcolor="rgba(148, 163, 184, 0.12)", zerolinecolor="rgba(148, 163, 184, 0.2)"),
        yaxis=dict(gridcolor="rgba(148, 163, 184, 0.12)", zerolinecolor="rgba(148, 163, 184, 0.2)"),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    return fig


def format_currency(val: float) -> str:
    if abs(val) >= 1e12:
        return f"${val / 1e12:,.2f}T"
    if abs(val) >= 1e9:
        return f"${val / 1e9:,.2f}B"
    if abs(val) >= 1e6:
        return f"${val / 1e6:,.2f}M"
    return f"${val:,.2f}"
