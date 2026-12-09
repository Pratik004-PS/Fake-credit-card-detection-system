"""
app.py
------
FraudShield AI - Credit Card Fraud Detection & Analytics
7-Page Interactive Streamlit Dashboard (Dark Navy + Blue/Cyan Theme).

Loads pre-trained Joblib artifacts and real evaluation/EDA summaries without
retraining on startup, and degrades gracefully if data/creditcard.csv or
trained artifacts are not yet present.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st

from eda import (
    collect_data_summary,
    compute_amount_summary_by_class,
    compute_class_feature_comparison,
    compute_hourly_trends,
    compute_iqr_outlier_summary,
)
from utils.helpers import (
    ALL_COLUMNS,
    FEATURE_COLUMNS,
    PCA_FEATURES,
    TARGET_COLUMN,
    dataset_exists,
    explain_single_prediction,
    load_csv_artifact,
    load_dataset,
    load_json_artifact,
    load_model_bundle,
    predict_fraud_probabilities,
    validate_inference_dataframe,
)
from utils.visualizations import (
    plot_amount_by_class,
    plot_amount_distribution,
    plot_batch_prediction_distribution,
    plot_class_imbalance_smote,
    plot_confusion_matrix,
    plot_correlation_heatmap,
    plot_feature_distribution,
    plot_feature_importance,
    plot_fraud_donut,
    plot_fraud_vs_genuine_comparison,
    plot_genuine_vs_fraud_bar,
    plot_iqr_outlier_counts,
    plot_local_explanation,
    plot_model_comparison,
    plot_outlier_boxplots,
    plot_pr_curves,
    plot_risk_gauge,
    plot_roc_curves,
    plot_threshold_analysis,
    plot_time_distribution,
    plot_top_fraud_correlations,
    plot_train_test_split,
)

# ---------------------------------------------------------------------------
# Page Config & Dark Navy CSS Theme
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="FraudShield AI - Credit Card Fraud Detection & Analytics",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .stApp {
        background-color: #0B1120;
        color: #F8FAFC;
    }
    [data-testid="stSidebar"] {
        background-color: #0F172A;
        border-right: 1px solid rgba(56, 189, 248, 0.18);
    }
    .hero-card {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 60%, #0284C7 100%);
        border: 1px solid rgba(0, 212, 255, 0.30);
        border-radius: 14px;
        padding: 1.4rem 1.8rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
    }
    .hero-card h1 {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 700;
        color: #F8FAFC;
    }
    .hero-card p {
        margin: 0.35rem 0 0 0;
        color: #CBD5E1;
        font-size: 0.98rem;
    }
    .kpi-card {
        background: #111C33;
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-radius: 12px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.75rem;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.25);
    }
    .kpi-label {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.48rem;
        font-weight: 700;
        color: #00D4FF;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #CBD5E1;
        margin-top: 0.2rem;
    }
    .insight-box {
        background: rgba(17, 28, 51, 0.9);
        border-left: 4px solid #00D4FF;
        border-radius: 6px;
        padding: 0.75rem 1rem;
        margin-top: 0.25rem;
        margin-bottom: 1.25rem;
        color: #E2E8F0;
        font-size: 0.92rem;
    }
    .alert-fraud {
        background: rgba(244, 63, 94, 0.16);
        border: 1px solid #F43F5E;
        border-radius: 12px;
        padding: 1rem 1.25rem;
        color: #FFE4E6;
    }
    .alert-genuine {
        background: rgba(0, 212, 255, 0.12);
        border: 1px solid #00D4FF;
        border-radius: 12px;
        padding: 1rem 1.25rem;
        color: #E0F2FE;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Loaders (Never retrain on startup)
# ---------------------------------------------------------------------------

@st.cache_resource
def get_model_artifacts():
    return load_model_bundle()


@st.cache_data(ttl=600)
def get_full_dataset() -> Optional[pd.DataFrame]:
    return load_dataset()


@st.cache_data(ttl=600)
def get_sample_dataset() -> Optional[pd.DataFrame]:
    return load_csv_artifact("sample_transactions.csv")


@st.cache_data(ttl=600)
def get_eda_summary() -> Optional[Dict[str, Any]]:
    return load_json_artifact("eda_summary.json")


@st.cache_data(ttl=600)
def get_preprocessing_summary() -> Optional[Dict[str, Any]]:
    return load_json_artifact("preprocessing_summary.json")


@st.cache_data(ttl=600)
def get_comparison_df() -> Optional[pd.DataFrame]:
    return load_csv_artifact("model_comparison.csv")


@st.cache_data(ttl=600)
def get_threshold_df() -> Optional[pd.DataFrame]:
    return load_csv_artifact("threshold_analysis.csv")


@st.cache_data(ttl=600)
def get_feature_importance_df() -> Optional[pd.DataFrame]:
    return load_csv_artifact("feature_importance.csv")


def render_hero(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero-card">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, sub: str = "") -> None:
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_insight(text: str) -> None:
    st.markdown(f'<div class="insight-box">{text}</div>', unsafe_allow_html=True)


def get_active_dataframe() -> tuple[Optional[pd.DataFrame], bool]:
    """
    Return (dataframe, is_full_dataset).
    Uses data/creditcard.csv locally if present, otherwise falls back to
    the real stratified models/sample_transactions.csv for Render deployments.
    """
    full_df = get_full_dataset()
    if full_df is not None:
        return full_df, True
    sample_df = get_sample_dataset()
    if sample_df is not None:
        return sample_df, False
    return None, False


def show_missing_setup_notice(context: str = "analytics") -> None:
    st.warning(
        f"Dataset / trained artifacts required for **{context}** are not available yet.\n\n"
        "1. Place the European Credit Card dataset at `data/creditcard.csv`.\n"
        "2. Run `python train_model.py` once to generate `models/best_model.joblib`, "
        "`models/scaler.joblib`, and real evaluation & EDA artifacts.\n"
        "3. Restart or refresh the Streamlit app."
    )


# ---------------------------------------------------------------------------
# Page 1: Dashboard Overview
# ---------------------------------------------------------------------------

def render_page_overview() -> None:
    render_hero(
        "FraudShield AI — Credit Card Fraud Detection & Analytics",
        "Real-time & batch credit card fraud risk intelligence powered by imbalanced-aware Machine Learning.",
    )

    eda_summary = get_eda_summary()
    _, _, eval_results = get_model_artifacts()
    comp_df = get_comparison_df()
    df_source, is_full = get_active_dataframe()

    if eda_summary is None and df_source is None:
        show_missing_setup_notice("Dashboard Overview")
        return

    # Derive real KPI stats from eda_summary (full dataset) or live df_source
    if eda_summary is not None:
        col_stats = eda_summary["collection"]
        hourly_trends = eda_summary["hourly_trends"]
        class_comp = eda_summary["class_comparison"]
    else:
        col_stats = collect_data_summary(df_source)
        hourly_trends = compute_hourly_trends(df_source)
        class_comp = compute_class_feature_comparison(df_source)

    best_recall_str = "N/A"
    best_model_label = "Not Trained"
    if eval_results is not None:
        best_model_label = eval_results["best_model"]
        best_metrics = eval_results["models"][best_model_label]["metrics"]
        best_recall_str = f"{best_metrics['recall'] * 100:.2f}%"

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        render_kpi_card("Total Transactions", f"{col_stats['n_rows']:,}", "European Card Dataset")
    with k2:
        render_kpi_card("Genuine Transactions", f"{col_stats['genuine_count']:,}", "Class 0")
    with k3:
        render_kpi_card("Fraudulent Transactions", f"{col_stats['fraud_count']:,}", "Class 1")
    with k4:
        render_kpi_card("Fraud Percentage", f"{col_stats['fraud_percentage']:.4f}%", "Highly Imbalanced")
    with k5:
        render_kpi_card("Avg Transaction Amount", f"${col_stats['avg_amount']:,.2f}", f"Median: ${col_stats['median_amount']:,.2f}")
    with k6:
        render_kpi_card("Model Recall", best_recall_str, f"Model: {best_model_label}")

    if not is_full and eda_summary is not None:
        st.caption(
            "KPIs and time/profile summaries reflect the full dataset computed during training; "
            "distribution plots below use the saved stratified dataset sample."
        )

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            plot_fraud_donut(col_stats["genuine_count"], col_stats["fraud_count"]),
            use_container_width=True,
        )
    with c2:
        if df_source is not None:
            st.plotly_chart(plot_amount_distribution(df_source), use_container_width=True)
        else:
            st.info("Sample transactions unavailable for amount histogram.")

    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(plot_time_distribution(hourly_trends), use_container_width=True)
    with c4:
        if comp_df is not None:
            st.plotly_chart(plot_model_comparison(comp_df), use_container_width=True)
        else:
            st.info("Run `python train_model.py` to populate model comparison metrics.")

    st.plotly_chart(plot_fraud_vs_genuine_comparison(class_comp), use_container_width=True)


# ---------------------------------------------------------------------------
# Page 2: Exploratory Data Analysis
# ---------------------------------------------------------------------------

def render_page_eda() -> None:
    render_hero(
        "Exploratory Data Analysis (EDA)",
        "Data Collection audit, interactive filtering, statistical summaries, and 10 diagnostic visualizations.",
    )

    eda_summary = get_eda_summary()
    df_source, is_full = get_active_dataframe()

    if eda_summary is None and df_source is None:
        show_missing_setup_notice("Exploratory Data Analysis")
        return

    col_stats = eda_summary["collection"] if eda_summary is not None else collect_data_summary(df_source)

    # --- A. Data Collection ---
    st.subheader("A. Data Collection Audit")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Rows", f"{col_stats['n_rows']:,}")
    with c2:
        render_kpi_card("Columns", f"{col_stats['n_cols']}")
    with c3:
        render_kpi_card("Missing Values", f"{col_stats['total_missing']:,}")
    with c4:
        render_kpi_card("Duplicate Records", f"{col_stats['duplicate_rows']:,}")

    tab_head, tab_tail, tab_schema, tab_stats = st.tabs(
        ["First 5 Rows", "Last 5 Rows", "Column Info & Missing", "Statistical Summary"]
    )
    with tab_head:
        st.dataframe(pd.DataFrame(col_stats["head_5"]), use_container_width=True)
    with tab_tail:
        st.dataframe(pd.DataFrame(col_stats["tail_5"]), use_container_width=True)
    with tab_schema:
        schema_df = pd.DataFrame(
            {
                "Column": col_stats["columns"],
                "Data Type": [col_stats["dtypes"][c] for c in col_stats["columns"]],
                "Missing Values": [col_stats["missing_values"][c] for c in col_stats["columns"]],
            }
        )
        st.dataframe(schema_df, use_container_width=True, hide_index=True)
    with tab_stats:
        st.dataframe(pd.DataFrame(col_stats["descriptive_stats"]).T, use_container_width=True)

    # --- Interactive Filters ---
    st.subheader("B. Interactive Visualization Controls")
    if df_source is not None:
        f1, f2, f3 = st.columns(3)
        with f1:
            class_filter = st.selectbox(
                "Filter Class", ["All Transactions", "Genuine Only (0)", "Fraudulent Only (1)"]
            )
        with f2:
            max_amt = float(df_source["Amount"].max())
            amt_range = st.slider(
                "Transaction Amount Range ($)",
                min_value=0.0,
                max_value=max(max_amt, 1.0),
                value=(0.0, min(max_amt, 5000.0)),
            )
        with f3:
            selected_feature = st.selectbox("Feature for Distribution Analysis", FEATURE_COLUMNS, index=14)

        filtered_df = df_source[
            (df_source["Amount"] >= amt_range[0]) & (df_source["Amount"] <= amt_range[1])
        ].copy()
        if class_filter == "Genuine Only (0)":
            filtered_df = filtered_df[filtered_df[TARGET_COLUMN] == 0]
        elif class_filter == "Fraudulent Only (1)":
            filtered_df = filtered_df[filtered_df[TARGET_COLUMN] == 1]

        st.caption(
            f"Showing {len(filtered_df):,} rows from "
            f"{'full dataset' if is_full else 'stratified dataset sample'} after filters."
        )
    else:
        filtered_df = None
        selected_feature = "V14"

    # --- 10 EDA Visualizations with insights ---
    st.subheader("C. Detailed EDA Visualizations & Findings")

    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(
            plot_genuine_vs_fraud_bar(col_stats["genuine_count"], col_stats["fraud_count"]),
            use_container_width=True,
        )
        render_insight(
            f"<b>Insight:</b> Out of <b>{col_stats['n_rows']:,}</b> transactions, only "
            f"<b>{col_stats['fraud_count']:,}</b> are fraudulent versus <b>{col_stats['genuine_count']:,}</b> genuine. "
            "A log scale is required to visualize both classes together."
        )
    with col_b:
        st.plotly_chart(
            plot_fraud_donut(col_stats["genuine_count"], col_stats["fraud_count"]),
            use_container_width=True,
        )
        render_insight(
            f"<b>Insight:</b> Fraud represents just <b>{col_stats['fraud_percentage']:.4f}%</b> of total volume. "
            "A naive classifier predicting all transactions as Genuine would achieve >99.8% accuracy while catching 0% of fraud."
        )

    if filtered_df is not None and len(filtered_df) > 0:
        col_c, col_d = st.columns(2)
        with col_c:
            st.plotly_chart(plot_amount_distribution(filtered_df), use_container_width=True)
            render_insight(
                "<b>Insight:</b> Transaction amounts are heavily right-skewed: most transactions cluster at small ticket sizes, "
                "with a long tail of high-value purchases requiring log transformation or robust scaling."
            )
        with col_d:
            if filtered_df[TARGET_COLUMN].nunique() > 1:
                st.plotly_chart(plot_amount_by_class(filtered_df), use_container_width=True)
            else:
                st.plotly_chart(plot_amount_by_class(df_source), use_container_width=True)
            amt_cls = (
                eda_summary["amount_by_class"]
                if eda_summary is not None
                else compute_amount_summary_by_class(df_source)
            )
            render_insight(
                f"<b>Insight:</b> Genuine median amount is <b>${amt_cls['Genuine']['median']:.2f}</b> "
                f"(mean ${amt_cls['Genuine']['mean']:.2f}) vs. Fraudulent median <b>${amt_cls['Fraudulent']['median']:.2f}</b> "
                f"(mean ${amt_cls['Fraudulent']['mean']:.2f}). Fraudulent transactions have distinct dispersion."
            )

    hourly_trends = eda_summary["hourly_trends"] if eda_summary else compute_hourly_trends(df_source)
    st.plotly_chart(plot_time_distribution(hourly_trends), use_container_width=True)
    peak_hr = max(hourly_trends, key=lambda r: r["fraud_rate_pct"])
    render_insight(
        f"<b>Insight:</b> Transaction volume follows clear day/night cycles across the 48-hour window. "
        f"The highest hourly fraud rate occurs at hour <b>{int(peak_hr['hour'])}</b> "
        f"(<b>{peak_hr['fraud_rate_pct']:.3f}%</b>), typically when legitimate daytime volume dips."
    )

    if eda_summary is not None:
        corr_matrix = eda_summary["correlation_matrix"]
        target_corrs = eda_summary["target_correlations"]
        class_comp = eda_summary["class_comparison"]
    else:
        corr_df = df_source[ALL_COLUMNS].corr(numeric_only=True).round(4)
        corr_matrix = {"columns": list(corr_df.columns), "values": corr_df.to_numpy().tolist()}
        t_corr = corr_df[TARGET_COLUMN].drop(TARGET_COLUMN).sort_values(key=lambda s: s.abs(), ascending=False)
        target_corrs = [{"feature": k, "correlation": float(v)} for k, v in t_corr.items()]
        class_comp = compute_class_feature_comparison(df_source)

    st.plotly_chart(plot_correlation_heatmap(corr_matrix), use_container_width=True)
    render_insight(
        "<b>Insight:</b> PCA components V1–V28 are mutually orthogonal (near-zero pairwise correlation), "
        "whereas several individual components (such as V17, V14, V12, V10, V11, V4) exhibit clear linear correlation with Class."
    )

    col_e, col_f = st.columns(2)
    with col_e:
        if df_source is not None:
            st.plotly_chart(plot_feature_distribution(df_source, selected_feature), use_container_width=True)
            render_insight(
                f"<b>Insight:</b> Comparing normalized densities for <b>{selected_feature}</b> reveals whether "
                "fraudulent transactions occupy shifted or tail regions relative to genuine activity."
            )
    with col_f:
        st.plotly_chart(plot_top_fraud_correlations(target_corrs, top_n=15), use_container_width=True)
        top_corr = target_corrs[0]
        render_insight(
            f"<b>Insight:</b> The strongest linear correlation with Fraud is <b>{top_corr['feature']}</b> "
            f"(r = <b>{top_corr['correlation']:+.4f}</b>). Both negative and positive shifts in anonymized PCA axes signal anomalous behavior."
        )

    if df_source is not None:
        outlier_feats = st.multiselect(
            "Select features for Outlier Boxplots",
            FEATURE_COLUMNS,
            default=["Amount", "V4", "V10", "V12", "V14", "V17"],
        )
        if outlier_feats:
            st.plotly_chart(plot_outlier_boxplots(df_source, outlier_feats), use_container_width=True)
            render_insight(
                "<b>Insight:</b> Standardized boxplots confirm heavy-tailed outliers across Amount and key PCA components. "
                "In fraud analytics, these extremes are informative anomaly signals rather than noise to discard."
            )

    st.plotly_chart(plot_fraud_vs_genuine_comparison(class_comp), use_container_width=True)
    render_insight(
        "<b>Insight:</b> Mean feature profiles diverge sharply between Genuine (near 0) and Fraudulent transactions "
        "across top PCA components, confirming strong non-random separability for machine learning classifiers."
    )


# ---------------------------------------------------------------------------
# Page 3: Data Preprocessing
# ---------------------------------------------------------------------------

def render_page_preprocessing() -> None:
    render_hero(
        "Data Preprocessing & Leakage Prevention",
        "Systematic data cleaning, IQR outlier auditing, train-only scaling, stratified splitting, and SMOTE.",
    )

    prep_summary = get_preprocessing_summary()
    if prep_summary is None:
        show_missing_setup_notice("Data Preprocessing")
        return

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Raw Rows", f"{prep_summary['raw_rows']:,}")
    with c2:
        render_kpi_card("Missing Values", f"{prep_summary['total_missing']:,}", "Median-imputed on train if >0")
    with c3:
        render_kpi_card("Duplicates Removed", f"{prep_summary['duplicate_rows_removed']:,}", "Removed before split")
    with c4:
        render_kpi_card(
            "Imbalance Ratio",
            f"{prep_summary['smote_distribution']['imbalance_ratio_before']}:1",
            "Train Genuine : Fraud",
        )

    rationale = prep_summary["rationale"]

    st.subheader("1. Missing Value & Duplicate Record Analysis")
    col1, col2 = st.columns(2)
    with col1:
        miss_df = pd.DataFrame(
            list(prep_summary["missing_by_column"].items()),
            columns=["Column", "Missing Count"],
        )
        st.dataframe(miss_df, use_container_width=True, height=260, hide_index=True)
        render_insight(f"<b>Why required:</b> {rationale['missing_values']}")
    with col2:
        dedup_df = pd.DataFrame(
            [
                {"Stage": "Raw Dataset", "Rows": prep_summary["raw_rows"]},
                {"Stage": "Duplicate Rows Removed", "Rows": prep_summary["duplicate_rows_removed"]},
                {"Stage": "Clean Deduplicated Rows", "Rows": prep_summary["rows_after_dedup"]},
            ]
        )
        st.dataframe(dedup_df, use_container_width=True, height=260, hide_index=True)
        render_insight(f"<b>Why required:</b> {rationale['duplicates']}")

    st.subheader("2. Outlier Analysis Using IQR (1.5 x Interquartile Range)")
    iqr_rows = prep_summary["iqr_audit"]
    st.plotly_chart(plot_iqr_outlier_counts(iqr_rows), use_container_width=True)
    st.dataframe(pd.DataFrame(iqr_rows), use_container_width=True, hide_index=True)
    render_insight(f"<b>Why required:</b> {rationale['outliers']}")

    st.subheader("3. Feature Scaling (Train-Only StandardScaler)")
    s_before = pd.DataFrame(prep_summary["scaling_before"]).T.reset_index().rename(columns={"index": "Feature"})
    s_after = pd.DataFrame(prep_summary["scaling_after"]).T.reset_index().rename(columns={"index": "Feature"})
    sc1, sc2 = st.columns(2)
    with sc1:
        st.markdown("**Before Scaling (Training Split)**")
        st.dataframe(s_before, use_container_width=True, hide_index=True)
    with sc2:
        st.markdown("**After StandardScaler (Mean ~ 0, Std ~ 1)**")
        st.dataframe(s_after, use_container_width=True, hide_index=True)
    render_insight(f"<b>Why required:</b> {rationale['feature_scaling']}")

    st.subheader("4. Stratified Train/Test Split & Class Imbalance (SMOTE on Training Only)")
    sp1, sp2 = st.columns(2)
    with sp1:
        st.plotly_chart(plot_train_test_split(prep_summary["split_distribution"]), use_container_width=True)
        render_insight(f"<b>Why required:</b> {rationale['stratified_split']}")
    with sp2:
        st.plotly_chart(plot_class_imbalance_smote(prep_summary["smote_distribution"]), use_container_width=True)
        render_insight(f"<b>Why required:</b> {rationale['class_imbalance_smote']}")


# ---------------------------------------------------------------------------
# Page 4: Model Training & Evaluation
# ---------------------------------------------------------------------------

def render_page_evaluation() -> None:
    render_hero(
        "Model Training & Evaluation",
        "Benchmarking 6 ML classifiers with Stratified Cross-Validation, PR/ROC curves, and threshold tuning.",
    )

    _, _, eval_results = get_model_artifacts()
    comp_df = get_comparison_df()
    thresh_df = get_threshold_df()
    imp_df = get_feature_importance_df()

    if eval_results is None or comp_df is None:
        show_missing_setup_notice("Model Training & Evaluation")
        return

    best_name = eval_results["best_model"]
    best_m = eval_results["models"][best_name]["metrics"]

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Selected Model", best_name)
    with c2:
        render_kpi_card("Test PR-AUC", f"{best_m['pr_auc']:.4f}", "Primary Metric")
    with c3:
        render_kpi_card("Test ROC-AUC", f"{best_m['roc_auc']:.4f}")
    with c4:
        render_kpi_card("Fraud Precision", f"{best_m['precision']:.4f}")
    with c5:
        render_kpi_card("Fraud Recall", f"{best_m['recall']:.4f}", f"F1: {best_m['f1_score']:.4f}")

    st.info(f"**Model Selection Rationale:** {eval_results['selection_criterion']}")

    st.subheader("1. Multi-Model Performance Comparison")
    st.plotly_chart(plot_model_comparison(comp_df), use_container_width=True)
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.subheader("2. ROC Curves & Precision-Recall Curves")
    r1, r2 = st.columns(2)
    with r1:
        st.plotly_chart(plot_roc_curves(eval_results["models"]), use_container_width=True)
    with r2:
        st.plotly_chart(plot_pr_curves(eval_results["models"]), use_container_width=True)

    st.subheader("3. Confusion Matrix & Classification Report by Model")
    model_names = list(eval_results["models"].keys())
    default_idx = model_names.index(best_name) if best_name in model_names else 0
    chosen_model = st.selectbox("Inspect Model Details", model_names, index=default_idx)
    chosen_eval = eval_results["models"][chosen_model]

    cm_col, rep_col = st.columns(2)
    with cm_col:
        st.plotly_chart(
            plot_confusion_matrix(chosen_eval["confusion_matrix"], chosen_model),
            use_container_width=True,
        )
    with rep_col:
        st.markdown(f"**Classification Report — {chosen_model}**")
        rep_df = pd.DataFrame(chosen_eval["classification_report"]).T.round(4)
        st.dataframe(rep_df, use_container_width=True)

    st.subheader("4. Decision Threshold Comparison Analysis")
    if thresh_df is not None:
        model_sweep = thresh_df[thresh_df["model"] == chosen_model].copy()
        rec_thr = float(eval_results.get("recommended_threshold", 0.50))
        sel_thr = st.slider(
            f"Evaluate Probability Threshold for {chosen_model}",
            min_value=0.05,
            max_value=0.95,
            value=rec_thr if chosen_model == best_name else 0.50,
            step=0.05,
        )
        st.plotly_chart(plot_threshold_analysis(model_sweep, sel_thr), use_container_width=True)
        nearest_row = model_sweep.iloc[(model_sweep["threshold"] - sel_thr).abs().argsort()[:1]]
        st.dataframe(nearest_row, use_container_width=True, hide_index=True)

    st.subheader("5. Global Feature Importance & SHAP")
    if imp_df is not None:
        available_cols = [c for c in ["importance", "permutation_importance", "mean_abs_shap"] if c in imp_df.columns and imp_df[c].sum() > 0]
        metric_choice = st.selectbox("Importance Metric", available_cols) if available_cols else "importance"
        st.plotly_chart(plot_feature_importance(imp_df, top_n=15, metric_col=metric_choice), use_container_width=True)
        st.caption(
            "Note: V1–V28 are anonymized Principal Component Analysis (PCA) transformations of original transaction "
            "attributes and do not correspond to named customer demographics."
        )


# ---------------------------------------------------------------------------
# Page 5: Fraud Prediction
# ---------------------------------------------------------------------------

def render_page_fraud_prediction() -> None:
    render_hero(
        "Real-Time Fraud Prediction & Explainability",
        "Score individual credit card transactions using the trained model and inspect local feature attributions.",
    )

    model, scaler, eval_results = get_model_artifacts()
    if model is None or scaler is None:
        show_missing_setup_notice("Fraud Prediction")
        return

    sample_df = get_sample_dataset()
    if sample_df is None:
        full_df = get_full_dataset()
        if full_df is not None:
            sample_df = full_df.head(500)

    default_thr = float((eval_results or {}).get("recommended_threshold", 0.50))
    best_name = (eval_results or {}).get("best_model", type(model).__name__)

    st.caption(f"Active Model: **{best_name}** | Recommended Threshold: **{default_thr:.2f}**")
    threshold = st.slider("Decision Threshold", 0.05, 0.95, default_thr, 0.05)

    input_mode = st.radio(
        "Input Mode",
        ["Select Sample Transaction from Dataset", "Enter Feature Values Manually"],
        horizontal=True,
    )

    tx_df: Optional[pd.DataFrame] = None
    actual_label: Optional[int] = None

    if input_mode == "Select Sample Transaction from Dataset":
        if sample_df is None or len(sample_df) == 0:
            st.warning("No sample transactions found. Switch to manual entry or run `python train_model.py`.")
        else:
            cls_choice = st.selectbox("Filter Sample Class", ["All", "Fraudulent (Class 1)", "Genuine (Class 0)"])
            pool = sample_df.copy()
            if cls_choice == "Fraudulent (Class 1)":
                pool = pool[pool[TARGET_COLUMN] == 1]
            elif cls_choice == "Genuine (Class 0)":
                pool = pool[pool[TARGET_COLUMN] == 0]
            pool = pool.reset_index(drop=True)

            selected_idx = st.selectbox(
                "Choose Transaction Row",
                options=list(range(len(pool))),
                format_func=lambda i: (
                    f"Row #{i} | Amount: ${pool.loc[i, 'Amount']:.2f} | "
                    f"Time: {pool.loc[i, 'Time']:.0f}s | "
                    f"True Label: {'Fraud (1)' if int(pool.loc[i, TARGET_COLUMN]) == 1 else 'Genuine (0)'}"
                ),
            )
            row = pool.iloc[[selected_idx]]
            actual_label = int(row[TARGET_COLUMN].iloc[0])
            tx_df = row[FEATURE_COLUMNS].copy()
            with st.expander("View Selected Transaction Features"):
                st.dataframe(tx_df, use_container_width=True, hide_index=True)
    else:
        st.markdown("Enter values for `Time`, `Amount`, and PCA components `V1`–`V28`:")
        values: Dict[str, float] = {}
        c_top1, c_top2 = st.columns(2)
        with c_top1:
            values["Time"] = st.number_input("Time (seconds elapsed)", value=45000.0, step=100.0)
        with c_top2:
            values["Amount"] = st.number_input("Transaction Amount ($)", min_value=0.0, value=125.0, step=5.0)

        with st.expander("PCA Components V1 – V28", expanded=True):
            cols = st.columns(4)
            for idx, feat in enumerate(PCA_FEATURES):
                with cols[idx % 4]:
                    values[feat] = st.number_input(feat, value=0.0, step=0.1, format="%.4f")
        tx_df = pd.DataFrame([values])[FEATURE_COLUMNS]

    if tx_df is not None and st.button("Predict Fraud Risk", type="primary"):
        prob = float(predict_fraud_probabilities(model, scaler, tx_df)[0])
        pred_fraud = prob >= threshold

        res_col, gauge_col = st.columns([1.2, 1.0])
        with res_col:
            if pred_fraud:
                st.markdown(
                    f"""
                    <div class="alert-fraud">
                        <h3 style="margin:0;">🚨 FRAUDULENT TRANSACTION DETECTED</h3>
                        <p style="margin:0.4rem 0 0 0;">
                            Predicted Probability: <b>{prob * 100:.2f}%</b> (Threshold: {threshold * 100:.0f}%)
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="alert-genuine">
                        <h3 style="margin:0;">✅ GENUINE TRANSACTION</h3>
                        <p style="margin:0.4rem 0 0 0;">
                            Predicted Fraud Risk: <b>{prob * 100:.2f}%</b> (Below threshold {threshold * 100:.0f}%)
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            if actual_label is not None:
                st.info(f"Ground-Truth Dataset Label: **{'Fraudulent (1)' if actual_label == 1 else 'Genuine (0)'}**")

            st.metric("Transaction Amount", f"${float(tx_df['Amount'].iloc[0]):,.2f}")
            st.metric("Elapsed Time", f"{float(tx_df['Time'].iloc[0]):,.0f} s")

        with gauge_col:
            st.plotly_chart(plot_risk_gauge(prob, threshold), use_container_width=True)

        st.subheader("Individual Prediction Explanation")
        bg_df = sample_df[FEATURE_COLUMNS].head(200) if sample_df is not None else None
        contrib_df, method_label = explain_single_prediction(model, scaler, tx_df, bg_df)
        st.plotly_chart(plot_local_explanation(contrib_df, top_n=12, method_label=method_label), use_container_width=True)
        st.caption(
            "Technical Note: V1–V28 are anonymized PCA components produced for confidentiality. "
            "Positive bars pushed the model toward predicting Fraud; negative bars pushed toward Genuine."
        )
        with st.expander("Detailed Feature Attribution Table"):
            st.dataframe(contrib_df.head(15), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Page 6: Batch Prediction
# ---------------------------------------------------------------------------

def render_page_batch() -> None:
    render_hero(
        "Batch Fraud Prediction",
        "Upload a CSV file of credit card transactions for schema validation, scoring, and CSV export.",
    )

    model, scaler, eval_results = get_model_artifacts()
    if model is None or scaler is None:
        show_missing_setup_notice("Batch Prediction")
        return

    default_thr = float((eval_results or {}).get("recommended_threshold", 0.50))
    threshold = st.slider("Batch Classification Threshold", 0.05, 0.95, default_thr, 0.05)

    sample_df = get_sample_dataset()
    if sample_df is not None:
        template_csv = sample_df[FEATURE_COLUMNS].head(50).to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Sample Batch Input CSV (50 Real Transactions)",
            data=template_csv,
            file_name="sample_batch_transactions.csv",
            mime="text/csv",
        )

    uploaded = st.file_uploader("Upload Transaction CSV (Requires Time, V1–V28, Amount)", type=["csv"])
    if uploaded is None:
        st.info("Upload a CSV file above to run batch fraud scoring.")
        return

    try:
        raw_upload = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Unable to read CSV file: {exc}")
        return

    if len(raw_upload) == 0:
        st.warning("Uploaded CSV contains 0 rows.")
        return

    valid_df, invalid_df, warnings = validate_inference_dataframe(raw_upload)
    for msg in warnings:
        st.warning(msg)

    if len(valid_df) == 0:
        st.error("No valid rows available for prediction after schema and numeric validation.")
        return

    probs = predict_fraud_probabilities(model, scaler, valid_df)
    preds = (probs >= threshold).astype(int)

    out_df = valid_df.copy()
    out_df["Fraud_Probability"] = np.round(probs, 6)
    out_df["Predicted_Class"] = preds
    out_df["Prediction_Label"] = np.where(preds == 1, "Fraudulent", "Genuine")

    total_proc = int(len(out_df))
    fraud_cnt = int((preds == 1).sum())
    genuine_cnt = total_proc - fraud_cnt
    fraud_pct = (fraud_cnt / total_proc) * 100.0 if total_proc > 0 else 0.0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Transactions Processed", f"{total_proc:,}")
    with k2:
        render_kpi_card("Genuine Predicted", f"{genuine_cnt:,}")
    with k3:
        render_kpi_card("Fraudulent Predicted", f"{fraud_cnt:,}")
    with k4:
        render_kpi_card("Predicted Fraud %", f"{fraud_pct:.2f}%")

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(plot_fraud_donut(genuine_cnt, fraud_cnt), use_container_width=True)
    with c2:
        st.plotly_chart(plot_batch_prediction_distribution(probs, threshold), use_container_width=True)

    st.subheader("Prediction Results Preview (Sorted by Highest Fraud Risk)")
    st.dataframe(out_df.sort_values("Fraud_Probability", ascending=False).head(100), use_container_width=True)

    if len(invalid_df) > 0:
        with st.expander(f"View {len(invalid_df)} Excluded Invalid Record(s)"):
            st.dataframe(invalid_df, use_container_width=True)

    csv_bytes = out_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Prediction Results CSV",
        data=csv_bytes,
        file_name="fraudshield_batch_predictions.csv",
        mime="text/csv",
        type="primary",
    )


# ---------------------------------------------------------------------------
# Page 7: Insights & Conclusion
# ---------------------------------------------------------------------------

def render_page_insights() -> None:
    render_hero(
        "Insights, Business Recommendations & Conclusion",
        "Synthesizing EDA discoveries, model performance, limitations, and production roadmap.",
    )

    eda_summary = get_eda_summary()
    _, _, eval_results = get_model_artifacts()
    imp_df = get_feature_importance_df()

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("1. Key Findings from EDA")
        if eda_summary is not None:
            c = eda_summary["collection"]
            top_corrs = eda_summary["target_correlations"][:5]
            top_feats_str = ", ".join(f"{x['feature']} ({x['correlation']:+.3f})" for x in top_corrs)
            amt_c = eda_summary["amount_by_class"]
            st.markdown(
                f"""
- **Extreme Class Imbalance:** Only **{c['fraud_count']:,}** of **{c['n_rows']:,}** transactions (**{c['fraud_percentage']:.4f}%**) are fraudulent.
- **Duplicate & Missing Audit:** **{c['total_missing']:,}** missing values and **{c['duplicate_rows']:,}** duplicate rows detected and handled before splitting.
- **Amount Skew:** Genuine median amount is **\${amt_c['Genuine']['median']:.2f}** vs. Fraudulent median **\${amt_c['Fraudulent']['median']:.2f}**, with extreme upper tails in both classes.
- **Strongest Linear Signals:** Top features correlated with fraud are **{top_feats_str}**.
                """
            )
        else:
            st.info("Run `python eda.py` or `python train_model.py` to populate dataset-specific EDA findings.")

        st.subheader("2. Most Influential Model Features")
        if imp_df is not None:
            top5 = imp_df.head(5)
            for _, r in top5.iterrows():
                st.markdown(f"- **{r['feature']}** — Importance Share: `{r['importance']:.4f}`")
            st.caption(
                "V1–V28 represent anonymized PCA projections rather than raw customer attributes."
            )
        else:
            st.info("Feature importance will appear after training completes.")

    with col2:
        st.subheader("3. Best-Performing Model")
        if eval_results is not None:
            b = eval_results["best_model"]
            bm = eval_results["models"][b]["metrics"]
            st.success(
                f"**{b}** achieved Held-Out **PR-AUC = {bm['pr_auc']:.4f}**, "
                f"**ROC-AUC = {bm['roc_auc']:.4f}**, **Precision = {bm['precision']:.4f}**, "
                f"**Recall = {bm['recall']:.4f}**, and **F1-Score = {bm['f1_score']:.4f}**."
            )
        else:
            st.info("Train models via `python train_model.py` to inspect best-model metrics.")

        st.subheader("4. Model Limitations")
        st.markdown(
            """
- **PCA Opacity:** Anonymized V1–V28 features restrict semantic rule authoring for compliance teams.
- **Concept & Temporal Drift:** The dataset covers a 48-hour window; real fraud tactics evolve continuously.
- **Precision-Recall Trade-Off:** Lowering the decision threshold increases fraud recall at the cost of more manual false-positive alerts.
            """
        )

    st.markdown("---")
    b1, b2 = st.columns(2)
    with b1:
        st.subheader("5. Business Recommendations")
        st.markdown(
            """
- **Risk-Tiered Authentication:** Route borderline risk scores (e.g., 0.30–threshold) to 2FA/OTP verification rather than hard declines to protect genuine customer experience.
- **Cost-Sensitive Thresholding:** Tune the decision threshold using expected chargeback loss vs. manual review cost rather than default `0.50`.
- **Use PR-AUC & Recall KPIs:** Monitor Average Precision and Fraud Recall in operations instead of misleading Accuracy.
            """
        )
    with b2:
        st.subheader("6. Future Improvements")
        st.markdown(
            """
- **Temporal & Velocity Features:** Incorporate cardholder rolling spend velocity and merchant risk history when raw non-PCA fields are available.
- **Probability Calibration & Drift Monitoring:** Track Population Stability Index (PSI) and periodic recalibration on fresh labeled chargebacks.
- **Threshold Optimization by Segment:** Apply separate thresholds for high-ticket vs. micro-transactions.
            """
        )


# ---------------------------------------------------------------------------
# Sidebar Navigation & App Router
# ---------------------------------------------------------------------------

PAGES = {
    "1. Dashboard Overview": render_page_overview,
    "2. Exploratory Data Analysis": render_page_eda,
    "3. Data Preprocessing": render_page_preprocessing,
    "4. Model Training & Evaluation": render_page_evaluation,
    "5. Fraud Prediction": render_page_fraud_prediction,
    "6. Batch Prediction": render_page_batch,
    "7. Insights & Conclusion": render_page_insights,
}

with st.sidebar:
    st.markdown(
        "<h2 style='margin-bottom:0; color:#00D4FF;'>🛡️ FraudShield AI</h2>"
        "<p style='margin-top:0.2rem; color:#94A3B8; font-size:0.84rem;'>Credit Card Fraud Detection & Analytics</p>",
        unsafe_allow_html=True,
    )
    st.markdown("---")
    selected_page = st.radio("Navigation", list(PAGES.keys()))
    st.markdown("---")

    model_obj, scaler_obj, eval_obj = get_model_artifacts()
    st.markdown("### System Status")
    if model_obj is not None and scaler_obj is not None:
        active_name = (eval_obj or {}).get("best_model", type(model_obj).__name__)
        rec_thr = float((eval_obj or {}).get("recommended_threshold", 0.50))
        st.success(f"Model Loaded: **{active_name}**\n\nDefault Threshold: `{rec_thr:.2f}`")
    else:
        st.warning("Model artifacts not found.\nRun `python train_model.py`.")

    if dataset_exists():
        st.caption("Dataset: `data/creditcard.csv` detected locally.")
    elif get_sample_dataset() is not None:
        st.caption("Dataset Mode: Saved summary + sample artifacts.")
    else:
        st.caption("Dataset: Missing `data/creditcard.csv`.")

PAGES[selected_page]()
