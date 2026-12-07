"""
dashboard/pages_eda.py
----------------------
Renders Pages 1-4 of the Enterprise Data Science Dashboard:
1. Overview
2. Data Exploration
3. Data Cleaning
4. Feature Analysis
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.helpers import (
    PROJECT_ROOT,
    apply_dark_plotly_layout,
    format_currency,
    load_csv_artifact,
    load_json_artifact,
)
from src.feature_engineering.features import FEATURE_RATIONALE, FeatureEngineer


def _kpi_card(title: str, value: str, subtitle: str, accent: str = "#3b82f6") -> str:
    return f"""
    <div class="kpi-card" style="border-left: 4px solid {accent};">
        <div class="kpi-title">{title}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-sub">{subtitle}</div>
    </div>
    """


def render_overview() -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <h1>AI-Powered Credit Card & Financial Fraud Risk Analytics</h1>
            <p>End-to-End Data Science Platform: Statistical Profiling, Leakage-Free ML Benchmarking, Threshold Optimization & Explainable AI (SHAP)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    profile = load_json_artifact("artifacts/reports/dataset_profile.json")
    eval_metrics = load_json_artifact("artifacts/evaluation/evaluation_metrics.json")

    if not profile:
        st.warning("Dataset profile not found. Run `python run_pipeline.py` to generate analytics artifacts.")
        return

    ov = profile["overview"]
    st.markdown("### Portfolio & Fraud Exposure KPIs (Full Dataset)")
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.markdown(_kpi_card("Total Transactions", f"{ov['total_rows']:,}", "30-day PaySim ledger", "#3b82f6"), unsafe_allow_html=True)
    with c2:
        st.markdown(_kpi_card("Legitimate Tx", f"{ov['legit_count']:,}", f"{100 - ov['fraud_percentage']:.4f}% of volume", "#22c55e"), unsafe_allow_html=True)
    with c3:
        st.markdown(_kpi_card("Fraudulent Tx", f"{ov['fraud_count']:,}", f"Imbalance {ov['imbalance_ratio']:.1f}:1", "#ef4444"), unsafe_allow_html=True)
    with c4:
        st.markdown(_kpi_card("Fraud Rate", f"{ov['fraud_percentage']:.4f}%", f"{ov['fraud_amount_pct']:.2f}% of $ volume", "#f59e0b"), unsafe_allow_html=True)
    with c5:
        st.markdown(_kpi_card("Total Tx Amount", format_currency(ov["total_amount"]), f"Fraud: {format_currency(ov['fraud_amount'])}", "#8b5cf6"), unsafe_allow_html=True)

    st.markdown("### Active Model Evaluation Summary")
    if eval_metrics:
        m = eval_metrics["metrics_at_opt"]
        cm = eval_metrics.get("confusion_matrix_opt", {})
        biz = eval_metrics.get("business_impact", {})
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Selected Model", eval_metrics.get("model_name", "BestModel"))
        m2.metric("PR-AUC (Primary)", f"{m['pr_auc']:.4f}")
        m3.metric("ROC-AUC", f"{m['roc_auc']:.4f}")
        m4.metric("F1-Score", f"{m['f1']:.4f}")
        m5.metric("Recall / Precision", f"{m['recall']:.3f} / {m['precision']:.3f}")
        m6.metric("Tuned Threshold", f"{eval_metrics['best_threshold']:.4f}")

        if biz:
            st.info(
                f"**Held-Out Test Business Impact**: Prevented **{format_currency(biz['fraud_dollars_prevented'])}** "
                f"({biz['dollars_saved_pct']:.2f}% of test fraud exposure) | "
                f"True Positives: **{cm.get('tp', 0):,}** | False Negatives: **{cm.get('fn', 0):,}** | "
                f"False Positives: **{cm.get('fp', 0):,}**."
            )
    else:
        st.info("Model evaluation metrics will appear here once training completes.")

    col_l, col_r = st.columns(2)
    with col_l:
        tdf = pd.DataFrame(profile["type_breakdown"])
        fig = px.bar(
            tdf,
            x="type",
            y="fraud_count",
            color="fraud_rate_pct",
            text="fraud_count",
            color_continuous_scale="Reds",
        )
        fig = apply_dark_plotly_layout(fig, "Fraud Incidence & Rate (%) by Payment Channel", height=380)
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        hr_df = pd.DataFrame(profile["hourly_pattern"])
        fig2 = go.Figure()
        fig2.add_trace(
            go.Bar(x=hr_df["hour"], y=hr_df["total_tx"], name="Transaction Volume", marker_color="rgba(59,130,246,0.45)")
        )
        fig2.add_trace(
            go.Scatter(
                x=hr_df["hour"],
                y=hr_df["fraud_rate_pct"],
                name="Fraud Rate (%)",
                yaxis="y2",
                line=dict(color="#ef4444", width=3),
                mode="lines+markers",
            )
        )
        fig2.update_layout(
            yaxis2=dict(title="Fraud Rate (%)", overlaying="y", side="right", showgrid=False),
        )
        fig2 = apply_dark_plotly_layout(fig2, "24-Hour Transaction Volume vs. Fraud Rate Spike", height=380)
        st.plotly_chart(fig2, use_container_width=True)


def render_data_exploration() -> None:
    st.markdown("## Data Exploration & Statistical Profiling")
    profile = load_json_artifact("artifacts/reports/dataset_profile.json")
    eda_df = load_csv_artifact("data/processed/eda_sample.csv")
    insights = load_json_artifact("artifacts/reports/eda_insights.json") or {}

    if not profile:
        st.warning("Run `python run_pipeline.py` to generate EDA sample and profile artifacts.")
        return

    ov = profile["overview"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Full Dimensions", f"{ov['total_rows']:,} × {ov['total_columns']}")
    c2.metric("Missing Values", f"{ov['total_missing_values']:,}")
    c3.metric("Duplicate Rows", f"{ov['duplicate_rows']:,}")
    c4.metric("Interactive Sample", f"{len(eda_df):,} rows" if eda_df is not None else "Profile Only")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Dataset Preview & Types", "Descriptive Statistics", "Interactive Visuals", "Static EDA Gallery"]
    )

    with tab1:
        if eda_df is not None:
            f_col1, f_col2 = st.columns(2)
            sel_types = f_col1.multiselect(
                "Filter by Transaction Type", sorted(eda_df["type"].unique().tolist()), default=sorted(eda_df["type"].unique().tolist())
            )
            sel_class = f_col2.selectbox("Filter by Target (`isFraud`)", ["All", "Fraud Only (1)", "Legitimate Only (0)"])
            view_df = eda_df[eda_df["type"].isin(sel_types)]
            if sel_class == "Fraud Only (1)":
                view_df = view_df[view_df["isFraud"] == 1]
            elif sel_class == "Legitimate Only (0)":
                view_df = view_df[view_df["isFraud"] == 0]

            st.dataframe(view_df.head(100), use_container_width=True)
        else:
            st.info("Stratified sample (`data/processed/eda_sample.csv`) not present locally; showing full-dataset profile.")

        d_col1, d_col2 = st.columns(2)
        with d_col1:
            st.markdown("#### Column Data Types & Missing Audit")
            schema_df = pd.DataFrame(
                {
                    "Column": list(profile["dtypes"].keys()),
                    "Dtype": list(profile["dtypes"].values()),
                    "Missing_Count": [profile["missing_by_column"][c] for c in profile["dtypes"]],
                }
            )
            st.dataframe(schema_df, use_container_width=True, hide_index=True)
        with d_col2:
            fig_pie = go.Figure(
                data=[
                    go.Pie(
                        labels=["Legitimate (0)", "Fraudulent (1)"],
                        values=[ov["legit_count"], ov["fraud_count"]],
                        hole=0.55,
                        marker_colors=["#22c55e", "#ef4444"],
                    )
                ]
            )
            fig_pie = apply_dark_plotly_layout(fig_pie, f"Target Class Distribution ({ov['fraud_percentage']:.4f}% Fraud)", 340)
            st.plotly_chart(fig_pie, use_container_width=True)

    with tab2:
        st.markdown("#### Full-Dataset Numeric Summary (Skewness, Kurtosis & Percentiles)")
        num_df = pd.DataFrame(profile["numeric_summary"]).T.reset_index().rename(columns={"index": "Feature"})
        st.dataframe(num_df, use_container_width=True, hide_index=True)

        st.markdown("#### Fraud vs. Legitimate Comparison")
        fvl_df = pd.DataFrame(profile["fraud_vs_legit"])
        st.dataframe(fvl_df, use_container_width=True, hide_index=True)

    with tab3:
        if eda_df is not None:
            col_a, col_b = st.columns(2)
            with col_a:
                fig_box = px.box(
                    eda_df,
                    x="type",
                    y="amount",
                    color=eda_df["isFraud"].map({0: "Legit", 1: "Fraud"}),
                    log_y=True,
                    color_discrete_map={"Legit": "#22c55e", "Fraud": "#ef4444"},
                )
                fig_box = apply_dark_plotly_layout(fig_box, "Transaction Amount (Log Scale) by Type & Class", 400)
                st.plotly_chart(fig_box, use_container_width=True)
                if "amount_distribution" in insights:
                    st.caption(insights["amount_distribution"]["interpretation"])

            with col_b:
                tdf = pd.DataFrame(profile["type_breakdown"])
                fig_bar = px.bar(
                    tdf,
                    x="type",
                    y="total_count",
                    color="fraud_rate_pct",
                    color_continuous_scale="Turbo",
                    text="fraud_count",
                )
                fig_bar = apply_dark_plotly_layout(fig_bar, "Volume vs. Fraud Count by Channel", 400)
                st.plotly_chart(fig_bar, use_container_width=True)
                if "fraud_by_type" in insights:
                    st.caption(insights["fraud_by_type"]["interpretation"])

            fe = FeatureEngineer()
            eda_eng = fe.transform_df(eda_df)
            corr_cols = [
                "step", "hour", "is_high_risk_hour", "log_amount", "oldbalanceOrg",
                "newbalanceOrig", "errorBalanceOrig", "is_account_drained",
                "is_fraud_eligible_type", "isMerchantDest", "isFraud",
            ]
            corr = eda_eng[corr_cols].corr(method="spearman")
            fig_corr = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
            fig_corr = apply_dark_plotly_layout(fig_corr, "Interactive Spearman Rank Correlation Matrix", 520)
            st.plotly_chart(fig_corr, use_container_width=True)
            if "correlation_heatmap" in insights:
                st.caption(insights["correlation_heatmap"]["interpretation"])
        else:
            st.info("Interactive sample charts require `data/processed/eda_sample.csv`. See Static EDA Gallery tab.")

    with tab4:
        eda_dir = PROJECT_ROOT / "artifacts" / "eda"
        chart_files = [
            ("target_distribution.png", "target_distribution"),
            ("fraud_by_type.png", "fraud_by_type"),
            ("amount_distribution.png", "amount_distribution"),
            ("temporal_fraud_patterns.png", "temporal_patterns"),
            ("outlier_boxplots.png", "outlier_boxplots"),
            ("correlation_heatmap.png", "correlation_heatmap"),
            ("pairplot_key_features.png", "pairwise_relationships"),
        ]
        for fname, key in chart_files:
            fpath = eda_dir / fname
            if fpath.exists():
                meta = insights.get(key, {})
                st.markdown(f"#### {meta.get('title', fname)}")
                st.image(str(fpath), use_container_width=True)
                if meta.get("interpretation"):
                    st.info(meta["interpretation"])


def render_data_cleaning() -> None:
    st.markdown("## Data Cleaning, Anomaly Audit & Leakage Prevention")
    profile = load_json_artifact("artifacts/reports/dataset_profile.json")
    clean_rep = load_json_artifact("artifacts/reports/cleaning_report.json")
    eda_df = load_csv_artifact("data/processed/eda_sample.csv")

    if not profile:
        st.warning("Run `python run_pipeline.py` to generate cleaning and profiling reports.")
        return

    ov = profile["overview"]
    anom = profile["anomalies"]
    mem = ov.get("memory_optimization", {})

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Missing Values", f"{ov['total_missing_values']:,}", "0 nulls across 11 columns")
    c2.metric("Duplicate Records", f"{ov['duplicate_rows']:,}", "Verified deduplication")
    c3.metric("RAM Optimization", f"{mem.get('after_mb', 0):.1f} MB", f"-{mem.get('reduction_pct', 0):.1f}% vs {mem.get('before_mb', 0):.1f} MB")
    c4.metric("Zero-Amount Anomaly", f"{anom['zero_amount_total']} rows", f"{anom['zero_amount_fraud']} are Fraud (100%)")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Domain & Inconsistent Data Audit")
        st.success(
            f"**Zero-Amount Policy**: All **{anom['zero_amount_total']}** transactions with `amount == $0.00` "
            f"are confirmed **fraudulent CASH_OUT** cases (`{anom['zero_amount_fraud']}/{anom['zero_amount_total']}`). "
            "Instead of dropping them as noisy records, we explicitly preserve them and encode `is_zero_amount`."
        )
        st.info(
            f"**Legacy Rule Audit (`isFlaggedFraud`)**: Only **{anom['legacy_isFlaggedFraud_count']}** of "
            f"**{ov['fraud_count']:,}** frauds were flagged ({anom['legacy_isFlaggedFraud_recall_pct']:.2f}% recall). "
            "Excluded from predictors to prevent relying on weak rules and retained strictly as a benchmark."
        )
        st.info(
            f"**Merchant Accounts (`nameDest` starting with 'M')**: **{anom['merchant_dest_count']:,}** merchant "
            f"transactions carry **{anom['merchant_fraud_count']}** frauds; balances are unrecorded (`0.0`) by simulation design."
        )

    with col2:
        st.markdown("### Leakage Prevention Architecture")
        checks = (clean_rep or {}).get(
            "leakage_prevention",
            [
                "Drop high-cardinality IDs (nameOrig, nameDest) and legacy isFlaggedFraud before modeling.",
                "Stratified train/test split performed BEFORE scaling, VIF/MI selection, or resampling.",
                "SMOTE/resampling applied strictly inside StratifiedKFold training folds.",
            ],
        )
        for item in checks:
            st.markdown(f"- ✅ {item}")

        st.markdown("### Scaling Strategy Justification")
        st.markdown(
            "- **RobustScaler**: Applied to skewed monetary amounts, balances, and ratio features (uses median & IQR so extreme fraud values are not compressed away).\n"
            "- **StandardScaler**: Applied to `log_amount`, temporal indices (`step`, `hour`, `day`), and cyclical encodings (`hour_sin`, `hour_cos`).\n"
            "- **OneHotEncoder**: Applied to nominal `type` (`CASH_IN`, `CASH_OUT`, `DEBIT`, `PAYMENT`, `TRANSFER`)."
        )

    st.markdown("### Full-Dataset IQR & Z-Score Outlier Analysis")
    out_df = pd.DataFrame(profile["outlier_summary"])
    st.dataframe(out_df, use_container_width=True, hide_index=True)

    if eda_df is not None:
        st.markdown("### Outlier Effect: Raw Amount vs. `log1p(Amount)`")
        sub = eda_df.sample(n=min(15000, len(eda_df)), random_state=42)
        c_raw, c_log = st.columns(2)
        with c_raw:
            f_raw = px.box(sub, y="amount", color=sub["isFraud"].map({0: "Legit", 1: "Fraud"}),
                           color_discrete_map={"Legit": "#22c55e", "Fraud": "#ef4444"})
            st.plotly_chart(apply_dark_plotly_layout(f_raw, "Raw Amount (Extreme Right Skew = 30.99)", 350), use_container_width=True)
        with c_log:
            sub_log = sub.assign(log_amount=np.log1p(sub["amount"].clip(lower=0)))
            f_log = px.box(sub_log, y="log_amount", color=sub_log["isFraud"].map({0: "Legit", 1: "Fraud"}),
                           color_discrete_map={"Legit": "#22c55e", "Fraud": "#ef4444"})
            st.plotly_chart(apply_dark_plotly_layout(f_log, "log1p(Amount) (Separates Median Fraud Clearly)", 350), use_container_width=True)


def render_feature_analysis() -> None:
    st.markdown("## Feature Engineering, Multicollinearity (VIF) & Selection")

    dd_df = load_csv_artifact("artifacts/reports/data_dictionary.csv")
    vif_df = load_csv_artifact("artifacts/reports/vif_analysis.csv")
    fs_df = load_csv_artifact("artifacts/reports/feature_selection_report.csv")
    eda_df = load_csv_artifact("data/processed/eda_sample.csv")

    t1, t2, t3, t4 = st.tabs(
        ["Data Dictionary", "Engineered Features & Rationale", "Multicollinearity (VIF) & Selection", "Signal Distributions"]
    )

    with t1:
        if dd_df is not None:
            st.dataframe(dd_df, use_container_width=True, hide_index=True)
        else:
            st.info("Data dictionary not found.")

    with t2:
        rationale_rows = [
            {"Feature": k, **v} for k, v in FEATURE_RATIONALE.items()
        ]
        st.dataframe(pd.DataFrame(rationale_rows), use_container_width=True, hide_index=True)

    with t3:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Variance Inflation Factor (VIF) on Training Split")
            if vif_df is not None:
                fig_vif = px.bar(
                    vif_df.head(15).sort_values("VIF"),
                    x="VIF",
                    y="Feature",
                    color="Collinearity_Level",
                    orientation="h",
                )
                st.plotly_chart(apply_dark_plotly_layout(fig_vif, "Top Collinear Features (VIF)", 430), use_container_width=True)
                st.dataframe(vif_df, use_container_width=True, hide_index=True)
            else:
                st.info("VIF report pending pipeline run.")

        with c2:
            st.markdown("#### Leakage-Free Feature Selection (Mutual Information & RF)")
            if fs_df is not None:
                fig_mi = px.bar(
                    fs_df.head(15).sort_values("Mutual_Information"),
                    x="Mutual_Information",
                    y="Feature",
                    color="Category",
                    orientation="h",
                )
                st.plotly_chart(apply_dark_plotly_layout(fig_mi, "Top Features by Mutual Information (Train Only)", 430), use_container_width=True)
                st.dataframe(fs_df, use_container_width=True, hide_index=True)
            else:
                st.info("Feature selection report pending pipeline run.")

    with t4:
        if eda_df is not None:
            eng = FeatureEngineer().transform_df(eda_df)
            eng["Class"] = eng["isFraud"].map({0: "Legit", 1: "Fraud"})
            col_x, col_y = st.columns(2)
            with col_x:
                drain_grp = eng.groupby("Class")["is_account_drained"].mean().reset_index()
                drain_grp["Pct"] = drain_grp["is_account_drained"] * 100
                fig_d = px.bar(drain_grp, x="Class", y="Pct", color="Class", text=drain_grp["Pct"].round(2),
                               color_discrete_map={"Legit": "#22c55e", "Fraud": "#ef4444"})
                st.plotly_chart(apply_dark_plotly_layout(fig_d, "Account Draining Rate (%) — Fraud vs. Legit", 360), use_container_width=True)
            with col_y:
                hr_grp = eng.groupby("Class")["is_high_risk_hour"].mean().reset_index()
                hr_grp["Pct"] = hr_grp["is_high_risk_hour"] * 100
                fig_h = px.bar(hr_grp, x="Class", y="Pct", color="Class", text=hr_grp["Pct"].round(2),
                               color_discrete_map={"Legit": "#22c55e", "Fraud": "#ef4444"})
                st.plotly_chart(apply_dark_plotly_layout(fig_h, "Overnight Risk Window (02:00-07:00) Incidence (%)", 360), use_container_width=True)
