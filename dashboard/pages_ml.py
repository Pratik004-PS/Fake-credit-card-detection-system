"""
dashboard/pages_ml.py
---------------------
Renders Pages 5-9 of the Enterprise Data Science Dashboard:
5. Fraud Detection (Real-Time Risk Scorer + Local SHAP)
6. Batch Prediction
7. Model Evaluation (CV, Comparison, Curves, Confusion Matrices, Threshold Cost Simulator)
8. Explainable AI (Global & Local SHAP + Natural Language Explanations)
9. Analytics Report (Executive Summary + Downloadable Report)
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
    load_inference_bundle,
    load_json_artifact,
    score_batch_dataframe,
    score_single_transaction,
)
from src.explainability.explain import FraudExplainer


PRESET_SCENARIOS = {
    "Custom Input": None,
    "Fraud Pattern: Full Account Drain TRANSFER (04:00 AM)": {
        "step": 28, "type": "TRANSFER", "amount": 445000.0,
        "nameOrig": "C1305486145", "oldbalanceOrg": 445000.0, "newbalanceOrig": 0.0,
        "nameDest": "C553264065", "oldbalanceDest": 0.0, "newbalanceDest": 0.0,
    },
    "Fraud Anomaly: Zero-Amount CASH_OUT": {
        "step": 212, "type": "CASH_OUT", "amount": 0.0,
        "nameOrig": "C199999999", "oldbalanceOrg": 0.0, "newbalanceOrig": 0.0,
        "nameDest": "C538547630", "oldbalanceDest": 538547.63, "newbalanceDest": 538547.63,
    },
    "Legitimate: Merchant PAYMENT (Daytime)": {
        "step": 14, "type": "PAYMENT", "amount": 9839.64,
        "nameOrig": "C1231006815", "oldbalanceOrg": 170136.0, "newbalanceOrig": 160296.36,
        "nameDest": "M1979787155", "oldbalanceDest": 0.0, "newbalanceDest": 0.0,
    },
    "Legitimate: Customer CASH_IN Deposit": {
        "step": 135, "type": "CASH_IN", "amount": 75000.0,
        "nameOrig": "C847120391", "oldbalanceOrg": 50000.0, "newbalanceOrig": 125000.0,
        "nameDest": "C918273645", "oldbalanceDest": 200000.0, "newbalanceDest": 125000.0,
    },
}


def render_fraud_detection() -> None:
    st.markdown("## Real-Time Fraud Detection & Risk Scoring")
    model, _, _, threshold = load_inference_bundle()
    if model is None:
        st.error("Model artifacts not loaded yet. Run `python run_pipeline.py` first.")
        return

    preset_name = st.selectbox("Load Benchmark Scenario (or customize below)", list(PRESET_SCENARIOS.keys()))
    preset = PRESET_SCENARIOS[preset_name] or {
        "step": 1, "type": "TRANSFER", "amount": 181.0,
        "nameOrig": "C130548614", "oldbalanceOrg": 181.0, "newbalanceOrig": 0.0,
        "nameDest": "C553264065", "oldbalanceDest": 0.0, "newbalanceDest": 0.0,
    }

    c1, c2, c3 = st.columns(3)
    with c1:
        step = st.number_input("Step (Simulation Hour 1–743)", min_value=1, max_value=744, value=int(preset["step"]))
        tx_type = st.selectbox(
            "Transaction Type",
            ["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"],
            index=["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN", "DEBIT"].index(preset["type"]),
        )
        amount = st.number_input("Transaction Amount ($)", min_value=0.0, max_value=1e9, value=float(preset["amount"]))
    with c2:
        name_orig = st.text_input("Origin Account ID", value=preset["nameOrig"])
        old_org = st.number_input("Origin Initial Balance ($)", min_value=0.0, max_value=1e9, value=float(preset["oldbalanceOrg"]))
        new_org = st.number_input("Origin Final Balance ($)", min_value=0.0, max_value=1e9, value=float(preset["newbalanceOrig"]))
    with c3:
        name_dest = st.text_input("Destination Account ID", value=preset["nameDest"])
        old_dest = st.number_input("Destination Initial Balance ($)", min_value=0.0, max_value=1e9, value=float(preset["oldbalanceDest"]))
        new_dest = st.number_input("Destination Final Balance ($)", min_value=0.0, max_value=1e9, value=float(preset["newbalanceDest"]))

    if st.button("Evaluate Transaction Risk", type="primary"):
        record = {
            "step": step, "type": tx_type, "amount": amount,
            "nameOrig": name_orig, "oldbalanceOrg": old_org, "newbalanceOrig": new_org,
            "nameDest": name_dest, "oldbalanceDest": old_dest, "newbalanceDest": new_dest,
        }
        res = score_single_transaction(record)
        prob = res["probability"]
        is_fraud = res["is_fraud"]

        st.markdown("---")
        g_col, info_col = st.columns([1, 1.6])
        with g_col:
            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=prob * 100,
                    title={"text": "Fraud Risk Probability (%)", "font": {"size": 16, "color": "#f1f5f9"}},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#ef4444" if is_fraud else "#22c55e"},
                        "bgcolor": "#161925",
                        "steps": [
                            {"range": [0, threshold * 100], "color": "rgba(34, 197, 94, 0.12)"},
                            {"range": [threshold * 100, 100], "color": "rgba(239, 68, 68, 0.14)"},
                        ],
                        "threshold": {"line": {"color": "#f59e0b", "width": 4}, "value": threshold * 100},
                    },
                )
            )
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font={"color": "#f1f5f9"}, height=300)
            st.plotly_chart(fig, use_container_width=True)

        with info_col:
            if is_fraud:
                st.error(f"**FRAUD ALERT** — Probability: **{prob*100:.2f}%** (Threshold: {threshold*100:.2f}%)")
            else:
                st.success(f"**LEGITIMATE TRANSACTION** — Probability: **{prob*100:.2f}%** (Threshold: {threshold*100:.2f}%)")

            for line in res["narrative"]:
                st.markdown(f"- {line}")

        if res["shap"]:
            impacts_df = pd.DataFrame(res["shap"]["impacts"]).head(10)
            impacts_df = impacts_df.sort_values(by="shap_value", key=abs, ascending=True)
            colors = ["#ef4444" if v >= 0 else "#22c55e" for v in impacts_df["shap_value"]]
            fig_s = go.Figure(
                go.Bar(
                    x=impacts_df["shap_value"],
                    y=impacts_df["feature"],
                    orientation="h",
                    marker_color=colors,
                )
            )
            fig_s = apply_dark_plotly_layout(fig_s, "Local SHAP Feature Contributions (Red = Risk +, Green = Risk -)", 360)
            st.plotly_chart(fig_s, use_container_width=True)


def render_batch_prediction() -> None:
    st.markdown("## Batch Transaction Risk Scoring")
    model, _, _, _ = load_inference_bundle()
    if model is None:
        st.error("Model artifacts not loaded yet. Run `python run_pipeline.py` first.")
        return

    template = pd.DataFrame(
        [
            {
                "step": 28, "type": "TRANSFER", "amount": 445000.0,
                "nameOrig": "C1305486145", "oldbalanceOrg": 445000.0, "newbalanceOrig": 0.0,
                "nameDest": "C553264065", "oldbalanceDest": 0.0, "newbalanceDest": 0.0,
            },
            {
                "step": 14, "type": "PAYMENT", "amount": 9839.64,
                "nameOrig": "C1231006815", "oldbalanceOrg": 170136.0, "newbalanceOrig": 160296.36,
                "nameDest": "M1979787155", "oldbalanceDest": 0.0, "newbalanceDest": 0.0,
            },
        ]
    )

    c_dl, c_demo = st.columns(2)
    with c_dl:
        st.download_button(
            "Download CSV Schema Template",
            data=template.to_csv(index=False),
            file_name="paysim_batch_template.csv",
            mime="text/csv",
        )
    with c_demo:
        use_sample_test = st.checkbox("Use Held-Out Test Sample (100 Real PaySim Transactions)")

    df_upload = None
    if use_sample_test:
        test_sample = load_csv_artifact("artifacts/evaluation/test_sample_transactions.csv")
        if test_sample is not None:
            raw_cols = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest", "oldbalanceDest", "newbalanceDest"]
            df_upload = test_sample[raw_cols].head(100).copy()
    else:
        uploaded = st.file_uploader("Upload PaySim-schema CSV", type=["csv"])
        if uploaded is not None:
            df_upload = pd.read_csv(uploaded)

    if df_upload is not None:
        st.markdown(f"**Loaded Batch**: `{len(df_upload):,}` records")
        st.dataframe(df_upload.head(10), use_container_width=True)

        if st.button("Run Batch Fraud Scoring", type="primary"):
            scored_df = score_batch_dataframe(df_upload)
            n_total = len(scored_df)
            n_fraud = int((scored_df["predicted_is_fraud"] == 1).sum())
            fraud_exposure = float(scored_df.loc[scored_df["predicted_is_fraud"] == 1, "amount"].sum())

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Evaluated Records", f"{n_total:,}")
            k2.metric("Flagged Fraud Cases", f"{n_fraud:,}")
            k3.metric("Flagged Rate", f"{n_fraud / max(n_total, 1) * 100:.2f}%")
            k4.metric("Flagged Exposure", format_currency(fraud_exposure))

            tier_counts = scored_df["risk_tier"].value_counts().reset_index()
            tier_counts.columns = ["Risk Tier", "Count"]
            fig_t = px.bar(
                tier_counts, x="Risk Tier", y="Count", color="Risk Tier",
                color_discrete_map={"Low": "#22c55e", "Medium": "#3b82f6", "High": "#f59e0b", "Critical": "#ef4444"},
            )
            st.plotly_chart(apply_dark_plotly_layout(fig_t, "Batch Risk Tier Breakdown", 320), use_container_width=True)

            st.markdown("### Flagged Transactions")
            flagged = scored_df[scored_df["predicted_is_fraud"] == 1].sort_values("fraud_probability", ascending=False)
            st.dataframe(flagged, use_container_width=True)

            st.download_button(
                "Download Full Scored Predictions CSV",
                data=scored_df.to_csv(index=False),
                file_name="scored_fraud_predictions.csv",
                mime="text/csv",
            )


def render_model_evaluation() -> None:
    st.markdown("## Model Comparison, Cross-Validation & Threshold Evaluation")
    comp_df = load_csv_artifact("artifacts/evaluation/model_comparison.csv")
    cv_df = load_csv_artifact("artifacts/evaluation/cv_results.csv")
    thresh_df = load_csv_artifact("artifacts/evaluation/threshold_analysis.csv")
    abl_df = load_csv_artifact("artifacts/reports/imbalance_comparison.csv")
    eval_metrics = load_json_artifact("artifacts/evaluation/evaluation_metrics.json")
    rationale = load_json_artifact("artifacts/reports/model_selection_rationale.json")

    if comp_df is None or not eval_metrics:
        st.warning("Evaluation artifacts missing. Run `python run_pipeline.py` first.")
        return

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Model Comparison & CV", "ROC, PR & Confusion Matrices", "Threshold & Business Cost Simulator", "Imbalance & Selection Rationale"]
    )

    with tab1:
        st.markdown("### Held-Out Test Set Model Comparison")
        st.dataframe(comp_df.style.highlight_max(subset=["Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC", "MCC"], color="#1e3a5f"), use_container_width=True, hide_index=True)

        fig_cmp = px.bar(
            comp_df, x="Model", y=["Precision", "Recall", "F1-Score", "PR-AUC"],
            barmode="group",
            color_discrete_sequence=["#22c55e", "#3b82f6", "#f59e0b", "#a855f7"],
        )
        st.plotly_chart(apply_dark_plotly_layout(fig_cmp, "Classifier Performance Comparison (Test Set)", 400), use_container_width=True)

        if cv_df is not None:
            st.markdown("### Stratified 5-Fold Cross-Validation (Training Split — Leakage-Free)")
            st.dataframe(cv_df, use_container_width=True, hide_index=True)

    with tab2:
        m_def = eval_metrics["metrics_at_0.5"]
        m_opt = eval_metrics["metrics_at_opt"]
        st.markdown(
            f"**Selected Model**: `{eval_metrics.get('model_name')}` | "
            f"**OOF Tuned Threshold**: `{eval_metrics['best_threshold']:.4f}` ({eval_metrics.get('threshold_selection_method')})"
        )
        comp_thresh = pd.DataFrame(
            [
                {"Threshold": "0.5000 (Default)", **m_def},
                {"Threshold": f"{eval_metrics['best_threshold']:.4f} (OOF Tuned)", **m_opt},
            ]
        )
        st.dataframe(comp_thresh, use_container_width=True, hide_index=True)

        eval_dir = PROJECT_ROOT / "artifacts" / "evaluation"
        c1, c2 = st.columns(2)
        with c1:
            if (eval_dir / "roc_curve.png").exists():
                st.image(str(eval_dir / "roc_curve.png"), caption="ROC Curve")
            if (eval_dir / "cm_default.png").exists():
                st.image(str(eval_dir / "cm_default.png"), caption="Confusion Matrix at 0.500")
        with c2:
            if (eval_dir / "precision_recall_curve.png").exists():
                st.image(str(eval_dir / "precision_recall_curve.png"), caption="Precision-Recall Curve")
            if (eval_dir / "cm_optimized.png").exists():
                st.image(str(eval_dir / "cm_optimized.png"), caption="Confusion Matrix at Tuned Threshold")

    with tab3:
        if thresh_df is not None:
            fig_th = go.Figure()
            for col_name, color in [("Precision", "#22c55e"), ("Recall", "#3b82f6"), ("F1_Score", "#f59e0b")]:
                fig_th.add_trace(go.Scatter(x=thresh_df["Threshold"], y=thresh_df[col_name], mode="lines", name=col_name, line=dict(color=color, width=2.5)))
            fig_th.add_vline(x=eval_metrics["best_threshold"], line_dash="dash", line_color="#ef4444", annotation_text="Selected Threshold")
            st.plotly_chart(apply_dark_plotly_layout(fig_th, "Precision / Recall / F1 Trade-Off Curve", 400), use_container_width=True)

            st.markdown("### Interactive Operational Threshold & Cost Simulator")
            s1, s2 = st.columns(2)
            sel_t = s1.select_slider(
                "Explore Classification Threshold",
                options=thresh_df["Threshold"].tolist(),
                value=min(thresh_df["Threshold"].tolist(), key=lambda x: abs(x - eval_metrics["best_threshold"])),
            )
            review_cost = s2.number_input("Assumed Manual Alert Review Cost ($ per False Positive)", min_value=1.0, max_value=500.0, value=15.0)
            row = thresh_df[thresh_df["Threshold"] == sel_t].iloc[0]

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Precision", f"{row['Precision']:.4f}")
            k2.metric("Recall", f"{row['Recall']:.4f}")
            k3.metric("F1-Score", f"{row['F1_Score']:.4f}")
            k4.metric("False Positives (FP)", f"{int(row['FP']):,}", f"Review Cost: ${int(row['FP'])*review_cost:,.0f}")
            k5.metric("False Negatives (FN)", f"{int(row['FN']):,}", "Missed fraud cases")

        st.markdown("### Business Impact & Legacy Rule Benchmark")
        biz = eval_metrics.get("business_impact", {})
        leg = eval_metrics.get("legacy_rule_benchmark", {})
        if biz and leg:
            b1, b2 = st.columns(2)
            with b1:
                st.success(
                    f"**ML Model Fraud Savings**: {format_currency(biz['fraud_dollars_prevented'])} prevented "
                    f"({biz['dollars_saved_pct']:.2f}% of exposure) vs. {format_currency(biz['fraud_dollars_missed'])} missed."
                )
            with b2:
                st.warning(
                    f"**Legacy `isFlaggedFraud` Rule**: Recall = {leg['recall']*100:.2f}% "
                    f"(Caught only {leg['caught_count']} / {leg['caught_count'] + leg['missed_count']} frauds)."
                )

    with tab4:
        if abl_df is not None:
            st.markdown("#### Imbalance Strategy Ablation (XGBoost — Pipeline Inside CV)")
            st.dataframe(abl_df, use_container_width=True, hide_index=True)
        if rationale:
            st.markdown("#### Algorithm Selection Justification")
            for s in rationale.get("selected_models", []):
                st.markdown(f"- {s}")
            st.markdown("#### Excluded Algorithms")
            for k, v in rationale.get("excluded_models", {}).items():
                st.warning(f"**{k}**: {v}")


def render_explainable_ai() -> None:
    st.markdown("## Explainable AI (SHAP Global & Local Interpretability)")
    shap_df = load_csv_artifact("artifacts/evaluation/shap_global_importance.csv")
    test_sample = load_csv_artifact("artifacts/evaluation/test_sample_transactions.csv")
    eval_dir = PROJECT_ROOT / "artifacts" / "evaluation"

    if shap_df is None:
        st.warning("SHAP artifacts not found. Run `python run_pipeline.py` first.")
        return

    tab_g, tab_l = st.tabs(["Global Feature Importance", "Individual Transaction Inspector"])

    with tab_g:
        c1, c2 = st.columns([1.2, 1])
        with c1:
            top15 = shap_df.head(15).sort_values("Mean_Abs_SHAP", ascending=True)
            fig = px.bar(
                top15,
                x="Mean_Abs_SHAP",
                y="Feature",
                color="Contribution_Share_Pct",
                orientation="h",
                color_continuous_scale="Viridis",
            )
            st.plotly_chart(apply_dark_plotly_layout(fig, "Top 15 Global Fraud Drivers (Mean |SHAP|)", 460), use_container_width=True)
        with c2:
            st.markdown("#### Ranked Global SHAP Impact")
            st.dataframe(shap_df.head(15), use_container_width=True, hide_index=True)

        p1, p2 = st.columns(2)
        with p1:
            if (eval_dir / "shap_summary_bar.png").exists():
                st.image(str(eval_dir / "shap_summary_bar.png"), caption="SHAP Global Bar Plot")
        with p2:
            if (eval_dir / "shap_summary_beeswarm.png").exists():
                st.image(str(eval_dir / "shap_summary_beeswarm.png"), caption="SHAP Beeswarm (Feature Value Directionality)")

    with tab_l:
        if test_sample is not None:
            st.markdown("### Inspect Real Held-Out Test Transactions")
            filter_opt = st.radio(
                "Filter Test Samples",
                ["True Fraud Cases", "Legitimate Cases", "Misclassified / Edge Cases"],
                horizontal=True,
            )
            if filter_opt == "True Fraud Cases":
                sub = test_sample[test_sample["actual_isFraud"] == 1].reset_index(drop=True)
            elif filter_opt == "Legitimate Cases":
                sub = test_sample[test_sample["actual_isFraud"] == 0].reset_index(drop=True)
            else:
                eval_m = load_json_artifact("artifacts/evaluation/evaluation_metrics.json") or {}
                th = float(eval_m.get("best_threshold", 0.5))
                pred = (test_sample["predicted_prob"] >= th).astype(int)
                sub = test_sample[pred != test_sample["actual_isFraud"]].reset_index(drop=True)
                if len(sub) == 0:
                    st.success("Zero misclassifications in this sample! Showing top borderline probabilities.")
                    sub = test_sample.iloc[(test_sample["predicted_prob"] - th).abs().argsort()[:15]].reset_index(drop=True)

            if len(sub) > 0:
                idx = st.selectbox(
                    "Select Transaction Index",
                    range(min(50, len(sub))),
                    format_func=lambda i: f"Row {i} | {sub.loc[i, 'type']} | ${sub.loc[i, 'amount']:,.2f} | Actual={sub.loc[i, 'actual_isFraud']} | Prob={sub.loc[i, 'predicted_prob']:.4f}",
                )
                row_dict = sub.loc[idx, ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest", "oldbalanceDest", "newbalanceDest"]].to_dict()
                res = score_single_transaction(row_dict)

                for line in res["narrative"]:
                    st.markdown(f"- {line}")

                if res["shap"]:
                    imp_df = pd.DataFrame(res["shap"]["impacts"]).head(12).sort_values("shap_value", key=abs, ascending=True)
                    colors = ["#ef4444" if v >= 0 else "#22c55e" for v in imp_df["shap_value"]]
                    fig_loc = go.Figure(
                        go.Bar(x=imp_df["shap_value"], y=imp_df["feature"], orientation="h", marker_color=colors)
                    )
                    st.plotly_chart(apply_dark_plotly_layout(fig_loc, "Local SHAP Waterfall Contribution Breakdown", 400), use_container_width=True)

        w1, w2 = st.columns(2)
        with w1:
            if (eval_dir / "shap_waterfall_fraud.png").exists():
                st.image(str(eval_dir / "shap_waterfall_fraud.png"), caption="Example Confirmed Fraud Waterfall")
        with w2:
            if (eval_dir / "shap_waterfall_legit.png").exists():
                st.image(str(eval_dir / "shap_waterfall_legit.png"), caption="Example Confirmed Legitimate Waterfall")


def render_analytics_report() -> None:
    st.markdown("## Executive Data Science & Fraud Risk Analytics Report")
    profile = load_json_artifact("artifacts/reports/dataset_profile.json")
    eval_metrics = load_json_artifact("artifacts/evaluation/evaluation_metrics.json")
    comp_df = load_csv_artifact("artifacts/evaluation/model_comparison.csv")
    shap_df = load_csv_artifact("artifacts/evaluation/shap_global_importance.csv")

    if not profile or not eval_metrics:
        st.warning("Run `python run_pipeline.py` to compile the full analytics report.")
        return

    ov = profile["overview"]
    anom = profile["anomalies"]
    m = eval_metrics["metrics_at_opt"]
    cm = eval_metrics["confusion_matrix_opt"]
    biz = eval_metrics.get("business_impact", {})
    top_drivers = ", ".join(shap_df.head(5)["Feature"].tolist()) if shap_df is not None else "N/A"

    report_md = f"""# AI-Powered Credit Card Fraud Detection & Predictive Risk Analytics — Executive Report

## 1. Dataset & Statistical Findings
- **Scale & Quality**: Analyzed **{ov['total_rows']:,}** financial transactions across **{ov['total_columns']}** raw attributes (`0` missing values, `0` duplicate records). Memory footprint reduced by **{ov['memory_optimization']['reduction_pct']:.1f}%** via numeric downcasting.
- **Severe Class Imbalance**: Only **{ov['fraud_count']:,}** transactions (**{ov['fraud_percentage']:.4f}%**, ratio **{ov['imbalance_ratio']:.1f}:1**) are fraudulent, yet they account for **{format_currency(ov['fraud_amount'])}** (**{ov['fraud_amount_pct']:.2f}%**) of the **{format_currency(ov['total_amount'])}** total dollar volume.
- **Channel & Temporal Concentration**: **100%** of fraud occurs in `TRANSFER` and `CASH_OUT` channels. Fraud probability spikes dramatically during **02:00–07:00** (peaking >22% at 04:00–05:00 vs <0.09% daytime).
- **Critical Domain Anomalies**:
  - **97.55%** of fraudulent transactions completely drain the origin account (`newbalanceOrig == 0`) vs **23.80%** for legitimate transactions.
  - All **{anom['zero_amount_total']}** zero-amount transactions (`amount == $0.00`) are confirmed fraudulent `CASH_OUT` cases — preserved via `is_zero_amount`.

## 2. Leakage-Free Modeling & Evaluation Summary
- **Selected Champion Model**: **{eval_metrics.get('model_name')}** (selected via Stratified 5-Fold CV PR-AUC; tuned with Optuna; OOF threshold = **{eval_metrics['best_threshold']:.4f}**).
- **Held-Out Test Metrics**:
  - **PR-AUC**: `{m['pr_auc']:.4f}` | **ROC-AUC**: `{m['roc_auc']:.4f}` | **F1-Score**: `{m['f1']:.4f}`
  - **Recall**: `{m['recall']:.4f}` | **Precision**: `{m['precision']:.4f}` | **MCC**: `{m['mcc']:.4f}`
  - **Confusion Matrix**: TP=`{cm['tp']:,}`, FP=`{cm['fp']:,}`, FN=`{cm['fn']:,}`, TN=`{cm['tn']:,}`

## 3. Business Impact & False Negative vs. False Positive Trade-Off
- **False Negatives (Missed Fraud)**: Missing a single fraud costs an average of ~\$1.47M in PaySim (median \$441K). At the tuned threshold, our model missed only **{cm['fn']}** case(s) on the test split, saving **{format_currency(biz.get('fraud_dollars_prevented', 0))}** (**{biz.get('dollars_saved_pct', 0):.2f}%** of test fraud exposure).
- **False Positives (Customer Friction)**: False alarms trigger manual analyst review or step-up OTP verification. With only **{cm['fp']}** false positives on `{cm['tn'] + cm['fp']:,}` legitimate test transactions, operational friction remains near zero.
- **Legacy Rule Comparison**: PaySim's built-in `isFlaggedFraud` rule achieved only **{anom['legacy_isFlaggedFraud_recall_pct']:.2f}%** recall across the full dataset, demonstrating massive lift from ML + domain feature engineering.

## 4. Explainable AI (SHAP) Takeaways
- **Top 5 Global Risk Drivers**: `{top_drivers}`.
- **Actionable Risk Controls**:
  1. Trigger step-up authentication when `is_account_drained == 1` on `TRANSFER` / `CASH_OUT` channels.
  2. Apply tighter velocity & anomaly scoring during **02:00–07:00** off-peak hours.
  3. Flag `$0.00` `CASH_OUT` probes immediately for security review.
"""
    st.markdown(report_md)
    if comp_df is not None:
        st.markdown("### Summary Model Benchmark Table")
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.download_button(
        "Download Executive Analytics Report (.md)",
        data=report_md,
        file_name="fraud_analytics_executive_report.md",
        mime="text/markdown",
    )
