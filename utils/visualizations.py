"""
utils/visualizations.py
-----------------------
Interactive Plotly visualization library for FraudShield AI.
Uses a consistent dark-navy aesthetic with electric blue and cyan accents.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

NAVY_BG = "rgba(11, 17, 32, 0)"
PANEL_BG = "rgba(17, 28, 51, 0.88)"
GRID_COLOR = "rgba(56, 189, 248, 0.12)"
TEXT_COLOR = "#E2E8F0"
CYAN = "#00D4FF"
BLUE = "#3B82F6"
LIGHT_BLUE = "#60A5FA"
TEAL = "#2DD4BF"
FRAUD_RED = "#F43F5E"
AMBER = "#F59E0B"


def apply_dark_navy_theme(fig: go.Figure, title: str = "", height: int = 420) -> go.Figure:
    """Apply consistent FraudShield AI dark-navy theme to a Plotly figure."""
    fig.update_layout(
        title={"text": title, "font": {"size": 16, "color": "#F8FAFC", "family": "Inter, sans-serif"}},
        paper_bgcolor=NAVY_BG,
        plot_bgcolor=PANEL_BG,
        font={"color": TEXT_COLOR, "family": "Inter, sans-serif", "size": 12},
        height=height,
        margin={"l": 45, "r": 25, "t": 55, "b": 45},
        legend={
            "bgcolor": "rgba(11, 17, 32, 0.65)",
            "bordercolor": "rgba(56, 189, 248, 0.25)",
            "borderwidth": 1,
        },
        xaxis={"gridcolor": GRID_COLOR, "zerolinecolor": "rgba(148, 163, 184, 0.2)"},
        yaxis={"gridcolor": GRID_COLOR, "zerolinecolor": "rgba(148, 163, 184, 0.2)"},
    )
    return fig


# ---------------------------------------------------------------------------
# 1 & 2. Genuine vs Fraudulent & Class Distribution Donut
# ---------------------------------------------------------------------------

def plot_genuine_vs_fraud_bar(genuine_count: int, fraud_count: int) -> go.Figure:
    """Visualization 1: Genuine vs Fraudulent transaction volume bar chart."""
    fig = go.Figure(
        data=[
            go.Bar(
                x=["Genuine (Class 0)", "Fraudulent (Class 1)"],
                y=[genuine_count, fraud_count],
                marker_color=[CYAN, FRAUD_RED],
                text=[f"{genuine_count:,}", f"{fraud_count:,}"],
                textposition="outside",
            )
        ]
    )
    fig.update_yaxes(title_text="Transaction Count (Log Scale)", type="log")
    return apply_dark_navy_theme(fig, "1. Genuine vs Fraudulent Transactions (Log Scale)", height=390)


def plot_fraud_donut(genuine_count: int, fraud_count: int) -> go.Figure:
    """Visualization 2: Fraud Class Distribution donut chart."""
    fig = go.Figure(
        data=[
            go.Pie(
                labels=["Genuine (0)", "Fraudulent (1)"],
                values=[genuine_count, fraud_count],
                hole=0.62,
                marker={"colors": [BLUE, FRAUD_RED], "line": {"color": "#0B1120", "width": 2}},
                textinfo="label+percent",
                hovertemplate="%{label}: %{value:,} (%{percent})<extra></extra>",
            )
        ]
    )
    return apply_dark_navy_theme(fig, "2. Fraud Class Distribution", height=390)


# ---------------------------------------------------------------------------
# 3 & 4. Transaction Amount Distribution & Amount by Fraud Class
# ---------------------------------------------------------------------------

def plot_amount_distribution(df: pd.DataFrame) -> go.Figure:
    """Visualization 3: Transaction Amount Distribution (log1p transformed for readability)."""
    amounts = df["Amount"].clip(lower=0)
    log_amt = np.log10(amounts + 1.0)
    fig = go.Figure(
        data=[
            go.Histogram(
                x=log_amt,
                nbinsx=45,
                marker_color=CYAN,
                opacity=0.85,
                hovertemplate="log10(Amount+1): %{x:.2f}<br>Count: %{y:,}<extra></extra>",
            )
        ]
    )
    fig.update_xaxes(title_text="log10(Amount + 1)  [0 = $0, 1 = $9, 2 = $99, 3 = $999]")
    fig.update_yaxes(title_text="Transaction Count")
    return apply_dark_navy_theme(fig, "3. Transaction Amount Distribution (Log10 Scale)", height=400)


def plot_amount_by_class(df: pd.DataFrame) -> go.Figure:
    """Visualization 4: Transaction Amount comparison by Fraud Class."""
    work = df[["Amount", "Class"]].copy()
    work["Label"] = np.where(work["Class"] == 1, "Fraudulent (1)", "Genuine (0)")
    fig = px.box(
        work,
        x="Label",
        y="Amount",
        color="Label",
        color_discrete_map={"Genuine (0)": CYAN, "Fraudulent (1)": FRAUD_RED},
        points=False,
    )
    fig.update_yaxes(title_text="Transaction Amount", type="log")
    fig.update_xaxes(title_text="")
    fig.update_layout(showlegend=False)
    return apply_dark_navy_theme(fig, "4. Transaction Amount by Fraud Class (Log Scale)", height=400)


# ---------------------------------------------------------------------------
# 5. Transaction Time Distribution
# ---------------------------------------------------------------------------

def plot_time_distribution(hourly_trends: list[dict[str, Any]]) -> go.Figure:
    """Visualization 5: Hourly Transaction Volume vs Fraud Rate % over 48 hours."""
    hdf = pd.DataFrame(hourly_trends)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=hdf["hour"],
            y=hdf["genuine"],
            name="Genuine Volume",
            marker_color=BLUE,
            opacity=0.65,
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=hdf["hour"],
            y=hdf["fraud_rate_pct"],
            name="Fraud Rate (%)",
            mode="lines+markers",
            line={"color": FRAUD_RED, "width": 2.5},
            marker={"size": 6, "color": CYAN},
        ),
        secondary_y=True,
    )
    fig.update_xaxes(title_text="Elapsed Time (Hours from Dataset Start)")
    fig.update_yaxes(title_text="Genuine Transactions", secondary_y=False)
    fig.update_yaxes(title_text="Fraud Rate (%)", secondary_y=True, gridcolor="rgba(0,0,0,0)")
    return apply_dark_navy_theme(fig, "5. Transaction Time Distribution & Hourly Fraud Rate", height=420)


# ---------------------------------------------------------------------------
# 6, 7, 8, 9, 10. Correlations, Feature Distributions, Outliers, Class Comparison
# ---------------------------------------------------------------------------

def plot_correlation_heatmap(corr_data: dict[str, Any]) -> go.Figure:
    """Visualization 6: Full feature correlation heatmap."""
    cols = corr_data["columns"]
    vals = np.array(corr_data["values"])
    fig = go.Figure(
        data=go.Heatmap(
            z=vals,
            x=cols,
            y=cols,
            colorscale=[[0.0, "#F43F5E"], [0.5, "#0F172A"], [1.0, "#00D4FF"]],
            zmin=-1,
            zmax=1,
            hovertemplate="%{x} vs %{y}: %{z:.3f}<extra></extra>",
        )
    )
    return apply_dark_navy_theme(fig, "6. Feature Correlation Heatmap", height=620)


def plot_feature_distribution(df: pd.DataFrame, feature: str) -> go.Figure:
    """Visualization 7: Normalized density distribution of selected feature by Class."""
    fig = go.Figure()
    for cls_val, label, color in [(0, "Genuine (0)", CYAN), (1, "Fraudulent (1)", FRAUD_RED)]:
        vals = df.loc[df["Class"] == cls_val, feature].dropna()
        fig.add_trace(
            go.Histogram(
                x=vals,
                name=label,
                histnorm="probability density",
                nbinsx=50,
                opacity=0.60,
                marker_color=color,
            )
        )
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title_text=feature)
    fig.update_yaxes(title_text="Probability Density")
    return apply_dark_navy_theme(fig, f"7. Feature Distribution Analysis: {feature}", height=410)


def plot_top_fraud_correlations(target_corrs: list[dict[str, Any]], top_n: int = 15) -> go.Figure:
    """Visualization 8: Top features correlated with Fraud (Class)."""
    cdf = pd.DataFrame(target_corrs).head(top_n).iloc[::-1]
    colors = [CYAN if v > 0 else FRAUD_RED for v in cdf["correlation"]]
    fig = go.Figure(
        data=[
            go.Bar(
                x=cdf["correlation"],
                y=cdf["feature"],
                orientation="h",
                marker_color=colors,
                text=[f"{v:+.3f}" for v in cdf["correlation"]],
                textposition="outside",
            )
        ]
    )
    fig.update_xaxes(title_text="Pearson Correlation with Fraud (Class)")
    return apply_dark_navy_theme(fig, f"8. Top {top_n} Features Correlated with Fraud", height=460)


def plot_outlier_boxplots(df: pd.DataFrame, features: list[str]) -> go.Figure:
    """Visualization 9: Standardized boxplots for outlier detection across selected features."""
    fig = go.Figure()
    palette = [CYAN, BLUE, LIGHT_BLUE, TEAL, AMBER, FRAUD_RED]
    for idx, feat in enumerate(features):
        series = df[feat].dropna()
        std = series.std()
        z_vals = (series - series.mean()) / std if std > 0 else series
        fig.add_trace(
            go.Box(
                y=z_vals,
                name=feat,
                marker_color=palette[idx % len(palette)],
                boxmean=True,
            )
        )
    fig.update_yaxes(title_text="Standardized Value (Z-Score)")
    return apply_dark_navy_theme(fig, "9. Boxplots for Outlier Detection (Standardized Scale)", height=430)


def plot_fraud_vs_genuine_comparison(comparison_rows: list[dict[str, Any]], top_n: int = 12) -> go.Figure:
    """Visualization 10: Fraud vs Genuine mean comparison across top diverging features."""
    cdf = pd.DataFrame(comparison_rows)
    cdf["abs_diff"] = cdf["mean_diff"].abs()
    # Exclude Time/Amount raw magnitude skew so PCA component shifts are clearly visible
    pca_only = cdf[cdf["feature"].str.startswith("V")].sort_values("abs_diff", ascending=False).head(top_n)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(name="Genuine Mean", x=pca_only["feature"], y=pca_only["genuine_mean"], marker_color=CYAN)
    )
    fig.add_trace(
        go.Bar(name="Fraudulent Mean", x=pca_only["feature"], y=pca_only["fraud_mean"], marker_color=FRAUD_RED)
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Mean Feature Value")
    return apply_dark_navy_theme(fig, "10. Fraud vs Genuine Mean Profile (Top Diverging PCA Features)", height=430)


# ---------------------------------------------------------------------------
# Preprocessing Charts
# ---------------------------------------------------------------------------

def plot_iqr_outlier_counts(iqr_rows: list[dict[str, Any]]) -> go.Figure:
    """Bar chart showing IQR outlier percentage across key features."""
    df_iqr = pd.DataFrame(iqr_rows)
    fig = go.Figure(
        data=[
            go.Bar(
                x=df_iqr["feature"],
                y=df_iqr["outlier_pct"],
                marker_color=BLUE,
                text=[f"{v:.1f}%" for v in df_iqr["outlier_pct"]],
                textposition="outside",
            )
        ]
    )
    fig.update_yaxes(title_text="Outliers (% of Rows)")
    return apply_dark_navy_theme(fig, "IQR Outlier Share Across Key Features", height=380)


def plot_class_imbalance_smote(smote_summary: dict[str, Any]) -> go.Figure:
    """Compare training set class balance before vs after SMOTE."""
    fig = go.Figure(
        data=[
            go.Bar(
                name="Genuine (0)",
                x=["Before SMOTE (Train)", "After SMOTE (Train)"],
                y=[smote_summary["before_genuine"], smote_summary["after_genuine"]],
                marker_color=CYAN,
                text=[f"{smote_summary['before_genuine']:,}", f"{smote_summary['after_genuine']:,}"],
                textposition="auto",
            ),
            go.Bar(
                name="Fraudulent (1)",
                x=["Before SMOTE (Train)", "After SMOTE (Train)"],
                y=[smote_summary["before_fraud"], smote_summary["after_fraud"]],
                marker_color=FRAUD_RED,
                text=[f"{smote_summary['before_fraud']:,}", f"{smote_summary['after_fraud']:,}"],
                textposition="auto",
            ),
        ]
    )
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Training Sample Count")
    return apply_dark_navy_theme(fig, "Training Set Class Imbalance: Before vs After SMOTE", height=390)


def plot_train_test_split(split_summary: dict[str, Any]) -> go.Figure:
    """Visualize stratified train-test split sizes."""
    fig = go.Figure(
        data=[
            go.Bar(
                name="Genuine (0)",
                x=["Train Split (80%)", "Test Split (20%)"],
                y=[split_summary["train_genuine"], split_summary["test_genuine"]],
                marker_color=BLUE,
            ),
            go.Bar(
                name="Fraudulent (1)",
                x=["Train Split (80%)", "Test Split (20%)"],
                y=[split_summary["train_fraud"], split_summary["test_fraud"]],
                marker_color=FRAUD_RED,
            ),
        ]
    )
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title_text="Transactions")
    return apply_dark_navy_theme(fig, "Stratified Train vs Test Split Distribution", height=390)


# ---------------------------------------------------------------------------
# Model Evaluation & Explainability Charts
# ---------------------------------------------------------------------------

def plot_model_comparison(comparison_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing Precision, Recall, F1, ROC-AUC, PR-AUC across models."""
    metrics = ["precision", "recall", "f1_score", "roc_auc", "pr_auc"]
    labels = ["Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"]
    colors = [LIGHT_BLUE, FRAUD_RED, TEAL, BLUE, CYAN]

    fig = go.Figure()
    for col, lbl, color in zip(metrics, labels, colors):
        fig.add_trace(
            go.Bar(
                name=lbl,
                x=comparison_df["model"],
                y=comparison_df[col],
                marker_color=color,
            )
        )
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Score (0.0 – 1.0)", range=[0, 1.08])
    return apply_dark_navy_theme(fig, "Model Performance Comparison (Held-Out Test Set)", height=430)


def plot_confusion_matrix(cm: dict[str, int], model_name: str) -> go.Figure:
    """Annotated 2x2 confusion matrix heatmap."""
    z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    labels = [[f"TN<br>{cm['tn']:,}", f"FP<br>{cm['fp']:,}"], [f"FN<br>{cm['fn']:,}", f"TP<br>{cm['tp']:,}"]]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Predicted Genuine (0)", "Predicted Fraud (1)"],
            y=["Actual Genuine (0)", "Actual Fraud (1)"],
            text=labels,
            texttemplate="%{text}",
            textfont={"size": 14, "color": "#F8FAFC"},
            colorscale=[[0.0, "#111C33"], [0.5, "#1D4ED8"], [1.0, "#00D4FF"]],
            showscale=False,
        )
    )
    fig.update_yaxes(autorange="reversed")
    return apply_dark_navy_theme(fig, f"Confusion Matrix — {model_name}", height=380)


def plot_roc_curves(models_eval: dict[str, Any]) -> go.Figure:
    """Overlay ROC curves for all trained models."""
    palette = [CYAN, BLUE, TEAL, AMBER, FRAUD_RED, LIGHT_BLUE]
    fig = go.Figure()
    for idx, (name, ev) in enumerate(models_eval.items()):
        auc_val = ev["metrics"]["roc_auc"]
        fig.add_trace(
            go.Scatter(
                x=ev["roc_curve"]["fpr"],
                y=ev["roc_curve"]["tpr"],
                mode="lines",
                name=f"{name} (AUC={auc_val:.4f})",
                line={"color": palette[idx % len(palette)], "width": 2.4},
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline",
            line={"color": "#64748B", "dash": "dash", "width": 1.5},
        )
    )
    fig.update_xaxes(title_text="False Positive Rate")
    fig.update_yaxes(title_text="True Positive Rate (Recall)")
    return apply_dark_navy_theme(fig, "ROC Curves Across All Models", height=420)


def plot_pr_curves(models_eval: dict[str, Any]) -> go.Figure:
    """Overlay Precision-Recall curves for all trained models."""
    palette = [CYAN, BLUE, TEAL, AMBER, FRAUD_RED, LIGHT_BLUE]
    fig = go.Figure()
    for idx, (name, ev) in enumerate(models_eval.items()):
        ap_val = ev["metrics"]["pr_auc"]
        fig.add_trace(
            go.Scatter(
                x=ev["pr_curve"]["recall"],
                y=ev["pr_curve"]["precision"],
                mode="lines",
                name=f"{name} (PR-AUC={ap_val:.4f})",
                line={"color": palette[idx % len(palette)], "width": 2.4},
            )
        )
    fig.update_xaxes(title_text="Recall (Fraud Detection Rate)")
    fig.update_yaxes(title_text="Precision")
    return apply_dark_navy_theme(fig, "Precision-Recall Curves (Imbalance-Aware Evaluation)", height=420)


def plot_feature_importance(imp_df: pd.DataFrame, top_n: int = 15, metric_col: str = "importance") -> go.Figure:
    """Horizontal bar chart of top influential features."""
    sub = imp_df.sort_values(metric_col, ascending=False).head(top_n).iloc[::-1]
    fig = go.Figure(
        data=[
            go.Bar(
                x=sub[metric_col],
                y=sub["feature"],
                orientation="h",
                marker_color=CYAN,
                text=[f"{v:.4f}" for v in sub[metric_col]],
                textposition="outside",
            )
        ]
    )
    fig.update_xaxes(title_text="Importance Score")
    return apply_dark_navy_theme(fig, f"Top {top_n} Global Feature Importances", height=450)


def plot_threshold_analysis(sweep_df: pd.DataFrame, selected_threshold: float) -> go.Figure:
    """Plot Precision, Recall, and F1-Score across decision thresholds."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sweep_df["threshold"],
            y=sweep_df["precision"],
            mode="lines+markers",
            name="Precision",
            line={"color": CYAN, "width": 2.5},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sweep_df["threshold"],
            y=sweep_df["recall"],
            mode="lines+markers",
            name="Recall",
            line={"color": FRAUD_RED, "width": 2.5},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sweep_df["threshold"],
            y=sweep_df["f1_score"],
            mode="lines+markers",
            name="F1-Score",
            line={"color": TEAL, "width": 2.5},
        )
    )
    fig.add_vline(
        x=selected_threshold,
        line_dash="dash",
        line_color=AMBER,
        annotation_text=f"Selected Threshold = {selected_threshold:.2f}",
        annotation_position="top right",
    )
    fig.update_xaxes(title_text="Classification Probability Threshold")
    fig.update_yaxes(title_text="Metric Score", range=[0, 1.05])
    return apply_dark_navy_theme(fig, "Decision Threshold Optimization Analysis", height=420)


def plot_risk_gauge(probability: float, threshold: float) -> go.Figure:
    """Gauge indicator showing predicted fraud risk score (0-100%)."""
    pct = probability * 100.0
    bar_color = FRAUD_RED if probability >= threshold else CYAN
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "font": {"size": 36, "color": "#F8FAFC"}},
            title={"text": "Predicted Fraud Risk Score", "font": {"size": 15, "color": "#CBD5E1"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#94A3B8"},
                "bar": {"color": bar_color},
                "bgcolor": "#111C33",
                "borderwidth": 1,
                "bordercolor": "#1E293B",
                "steps": [
                    {"range": [0, threshold * 100], "color": "rgba(0, 212, 255, 0.14)"},
                    {"range": [threshold * 100, 100], "color": "rgba(244, 63, 94, 0.18)"},
                ],
                "threshold": {
                    "line": {"color": AMBER, "width": 3},
                    "thickness": 0.8,
                    "value": threshold * 100,
                },
            },
        )
    )
    return apply_dark_navy_theme(fig, "", height=300)


def plot_local_explanation(contrib_df: pd.DataFrame, top_n: int = 12, method_label: str = "") -> go.Figure:
    """Horizontal bar chart of top local feature contributions pushing toward/away from fraud."""
    sub = contrib_df.head(top_n).iloc[::-1]
    colors = [FRAUD_RED if v > 0 else CYAN for v in sub["contribution"]]
    fig = go.Figure(
        data=[
            go.Bar(
                x=sub["contribution"],
                y=sub["feature"],
                orientation="h",
                marker_color=colors,
                text=[f"{v:+.4f}" for v in sub["contribution"]],
                textposition="outside",
            )
        ]
    )
    fig.update_xaxes(title_text="Contribution (+ Increases Fraud Risk | - Decreases Fraud Risk)")
    title = f"Individual Prediction Explanation ({method_label})" if method_label else "Individual Prediction Explanation"
    return apply_dark_navy_theme(fig, title, height=430)


def plot_batch_prediction_distribution(probs: np.ndarray, threshold: float) -> go.Figure:
    """Histogram of predicted fraud risk scores across a batch CSV upload."""
    fig = go.Figure(
        data=[
            go.Histogram(
                x=probs,
                nbinsx=30,
                marker_color=CYAN,
                opacity=0.85,
            )
        ]
    )
    fig.add_vline(
        x=threshold,
        line_dash="dash",
        line_color=FRAUD_RED,
        annotation_text=f"Threshold ({threshold:.2f})",
    )
    fig.update_xaxes(title_text="Predicted Fraud Probability", range=[0, 1])
    fig.update_yaxes(title_text="Transaction Count")
    return apply_dark_navy_theme(fig, "Batch Prediction Risk Score Distribution", height=390)
