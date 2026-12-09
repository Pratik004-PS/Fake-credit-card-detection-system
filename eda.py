"""
eda.py
------
Data Collection and Exploratory Data Analysis (EDA) for the
European Credit Card Fraud Detection dataset (Time, V1-V28, Amount, Class).

Generates real, dataset-derived summary statistics, correlation matrices,
time/amount distributions, outlier audits, and a compact stratified sample
saved under models/ so the Streamlit dashboard works identically both
locally and when deployed on Render without the 150 MB raw CSV.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from utils.helpers import (
    ALL_COLUMNS,
    FEATURE_COLUMNS,
    MODELS_DIR,
    PCA_FEATURES,
    TARGET_COLUMN,
    ensure_models_dir,
    load_dataset,
    save_json_artifact,
    validate_dataset_schema,
)


def collect_data_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute Data Collection metadata: shape, dtypes, missing values, duplicates, head/tail."""
    missing_per_col = {col: int(df[col].isna().sum()) for col in df.columns}
    dtypes = {col: str(df[col].dtype) for col in df.columns}
    duplicate_count = int(df.duplicated().sum())

    total_rows = int(len(df))
    fraud_count = int((df[TARGET_COLUMN] == 1).sum())
    genuine_count = int((df[TARGET_COLUMN] == 0).sum())
    fraud_pct = float((fraud_count / total_rows) * 100.0) if total_rows > 0 else 0.0

    desc = df[FEATURE_COLUMNS].describe().round(4).to_dict()

    return {
        "n_rows": total_rows,
        "n_cols": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": dtypes,
        "missing_values": missing_per_col,
        "total_missing": int(sum(missing_per_col.values())),
        "duplicate_rows": duplicate_count,
        "genuine_count": genuine_count,
        "fraud_count": fraud_count,
        "fraud_percentage": round(fraud_pct, 4),
        "avg_amount": round(float(df["Amount"].mean()), 4),
        "median_amount": round(float(df["Amount"].median()), 4),
        "max_amount": round(float(df["Amount"].max()), 4),
        "time_span_hours": round(float((df["Time"].max() - df["Time"].min()) / 3600.0), 2),
        "head_5": df.head(5).round(5).to_dict(orient="records"),
        "tail_5": df.tail(5).round(5).to_dict(orient="records"),
        "descriptive_stats": desc,
    }


def compute_hourly_trends(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Aggregate genuine and fraudulent transaction counts and fraud rate by hour."""
    hours = (df["Time"] // 3600).astype(int)
    grouped = (
        df.assign(hour=hours)
        .groupby("hour")[TARGET_COLUMN]
        .agg(total="count", fraud="sum")
        .reset_index()
    )
    grouped["genuine"] = grouped["total"] - grouped["fraud"]
    grouped["fraud_rate_pct"] = np.where(
        grouped["total"] > 0, (grouped["fraud"] / grouped["total"]) * 100.0, 0.0
    )
    return grouped.round(4).to_dict(orient="records")


def compute_amount_summary_by_class(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Compute exact Amount distribution statistics split by Class (0 vs 1)."""
    result: Dict[str, Dict[str, float]] = {}
    for cls_val, label in [(0, "Genuine"), (1, "Fraudulent")]:
        series = df.loc[df[TARGET_COLUMN] == cls_val, "Amount"]
        q = series.quantile([0.0, 0.25, 0.50, 0.75, 0.95, 0.99, 1.0])
        result[label] = {
            "count": int(len(series)),
            "mean": round(float(series.mean()), 4),
            "std": round(float(series.std()), 4),
            "min": round(float(q.loc[0.0]), 4),
            "q25": round(float(q.loc[0.25]), 4),
            "median": round(float(q.loc[0.50]), 4),
            "q75": round(float(q.loc[0.75]), 4),
            "p95": round(float(q.loc[0.95]), 4),
            "p99": round(float(q.loc[0.99]), 4),
            "max": round(float(q.loc[1.0]), 4),
        }
    return result


def compute_iqr_outlier_summary(df: pd.DataFrame, columns: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """Compute IQR outlier bounds and counts for numeric features."""
    cols = columns if columns is not None else FEATURE_COLUMNS
    rows: List[Dict[str, Any]] = []
    n = len(df)
    for col in cols:
        q1 = float(df[col].quantile(0.25))
        q3 = float(df[col].quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_mask = (df[col] < lower) | (df[col] > upper)
        out_total = int(outlier_mask.sum())
        out_fraud = int((outlier_mask & (df[TARGET_COLUMN] == 1)).sum())
        rows.append(
            {
                "feature": col,
                "q1": round(q1, 4),
                "median": round(float(df[col].median()), 4),
                "q3": round(q3, 4),
                "iqr": round(iqr, 4),
                "lower_bound": round(lower, 4),
                "upper_bound": round(upper, 4),
                "outlier_count": out_total,
                "outlier_pct": round((out_total / n) * 100.0, 2) if n > 0 else 0.0,
                "fraud_in_outliers": out_fraud,
            }
        )
    return rows


def compute_class_feature_comparison(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Compare mean and median values between Genuine (0) and Fraudulent (1) transactions."""
    genuine = df[df[TARGET_COLUMN] == 0]
    fraud = df[df[TARGET_COLUMN] == 1]
    rows: List[Dict[str, Any]] = []
    for col in FEATURE_COLUMNS:
        g_mean = float(genuine[col].mean())
        f_mean = float(fraud[col].mean())
        g_med = float(genuine[col].median())
        f_med = float(fraud[col].median())
        rows.append(
            {
                "feature": col,
                "genuine_mean": round(g_mean, 4),
                "fraud_mean": round(f_mean, 4),
                "mean_diff": round(f_mean - g_mean, 4),
                "genuine_median": round(g_med, 4),
                "fraud_median": round(f_med, 4),
            }
        )
    return rows


def create_stratified_sample(
    df: pd.DataFrame,
    max_genuine: int = 2000,
    max_fraud: int = 500,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Create a compact stratified sample preserving fraudulent transactions and a
    representative set of genuine transactions for interactive inspection and Render hosting.
    """
    fraud_df = df[df[TARGET_COLUMN] == 1]
    genuine_df = df[df[TARGET_COLUMN] == 0]

    if len(fraud_df) > max_fraud:
        fraud_df = fraud_df.sample(n=max_fraud, random_state=random_state)
    if len(genuine_df) > max_genuine:
        genuine_df = genuine_df.sample(n=max_genuine, random_state=random_state)

    sample = (
        pd.concat([genuine_df, fraud_df], axis=0)
        .sample(frac=1.0, random_state=random_state)
        .reset_index(drop=True)
    )
    return sample[ALL_COLUMNS]


def run_eda(
    dataset_path: Optional[str | Path] = None,
    models_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run full EDA on creditcard.csv and persist summary artifacts under models/."""
    df = load_dataset(dataset_path)
    if df is None:
        raise FileNotFoundError(
            "Dataset not found at data/creditcard.csv. Place the European Credit Card CSV there first."
        )

    is_valid, missing_cols = validate_dataset_schema(df, require_target=True)
    if not is_valid:
        raise ValueError(f"Dataset schema mismatch. Missing columns: {missing_cols}")

    out_dir = ensure_models_dir(models_dir)
    collection_summary = collect_data_summary(df)
    corr_matrix = df[ALL_COLUMNS].corr(numeric_only=True).round(4)
    target_corr = (
        corr_matrix[TARGET_COLUMN]
        .drop(labels=[TARGET_COLUMN])
        .sort_values(key=lambda s: s.abs(), ascending=False)
    )

    eda_payload: Dict[str, Any] = {
        "collection": collection_summary,
        "hourly_trends": compute_hourly_trends(df),
        "amount_by_class": compute_amount_summary_by_class(df),
        "target_correlations": [
            {"feature": feat, "correlation": float(val)}
            for feat, val in target_corr.items()
        ],
        "correlation_matrix": {
            "columns": list(corr_matrix.columns),
            "values": corr_matrix.to_numpy().tolist(),
        },
        "iqr_outliers": compute_iqr_outlier_summary(df),
        "class_comparison": compute_class_feature_comparison(df),
    }

    save_json_artifact(eda_payload, "eda_summary.json", out_dir)

    sample_df = create_stratified_sample(df)
    sample_df.to_csv(out_dir / "sample_transactions.csv", index=False)

    return eda_payload


if __name__ == "__main__":
    summary = run_eda()
    col = summary["collection"]
    print(f"EDA completed on {col['n_rows']:,} rows x {col['n_cols']} columns.")
    print(
        f"Genuine: {col['genuine_count']:,} | Fraud: {col['fraud_count']:,} "
        f"({col['fraud_percentage']:.4f}%) | Duplicates: {col['duplicate_rows']:,}"
    )
    print("Saved models/eda_summary.json and models/sample_transactions.csv")
