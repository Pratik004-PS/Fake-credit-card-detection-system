"""
src/preprocessing/cleaner.py
----------------------------
Data Cleaning, Validation, and Leakage-Free Imputation module.
Audits missing values, duplicate records, data types, domain anomalies
(negative values, zero-amount frauds), and extreme skewness/outliers.
"""

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

from src.utils.logger import get_logger

logger = get_logger("cleaner")


class DataCleaner:
    """Performs auditable data cleaning and training-only missing-value imputation."""

    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)
        self.reports_dir = self.config["models"].get("reports_dir", "artifacts/reports")
        self.target_col = self.config["features"]["target"]
        os.makedirs(self.reports_dir, exist_ok=True)
        self.numeric_medians_: Dict[str, float] = {}
        self.categorical_modes_: Dict[str, str] = {}

    def audit_and_clean(
        self,
        df: pd.DataFrame,
        drop_duplicates: bool = True,
        save_report: bool = True,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Validate schema, correct types, remove exact duplicates if present,
        and audit domain anomalies without discarding true fraud edge cases.
        """
        logger.info(f"Starting data cleaning audit on {len(df):,} rows...")
        df = df.copy()
        rows_before = int(len(df))

        # 1. Missing value audit
        missing_before = {col: int(df[col].isnull().sum()) for col in df.columns}
        total_missing_before = int(sum(missing_before.values()))

        # 2. Duplicate detection & removal
        dup_count = int(df.duplicated().sum())
        if drop_duplicates and dup_count > 0:
            df = df.drop_duplicates().reset_index(drop=True)
            logger.info(f"Removed {dup_count:,} exact duplicate rows.")

        # 3. Data type enforcement
        if "step" in df.columns:
            df["step"] = pd.to_numeric(df["step"], errors="coerce").astype(np.int32)
        numeric_cols = [
            "amount",
            "oldbalanceOrg",
            "newbalanceOrig",
            "oldbalanceDest",
            "newbalanceDest",
        ]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float64)
        if "type" in df.columns:
            df["type"] = df["type"].astype(str).str.strip().str.upper()
        if self.target_col in df.columns:
            df[self.target_col] = pd.to_numeric(df[self.target_col], errors="coerce").astype(np.int8)

        # 4. Negative value audit (financial amounts/balances must be >= 0)
        negative_counts: Dict[str, int] = {}
        for col in numeric_cols:
            if col in df.columns:
                neg_cnt = int((df[col] < 0).sum())
                negative_counts[col] = neg_cnt
                if neg_cnt > 0:
                    logger.warning(f"Found {neg_cnt} negative values in {col}; clipping to 0.0.")
                    df[col] = df[col].clip(lower=0.0)

        # 5. Zero-amount anomaly audit (retain because in PaySim all zero-amount rows are fraud!)
        zero_amount_count = int((df["amount"] == 0).sum()) if "amount" in df.columns else 0
        zero_amount_fraud = (
            int(df.loc[df["amount"] == 0, self.target_col].sum())
            if ("amount" in df.columns and self.target_col in df.columns)
            else 0
        )

        # 6. IQR Outlier audit (retained, handled via log1p + RobustScaler rather than clipping)
        iqr_stats: List[Dict[str, Any]] = []
        for col in numeric_cols:
            if col not in df.columns:
                continue
            s = df[col]
            q1 = float(s.quantile(0.25))
            q3 = float(s.quantile(0.75))
            iqr = q3 - q1
            upper = q3 + 1.5 * iqr
            lower = q1 - 1.5 * iqr
            out_cnt = int(((s < lower) | (s > upper)).sum())
            iqr_stats.append(
                {
                    "feature": col,
                    "q1": q1,
                    "q3": q3,
                    "iqr": iqr,
                    "upper_fence": upper,
                    "outlier_count": out_cnt,
                    "outlier_pct": round(out_cnt / max(len(df), 1) * 100, 4),
                    "skewness": round(float(s.skew()), 4),
                    "treatment": "Retained (heavy-tailed fraud signal); scaled via log1p + RobustScaler",
                }
            )

        rows_after = int(len(df))
        report: Dict[str, Any] = {
            "rows_before": rows_before,
            "rows_after": rows_after,
            "duplicates_found": dup_count,
            "duplicates_removed": dup_count if drop_duplicates else 0,
            "missing_values_before": missing_before,
            "total_missing_before": total_missing_before,
            "negative_values_corrected": negative_counts,
            "zero_amount_transactions": zero_amount_count,
            "zero_amount_fraud_count": zero_amount_fraud,
            "zero_amount_policy": (
                "Retained: 100% of zero-amount CASH_OUT transactions in PaySim are fraudulent; "
                "captured explicitly via engineered feature `is_zero_amount`."
            ),
            "outlier_policy": (
                "No winsorization/removal applied: extreme transaction values correlate directly with fraud; "
                "RobustScaler and log1p transformation handle skewness without erasing signal."
            ),
            "iqr_outlier_audit": iqr_stats,
            "leakage_prevention": [
                "Identifier columns (nameOrig, nameDest) and legacy rule flag (isFlaggedFraud) dropped before modeling.",
                "Stratified train/test split executed BEFORE scaler fitting, feature selection, or resampling.",
                "SMOTE/resampling restricted strictly inside StratifiedKFold training folds.",
            ],
        }

        if save_report:
            report_path = os.path.join(self.reports_dir, "cleaning_report.json")
            with open(report_path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
            logger.info(f"Cleaning report saved to {report_path}")

        return df, report

    def fit_imputer(self, X_train: pd.DataFrame) -> "DataCleaner":
        """Learn median/mode imputation statistics strictly from training data."""
        self.numeric_medians_.clear()
        self.categorical_modes_.clear()
        for col in X_train.columns:
            if pd.api.types.is_numeric_dtype(X_train[col]):
                self.numeric_medians_[col] = float(X_train[col].median())
            else:
                mode_series = X_train[col].mode(dropna=True)
                self.categorical_modes_[col] = str(mode_series.iloc[0]) if len(mode_series) > 0 else "UNKNOWN"
        return self

    def transform_imputer(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply learned training medians/modes to any split without leakage."""
        X_out = X.copy()
        for col, med in self.numeric_medians_.items():
            if col in X_out.columns and X_out[col].isnull().any():
                X_out[col] = X_out[col].fillna(med)
        for col, mode_val in self.categorical_modes_.items():
            if col in X_out.columns and X_out[col].isnull().any():
                X_out[col] = X_out[col].fillna(mode_val)
        return X_out
