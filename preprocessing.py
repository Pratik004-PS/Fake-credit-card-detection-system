"""
preprocessing.py
----------------
Leakage-free Data Preprocessing pipeline for the European Credit Card Fraud Detection dataset.

Steps implemented:
1. Missing value audit and training-only median imputation (if any missing values exist).
2. Exact duplicate record audit and deduplication prior to splitting (prevents train/test leakage).
3. IQR outlier audit (quantified without blindly dropping rare fraudulent anomalies).
4. Stratified Train/Test split (80/20) BEFORE scaling or SMOTE.
5. Feature scaling via StandardScaler fit strictly on X_train, saved to models/scaler.joblib.
6. Class imbalance analysis and SMOTE oversampling applied strictly on training data only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from eda import compute_iqr_outlier_summary
from utils.helpers import (
    FEATURE_COLUMNS,
    MODELS_DIR,
    TARGET_COLUMN,
    ensure_models_dir,
    load_dataset,
    save_json_artifact,
    validate_dataset_schema,
)


@dataclass
class PreprocessedData:
    """Container holding leakage-free splits, fitted scaler, and audit summary."""

    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    X_train_smote: np.ndarray
    y_train_smote: np.ndarray
    scaler: StandardScaler
    summary: Dict[str, Any]


PREPROCESSING_RATIONALE: Dict[str, str] = {
    "missing_values": (
        "Tree-based and linear estimators require finite numeric inputs. Any missing values "
        "must be imputed using statistics (median) computed solely on the training split to avoid data leakage."
    ),
    "duplicates": (
        "Exact duplicate transactions can appear across both training and test sets if left unremoved, "
        "artificially inflating evaluation scores through memorization rather than generalization."
    ),
    "outliers": (
        "Fraudulent credit card activity often manifests as extreme values in Transaction Amount and PCA "
        "components. We audit outliers using the 1.5*IQR rule instead of blindly deleting them so rare fraud signals are preserved."
    ),
    "stratified_split": (
        "Because fraud represents <0.2% of transactions, a random split could distort the fraud ratio. "
        "Stratified splitting preserves the exact class proportion in both training (80%) and test (20%) sets."
    ),
    "feature_scaling": (
        "While V1-V28 are already PCA-transformed, Time and Amount span vastly different scales. "
        "Fitting StandardScaler exclusively on X_train ensures distance-based (KNN, SVM) and linear (Logistic Regression) "
        "models converge properly without leaking test-set mean/variance."
    ),
    "class_imbalance_smote": (
        "Severe class imbalance biases standard classifiers toward predicting the majority Genuine class. "
        "Applying SMOTE strictly to training data synthesizes minority-class decision boundaries while keeping "
        "the held-out test set 100% realistic and untouched."
    ),
}


def preprocess_dataset(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    apply_smote_summary: bool = True,
    models_dir: Optional[Path] = None,
) -> PreprocessedData:
    """
    Execute the complete leakage-free preprocessing pipeline and persist
    models/scaler.joblib and models/preprocessing_summary.json.
    """
    is_valid, missing_cols = validate_dataset_schema(df, require_target=True)
    if not is_valid:
        raise ValueError(f"Dataset missing required columns: {missing_cols}")

    out_dir = ensure_models_dir(models_dir)

    # 1. Missing value audit
    raw_rows = int(len(df))
    missing_by_col = {col: int(df[col].isna().sum()) for col in FEATURE_COLUMNS + [TARGET_COLUMN]}
    total_missing = int(sum(missing_by_col.values()))

    # Drop rows with missing target if any exist
    work_df = df.dropna(subset=[TARGET_COLUMN]).copy()
    work_df[TARGET_COLUMN] = work_df[TARGET_COLUMN].astype(int)

    # 2. Duplicate audit & removal BEFORE splitting to prevent train-test leakage
    duplicate_rows = int(work_df.duplicated().sum())
    work_df = work_df.drop_duplicates().reset_index(drop=True)
    rows_after_dedup = int(len(work_df))

    # 3. IQR outlier audit on cleaned dataset
    iqr_report = compute_iqr_outlier_summary(work_df, columns=["Time", "Amount", "V1", "V4", "V10", "V12", "V14", "V17"])

    # 4. Stratified Train/Test Split BEFORE imputation fit, scaling, or SMOTE
    X = work_df[FEATURE_COLUMNS].copy()
    y = work_df[TARGET_COLUMN].to_numpy(dtype=int)

    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    # Fit imputer strictly on training data (handles missing feature values cleanly)
    if total_missing > 0:
        imputer = SimpleImputer(strategy="median")
        X_train_imp = pd.DataFrame(
            imputer.fit_transform(X_train_df),
            columns=FEATURE_COLUMNS,
            index=X_train_df.index,
        )
        X_test_imp = pd.DataFrame(
            imputer.transform(X_test_df),
            columns=FEATURE_COLUMNS,
            index=X_test_df.index,
        )
    else:
        X_train_imp = X_train_df
        X_test_imp = X_test_df

    # Capture unscaled statistics for Time and Amount before scaling
    before_scaling = {
        col: {
            "mean": round(float(X_train_imp[col].mean()), 4),
            "std": round(float(X_train_imp[col].std()), 4),
            "min": round(float(X_train_imp[col].min()), 4),
            "max": round(float(X_train_imp[col].max()), 4),
        }
        for col in ["Time", "Amount", "V1", "V14"]
    }

    # 5. Feature scaling fit STRICTLY on X_train
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_imp)
    X_test_scaled = scaler.transform(X_test_imp)

    after_scaling = {
        col: {
            "mean": round(float(X_train_scaled[:, idx].mean()), 4),
            "std": round(float(X_train_scaled[:, idx].std()), 4),
            "min": round(float(X_train_scaled[:, idx].min()), 4),
            "max": round(float(X_train_scaled[:, idx].max()), 4),
        }
        for col, idx in [(c, FEATURE_COLUMNS.index(c)) for c in ["Time", "Amount", "V1", "V14"]]
    }

    joblib.dump(scaler, out_dir / "scaler.joblib")

    # 6. Class imbalance analysis & SMOTE strictly on training split
    train_genuine = int((y_train == 0).sum())
    train_fraud = int((y_train == 1).sum())
    test_genuine = int((y_test == 0).sum())
    test_fraud = int((y_test == 1).sum())

    if apply_smote_summary:
        smote = SMOTE(random_state=random_state)
        X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)
    else:
        X_train_smote, y_train_smote = X_train_scaled, y_train

    smote_genuine = int((y_train_smote == 0).sum())
    smote_fraud = int((y_train_smote == 1).sum())

    summary: Dict[str, Any] = {
        "raw_rows": raw_rows,
        "total_missing": total_missing,
        "missing_by_column": missing_by_col,
        "duplicate_rows_removed": duplicate_rows,
        "rows_after_dedup": rows_after_dedup,
        "test_size": test_size,
        "random_state": random_state,
        "iqr_audit": iqr_report,
        "scaling_before": before_scaling,
        "scaling_after": after_scaling,
        "split_distribution": {
            "train_total": int(len(y_train)),
            "train_genuine": train_genuine,
            "train_fraud": train_fraud,
            "train_fraud_pct": round((train_fraud / len(y_train)) * 100.0, 4),
            "test_total": int(len(y_test)),
            "test_genuine": test_genuine,
            "test_fraud": test_fraud,
            "test_fraud_pct": round((test_fraud / len(y_test)) * 100.0, 4),
        },
        "smote_distribution": {
            "before_genuine": train_genuine,
            "before_fraud": train_fraud,
            "after_genuine": smote_genuine,
            "after_fraud": smote_fraud,
            "imbalance_ratio_before": round(train_genuine / max(train_fraud, 1), 2),
            "imbalance_ratio_after": round(smote_genuine / max(smote_fraud, 1), 2),
        },
        "rationale": PREPROCESSING_RATIONALE,
    }

    save_json_artifact(summary, "preprocessing_summary.json", out_dir)

    return PreprocessedData(
        X_train=X_train_scaled,
        X_test=X_test_scaled,
        y_train=y_train,
        y_test=y_test,
        X_train_smote=X_train_smote,
        y_train_smote=y_train_smote,
        scaler=scaler,
        summary=summary,
    )


if __name__ == "__main__":
    raw_df = load_dataset()
    if raw_df is None:
        raise FileNotFoundError("Dataset not found at data/creditcard.csv.")
    result = preprocess_dataset(raw_df)
    split = result.summary["split_distribution"]
    print(
        f"Preprocessing complete. Deduplicated rows: {result.summary['rows_after_dedup']:,} "
        f"(removed {result.summary['duplicate_rows_removed']:,} duplicates)."
    )
    print(
        f"Train: {split['train_total']:,} ({split['train_fraud']} fraud) | "
        f"Test: {split['test_total']:,} ({split['test_fraud']} fraud)"
    )
    print("Saved models/scaler.joblib and models/preprocessing_summary.json")
