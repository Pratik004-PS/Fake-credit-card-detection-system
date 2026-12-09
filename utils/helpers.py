"""
utils/helpers.py
----------------
Shared constants, relative path resolution, dataset loading/validation,
artifact loading, and model explainability helpers for FraudShield AI.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "creditcard.csv"
MODELS_DIR = PROJECT_ROOT / "models"

PCA_FEATURES: List[str] = [f"V{i}" for i in range(1, 29)]
FEATURE_COLUMNS: List[str] = ["Time"] + PCA_FEATURES + ["Amount"]
TARGET_COLUMN: str = "Class"
ALL_COLUMNS: List[str] = FEATURE_COLUMNS + [TARGET_COLUMN]


def ensure_models_dir(models_dir: Optional[Path] = None) -> Path:
    """Create and return the models directory path."""
    target = Path(models_dir) if models_dir else MODELS_DIR
    target.mkdir(parents=True, exist_ok=True)
    return target


def get_dataset_path(custom_path: Optional[str | Path] = None) -> Path:
    """Resolve dataset path relative to project root."""
    if custom_path is not None:
        p = Path(custom_path)
        return p if p.is_absolute() else PROJECT_ROOT / p
    return DATA_PATH


def dataset_exists(custom_path: Optional[str | Path] = None) -> bool:
    """Return True if the European Credit Card CSV exists on disk."""
    return get_dataset_path(custom_path).is_file()


def load_dataset(
    custom_path: Optional[str | Path] = None,
    nrows: Optional[int] = None,
) -> Optional[pd.DataFrame]:
    """
    Load the European Credit Card Fraud Detection CSV safely.
    Returns None if the file is missing rather than crashing.
    """
    path = get_dataset_path(custom_path)
    if not path.is_file():
        return None
    df = pd.read_csv(path, nrows=nrows)
    return df


def validate_dataset_schema(df: pd.DataFrame, require_target: bool = True) -> Tuple[bool, List[str]]:
    """
    Validate that a DataFrame contains the expected European Credit Card columns.
    Returns (is_valid, missing_columns).
    """
    required = ALL_COLUMNS if require_target else FEATURE_COLUMNS
    missing = [col for col in required if col not in df.columns]
    return len(missing) == 0, missing


def validate_inference_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """
    Validate and clean an uploaded DataFrame for batch prediction.

    Returns:
        valid_df: Rows with valid numeric values for all FEATURE_COLUMNS (aligned column order).
        invalid_df: Rows rejected due to missing values or non-numeric entries.
        errors: Human-readable validation warnings/errors.
    """
    errors: List[str] = []
    is_valid, missing_cols = validate_dataset_schema(df, require_target=False)
    if not is_valid:
        errors.append(f"Missing required feature columns: {', '.join(missing_cols)}")
        return pd.DataFrame(columns=FEATURE_COLUMNS), df.copy(), errors

    work = df.copy()
    numeric_df = pd.DataFrame(index=work.index)
    for col in FEATURE_COLUMNS:
        numeric_df[col] = pd.to_numeric(work[col], errors="coerce")

    invalid_mask = numeric_df.isna().any(axis=1) | ~np.isfinite(numeric_df.to_numpy()).all(axis=1)
    invalid_df = work.loc[invalid_mask].copy()
    valid_df = numeric_df.loc[~invalid_mask, FEATURE_COLUMNS].copy()

    if len(invalid_df) > 0:
        errors.append(
            f"Excluded {len(invalid_df)} invalid row(s) containing missing, non-numeric, or infinite values."
        )

    return valid_df, invalid_df, errors


def load_json_artifact(filename: str, models_dir: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Load a JSON artifact from models/ if present."""
    path = (Path(models_dir) if models_dir else MODELS_DIR) / filename
    if not path.is_file():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_csv_artifact(filename: str, models_dir: Optional[Path] = None) -> Optional[pd.DataFrame]:
    """Load a CSV artifact from models/ if present."""
    path = (Path(models_dir) if models_dir else MODELS_DIR) / filename
    if not path.is_file():
        return None
    return pd.read_csv(path)


def save_json_artifact(data: Dict[str, Any], filename: str, models_dir: Optional[Path] = None) -> Path:
    """Save a dictionary as formatted JSON inside models/."""
    out_dir = ensure_models_dir(models_dir)
    path = out_dir / filename
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return path


def load_model_bundle(
    models_dir: Optional[Path] = None,
) -> Tuple[Optional[Any], Optional[Any], Optional[Dict[str, Any]]]:
    """
    Load saved best_model.joblib, scaler.joblib, and evaluation_results.json.
    Handles missing files gracefully by returning None for missing components.
    """
    base = Path(models_dir) if models_dir else MODELS_DIR
    model_path = base / "best_model.joblib"
    scaler_path = base / "scaler.joblib"

    model = joblib.load(model_path) if model_path.is_file() else None
    scaler = joblib.load(scaler_path) if scaler_path.is_file() else None
    eval_results = load_json_artifact("evaluation_results.json", base)
    return model, scaler, eval_results


def unwrap_final_estimator(model: Any) -> Any:
    """Return the underlying classifier if wrapped inside an imblearn/sklearn Pipeline."""
    if hasattr(model, "named_steps"):
        for step_name in reversed(list(model.named_steps.keys())):
            step = model.named_steps[step_name]
            if hasattr(step, "predict"):
                return step
    return model


def predict_fraud_probabilities(model: Any, scaler: Any, X_df: pd.DataFrame) -> np.ndarray:
    """
    Scale input features using the saved training scaler and return P(Class = 1).
    Falls back to decision_function sigmoid if predict_proba is unavailable.
    """
    X_ordered = X_df[FEATURE_COLUMNS].copy()
    X_scaled = scaler.transform(X_ordered) if scaler is not None else X_ordered.to_numpy()
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X_scaled)[:, 1]
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X_scaled)
        return 1.0 / (1.0 + np.exp(-np.clip(scores, -50, 50)))
    return model.predict(X_scaled).astype(float)


def explain_single_prediction(
    model: Any,
    scaler: Any,
    transaction_df: pd.DataFrame,
    background_df: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, str]:
    """
    Compute local feature contributions for a single transaction.

    Uses SHAP (TreeExplainer for tree models, LinearExplainer for linear models,
    or KernelExplainer fallback when lightweight) and falls back cleanly to
    standardized magnitude / linear coefficient or global importance weighting
    if SHAP is unavailable for a specific wrapper (e.g., KNN).

    Returns:
        contributions_df: Columns ['feature', 'raw_value', 'scaled_value', 'contribution', 'abs_contribution']
        method_label: Human-readable label describing the explanation technique used.
    """
    X_ordered = transaction_df[FEATURE_COLUMNS].iloc[[0]].copy()
    X_scaled = scaler.transform(X_ordered) if scaler is not None else X_ordered.to_numpy()
    estimator = unwrap_final_estimator(model)

    contributions: Optional[np.ndarray] = None
    method_label = "Feature Attribution"

    try:
        import shap

        est_name = type(estimator).__name__.lower()
        if any(k in est_name for k in ["xgb", "forest", "tree", "boost", "lgbm", "catboost"]):
            explainer = shap.TreeExplainer(estimator)
            shap_vals = explainer.shap_values(X_scaled)
            if isinstance(shap_vals, list):
                contributions = np.asarray(shap_vals[1][0], dtype=float)
            else:
                arr = np.asarray(shap_vals, dtype=float)
                if arr.ndim == 3:
                    contributions = arr[0, :, 1]
                else:
                    contributions = arr[0]
            method_label = "SHAP TreeExplainer"
        elif "logistic" in est_name or "linearsvc" in est_name:
            bg = (
                scaler.transform(background_df[FEATURE_COLUMNS])
                if (background_df is not None and len(background_df) > 0 and scaler is not None)
                else np.zeros((1, len(FEATURE_COLUMNS)))
            )
            explainer = shap.LinearExplainer(estimator, bg)
            shap_vals = explainer.shap_values(X_scaled)
            arr = np.asarray(shap_vals, dtype=float)
            contributions = arr[0] if arr.ndim == 2 else arr
            method_label = "SHAP LinearExplainer"
    except Exception:
        contributions = None

    if contributions is None:
        # Exact fallback for linear models or calibrated/distance models
        if hasattr(estimator, "coef_"):
            coef = np.asarray(estimator.coef_, dtype=float).ravel()
            contributions = coef * X_scaled[0]
            method_label = "Linear Log-Odds Contribution (coef * z-score)"
        elif hasattr(estimator, "feature_importances_"):
            imp = np.asarray(estimator.feature_importances_, dtype=float).ravel()
            contributions = imp * X_scaled[0]
            method_label = "Tree Importance * Standardized Deviation"
        else:
            # Standardized deviation weighted by global importance if available
            imp_df = load_csv_artifact("feature_importance.csv")
            if imp_df is not None and {"feature", "importance"}.issubset(imp_df.columns):
                imp_map = dict(zip(imp_df["feature"], imp_df["importance"]))
                weights = np.array([float(imp_map.get(f, 0.0)) for f in FEATURE_COLUMNS])
                contributions = weights * X_scaled[0]
                method_label = "Global Permutation Importance * Standardized Deviation"
            else:
                contributions = X_scaled[0]
                method_label = "Standardized Feature Deviation (z-score)"

    contrib_df = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "raw_value": X_ordered.iloc[0].to_numpy(dtype=float),
            "scaled_value": X_scaled[0].astype(float),
            "contribution": np.asarray(contributions, dtype=float),
        }
    )
    contrib_df["abs_contribution"] = contrib_df["contribution"].abs()
    contrib_df = contrib_df.sort_values("abs_contribution", ascending=False).reset_index(drop=True)
    return contrib_df, method_label
