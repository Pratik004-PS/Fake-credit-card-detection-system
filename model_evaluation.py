"""
model_evaluation.py
-------------------
Comprehensive evaluation, threshold analysis, feature importance, and
model selection module for imbalanced credit card fraud detection.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from utils.helpers import (
    FEATURE_COLUMNS,
    ensure_models_dir,
    save_json_artifact,
    unwrap_final_estimator,
)


def _downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 150) -> tuple[list[float], list[float]]:
    """Downsample curve coordinates uniformly for lightweight JSON storage."""
    if len(x) <= max_points:
        return [round(float(v), 5) for v in x], [round(float(v), 5) for v in y]
    idx = np.linspace(0, len(x) - 1, max_points, dtype=int)
    return [round(float(x[i]), 5) for i in idx], [round(float(y[i]), 5) for i in idx]


def _predict_scores(model: Any, X: np.ndarray) -> np.ndarray:
    """Return continuous probability/risk scores for positive class (Class=1)."""
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X)[:, 1], dtype=float)
    if hasattr(model, "decision_function"):
        raw = np.asarray(model.decision_function(X), dtype=float)
        return 1.0 / (1.0 + np.exp(-np.clip(raw, -50, 50)))
    return np.asarray(model.predict(X), dtype=float)


def compute_threshold_sweep(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    model_name: str,
) -> list[dict[str, Any]]:
    """Evaluate precision, recall, F1, and alert counts across probability thresholds."""
    rows: list[dict[str, Any]] = []
    for thr in np.round(np.arange(0.05, 0.96, 0.05), 2):
        y_pred = (y_prob >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        rows.append(
            {
                "model": model_name,
                "threshold": float(thr),
                "accuracy": round(float(accuracy_score(y_true, y_pred)), 5),
                "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 5),
                "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 5),
                "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 5),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "tn": int(tn),
            }
        )
    return rows


def evaluate_single_model(
    model_name: str,
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    cv_summary: dict[str, float] | None = None,
    train_seconds: float = 0.0,
) -> dict[str, Any]:
    """Compute full held-out test evaluation metrics, curves, and reports for one model."""
    y_prob = _predict_scores(model, X_test)
    y_pred = (y_prob >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    pr_prec, pr_rec, _ = precision_recall_curve(y_test, y_prob)

    roc_fpr, roc_tpr = _downsample_curve(fpr, tpr)
    pr_recall_ds, pr_precision_ds = _downsample_curve(pr_rec[::-1], pr_prec[::-1])

    report_dict = classification_report(
        y_test,
        y_pred,
        target_names=["Genuine (0)", "Fraudulent (1)"],
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "model": model_name,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 5),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 5),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 5),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 5),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 5),
        "pr_auc": round(float(average_precision_score(y_test, y_prob)), 5),
        "train_seconds": round(float(train_seconds), 2),
        "cv_pr_auc_mean": round(float((cv_summary or {}).get("cv_pr_auc_mean", 0.0)), 5),
        "cv_recall_mean": round(float((cv_summary or {}).get("cv_recall_mean", 0.0)), 5),
        "cv_f1_mean": round(float((cv_summary or {}).get("cv_f1_mean", 0.0)), 5),
    }

    return {
        "metrics": metrics,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "classification_report": report_dict,
        "roc_curve": {"fpr": roc_fpr, "tpr": roc_tpr},
        "pr_curve": {"recall": pr_recall_ds, "precision": pr_precision_ds},
        "threshold_sweep": compute_threshold_sweep(y_test, y_prob, model_name),
    }


def compute_global_feature_importance(
    best_model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Compute global feature importance from the winning model using:
    1) Built-in feature_importances_ or |coef_| when exposed, plus
    2) Model-agnostic permutation importance (PR-AUC drop) on a stratified test subset,
    3) Mean |SHAP| when compatible with TreeExplainer / LinearExplainer.
    """
    estimator = unwrap_final_estimator(best_model)
    n_features = len(FEATURE_COLUMNS)

    # Native importance / coefficient magnitude
    native_imp = np.zeros(n_features, dtype=float)
    if hasattr(estimator, "feature_importances_"):
        native_imp = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        native_imp = np.abs(np.asarray(estimator.coef_, dtype=float).ravel())

    # Stratified subsample (max 8000 rows) for fast permutation importance & SHAP
    pos_idx = np.where(y_test == 1)[0]
    neg_idx = np.where(y_test == 0)[0]
    rng = np.random.default_rng(random_state)
    neg_sample = rng.choice(neg_idx, size=min(len(neg_idx), 7500), replace=False)
    sub_idx = np.concatenate([pos_idx, neg_sample])
    X_sub = X_test[sub_idx]
    y_sub = y_test[sub_idx]

    perm = permutation_importance(
        best_model,
        X_sub,
        y_sub,
        scoring="average_precision",
        n_repeats=3,
        random_state=random_state,
        n_jobs=-1,
    )
    perm_mean = np.maximum(perm.importances_mean, 0.0)

    shap_mean = np.zeros(n_features, dtype=float)
    try:
        import shap

        est_name = type(estimator).__name__.lower()
        if any(k in est_name for k in ["xgb", "forest", "tree", "boost"]):
            explainer = shap.TreeExplainer(estimator)
            vals = explainer.shap_values(X_sub[:2000])
            if isinstance(vals, list):
                arr = np.asarray(vals[1], dtype=float)
            else:
                arr = np.asarray(vals, dtype=float)
                if arr.ndim == 3:
                    arr = arr[:, :, 1]
            shap_mean = np.abs(arr).mean(axis=0)
    except (ImportError, TypeError, ValueError, RuntimeError, AttributeError):
        shap_mean = np.zeros(n_features, dtype=float)

    # Choose primary normalized importance
    primary = native_imp if native_imp.sum() > 0 else perm_mean
    if primary.sum() > 0:
        primary_norm = primary / primary.sum()
    else:
        primary_norm = np.ones(n_features) / n_features

    df_imp = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "importance": np.round(primary_norm, 6),
            "permutation_importance": np.round(perm_mean, 6),
            "mean_abs_shap": np.round(shap_mean, 6),
        }
    ).sort_values("importance", ascending=False).reset_index(drop=True)

    return df_imp


def select_best_model(evaluations: dict[str, dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    """
    Select the best classifier based on PR-AUC (primary metric for imbalanced fraud detection),
    breaking ties with F1-score and Fraud Recall.
    """
    ranked = sorted(
        evaluations.items(),
        key=lambda kv: (
            kv[1]["metrics"]["pr_auc"],
            kv[1]["metrics"]["f1_score"],
            kv[1]["metrics"]["recall"],
        ),
        reverse=True,
    )
    best_name, best_eval = ranked[0]
    return best_name, best_eval


def save_evaluation_artifacts(
    evaluations: dict[str, dict[str, Any]],
    best_model_name: str,
    best_model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    """Persist evaluation JSON, model comparison CSV, threshold CSV, and feature importance CSV."""
    out_dir = ensure_models_dir(models_dir)

    comparison_df = pd.DataFrame([ev["metrics"] for ev in evaluations.values()]).sort_values(
        by=["pr_auc", "f1_score", "recall"], ascending=False
    )
    comparison_df.to_csv(out_dir / "model_comparison.csv", index=False)

    all_thresholds: list[dict[str, Any]] = []
    for ev in evaluations.values():
        all_thresholds.extend(ev["threshold_sweep"])
    threshold_df = pd.DataFrame(all_thresholds)
    threshold_df.to_csv(out_dir / "threshold_analysis.csv", index=False)

    # Recommend optimal threshold for the best model (maximizing F1 while maintaining high recall)
    best_sweep = pd.DataFrame(evaluations[best_model_name]["threshold_sweep"])
    best_thr_row = best_sweep.sort_values(by=["f1_score", "recall"], ascending=False).iloc[0]
    recommended_threshold = float(best_thr_row["threshold"])

    imp_df = compute_global_feature_importance(best_model, X_test, y_test)
    imp_df.to_csv(out_dir / "feature_importance.csv", index=False)

    payload: dict[str, Any] = {
        "best_model": best_model_name,
        "selection_criterion": (
            "Ranked primarily by Held-Out Average Precision (PR-AUC), with F1-Score and Fraud Recall "
            "as tie-breakers—because Accuracy (>99.8% even for a trivial all-Genuine classifier) is misleading "
            "under extreme class imbalance."
        ),
        "recommended_threshold": recommended_threshold,
        "test_total": len(y_test),
        "test_genuine": int((y_test == 0).sum()),
        "test_fraud": int((y_test == 1).sum()),
        "models": evaluations,
    }
    save_json_artifact(payload, "evaluation_results.json", out_dir)
    return payload
