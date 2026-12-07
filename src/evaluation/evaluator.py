"""
src/evaluation/evaluator.py
---------------------------
Comprehensive Imbalanced Classification Evaluation, Threshold Trade-Off Analysis,
Legacy Rule Benchmarking, and Financial Business Impact Assessment.
"""

import json
import os
from typing import Any, Dict, Optional, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.utils.logger import get_logger

logger = get_logger("evaluator")


def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class ModelEvaluator:
    """Evaluates the final model on untouched test data and computes financial impact."""

    def __init__(self, config_path: str = "config/config.yaml"):
        self.config = load_config(config_path)
        self.artifact_dir = self.config["models"]["artifact_dir"]
        self.evaluation_dir = self.config["models"]["evaluation_dir"]
        self.reports_dir = self.config["models"].get("reports_dir", "artifacts/reports")
        self.saved_model_path = os.path.join(
            self.artifact_dir, self.config["models"]["saved_model"]
        )
        os.makedirs(self.evaluation_dir, exist_ok=True)
        os.makedirs(self.reports_dir, exist_ok=True)

    def load_model(self) -> Any:
        if not os.path.exists(self.saved_model_path):
            raise FileNotFoundError(f"Tuned model not found at {self.saved_model_path}")
        return joblib.load(self.saved_model_path)

    def _load_oof_threshold(self) -> Tuple[Optional[float], str]:
        summary_path = os.path.join(self.reports_dir, "tuning_summary.json")
        if os.path.exists(summary_path):
            with open(summary_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return float(data.get("oof_best_threshold", 0.5)), str(data.get("model_name", "BestModel"))
        return None, "BestModel"

    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: pd.Series,
        raw_test_df: Optional[pd.DataFrame] = None,
        review_cost_per_alert: float = 15.0,
    ) -> Dict[str, Any]:
        """Evaluate tuned model on held-out test set and generate plots + business impact."""
        model = self.load_model()
        logger.info("Evaluating final model on held-out test dataset...")

        y_true = np.asarray(y_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        oof_threshold, model_name = self._load_oof_threshold()
        if oof_threshold is not None:
            best_threshold = oof_threshold
            threshold_source = "Stratified OOF Validation (zero test leakage)"
        else:
            best_threshold, _ = self.optimize_threshold(y_true, y_prob)
            threshold_source = "Test PR-curve fallback"

        y_pred_default = (y_prob >= 0.5).astype(int)
        y_pred_opt = (y_prob >= best_threshold).astype(int)

        metrics_default = self._calculate_metrics(y_true, y_pred_default, y_prob)
        metrics_opt = self._calculate_metrics(y_true, y_pred_opt, y_prob)

        cm_default = confusion_matrix(y_true, y_pred_default)
        cm_opt = confusion_matrix(y_true, y_pred_opt)

        # Threshold trade-off curve (0.05 to 0.99)
        thresh_df = self._compute_threshold_sweep(y_true, y_prob)
        thresh_df.to_csv(os.path.join(self.evaluation_dir, "threshold_analysis.csv"), index=False)

        # Save plots
        self.plot_roc_curve(y_true, y_prob)
        self.plot_precision_recall_curve(y_true, y_prob, best_threshold)
        self.plot_confusion_matrix(
            cm_opt,
            f"Confusion Matrix (Tuned Threshold = {best_threshold:.3f})",
            "cm_optimized.png",
        )
        self.plot_confusion_matrix(
            cm_default,
            "Confusion Matrix (Default Threshold = 0.500)",
            "cm_default.png",
        )
        self.plot_threshold_tradeoff(thresh_df, best_threshold)

        # Business financial impact & legacy rule benchmark
        business_impact: Dict[str, Any] = {}
        legacy_benchmark: Dict[str, Any] = {}

        if raw_test_df is not None and "amount" in raw_test_df.columns:
            amounts = raw_test_df["amount"].astype(np.float64).values
            tp_mask = (y_true == 1) & (y_pred_opt == 1)
            fn_mask = (y_true == 1) & (y_pred_opt == 0)
            fp_mask = (y_true == 0) & (y_pred_opt == 1)

            prevented_amt = float(amounts[tp_mask].sum())
            missed_amt = float(amounts[fn_mask].sum())
            total_fraud_amt = float(amounts[y_true == 1].sum())
            fp_review_cost = float(int(fp_mask.sum()) * review_cost_per_alert)

            business_impact = {
                "test_total_fraud_exposure": total_fraud_amt,
                "fraud_dollars_prevented": prevented_amt,
                "fraud_dollars_missed": missed_amt,
                "dollars_saved_pct": round(prevented_amt / max(total_fraud_amt, 1.0) * 100, 2),
                "false_positive_alerts": int(fp_mask.sum()),
                "false_negative_misses": int(fn_mask.sum()),
                "assumed_review_cost_per_fp": review_cost_per_alert,
                "estimated_fp_review_cost": fp_review_cost,
                "net_financial_benefit": prevented_amt - fp_review_cost,
            }

            if "isFlaggedFraud" in raw_test_df.columns:
                leg_pred = raw_test_df["isFlaggedFraud"].astype(int).values
                legacy_benchmark = {
                    "precision": float(precision_score(y_true, leg_pred, zero_division=0)),
                    "recall": float(recall_score(y_true, leg_pred, zero_division=0)),
                    "f1": float(f1_score(y_true, leg_pred, zero_division=0)),
                    "caught_count": int(((y_true == 1) & (leg_pred == 1)).sum()),
                    "missed_count": int(((y_true == 1) & (leg_pred == 0)).sum()),
                }

        report = {
            "model_name": model_name,
            "best_threshold": float(best_threshold),
            "threshold_selection_method": threshold_source,
            "metrics_at_0.5": metrics_default,
            "metrics_at_opt": metrics_opt,
            "confusion_matrix_0.5": {
                "tn": int(cm_default[0, 0]),
                "fp": int(cm_default[0, 1]),
                "fn": int(cm_default[1, 0]),
                "tp": int(cm_default[1, 1]),
            },
            "confusion_matrix_opt": {
                "tn": int(cm_opt[0, 0]),
                "fp": int(cm_opt[0, 1]),
                "fn": int(cm_opt[1, 0]),
                "tp": int(cm_opt[1, 1]),
            },
            "business_impact": business_impact,
            "legacy_rule_benchmark": legacy_benchmark,
        }

        metrics_path = os.path.join(self.evaluation_dir, "evaluation_metrics.json")
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=4)
        logger.info(f"Evaluation metrics saved to {metrics_path}")

        return report

    def _calculate_metrics(
        self, y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray
    ) -> Dict[str, float]:
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_true, y_prob)),
            "pr_auc": float(average_precision_score(y_true, y_prob)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "mcc": float(matthews_corrcoef(y_true, y_pred)),
        }

    def _compute_threshold_sweep(self, y_true: np.ndarray, y_prob: np.ndarray) -> pd.DataFrame:
        thresholds = np.round(np.linspace(0.05, 0.99, 48), 3)
        rows = []
        for t in thresholds:
            y_p = (y_prob >= t).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, y_p).ravel()
            rows.append(
                {
                    "Threshold": float(t),
                    "Precision": float(precision_score(y_true, y_p, zero_division=0)),
                    "Recall": float(recall_score(y_true, y_p, zero_division=0)),
                    "F1_Score": float(f1_score(y_true, y_p, zero_division=0)),
                    "TP": int(tp),
                    "FP": int(fp),
                    "FN": int(fn),
                    "TN": int(tn),
                }
            )
        return pd.DataFrame(rows)

    def optimize_threshold(
        self, y_true: np.ndarray, y_prob: np.ndarray
    ) -> Tuple[float, float]:
        precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
        f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-10)
        best_idx = int(np.argmax(f1_scores))
        return float(thresholds[best_idx]), float(f1_scores[best_idx])

    def plot_roc_curve(self, y_true: np.ndarray, y_prob: np.ndarray) -> None:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = roc_auc_score(y_true, y_prob)

        plt.figure(figsize=(7.5, 5.5))
        plt.plot(fpr, tpr, color="#f59e0b", lw=2.2, label=f"ROC Curve (AUC = {roc_auc:.4f})")
        plt.plot([0, 1], [0, 1], color="#64748b", lw=1.5, linestyle="--", label="Random Classifier")
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate (Recall)")
        plt.title("Receiver Operating Characteristic (ROC) Curve", fontweight="bold")
        plt.legend(loc="lower right")
        plt.grid(alpha=0.25)
        plt.savefig(os.path.join(self.evaluation_dir, "roc_curve.png"), dpi=220, bbox_inches="tight")
        plt.close()

    def plot_precision_recall_curve(
        self, y_true: np.ndarray, y_prob: np.ndarray, opt_threshold: float
    ) -> None:
        precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
        pr_auc = average_precision_score(y_true, y_prob)

        plt.figure(figsize=(7.5, 5.5))
        plt.plot(recall, precision, color="#3b82f6", lw=2.2, label=f"PR Curve (AP = {pr_auc:.4f})")
        if len(thresholds) > 0:
            opt_idx = int(np.argmin(np.abs(thresholds - opt_threshold)))
            plt.plot(
                recall[opt_idx],
                precision[opt_idx],
                "o",
                color="#ef4444",
                markersize=9,
                label=f"Selected Threshold ({opt_threshold:.3f})",
            )
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall Curve (Imbalanced Evaluation)", fontweight="bold")
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.legend(loc="lower left")
        plt.grid(alpha=0.25)
        plt.savefig(
            os.path.join(self.evaluation_dir, "precision_recall_curve.png"),
            dpi=220,
            bbox_inches="tight",
        )
        plt.close()

    def plot_confusion_matrix(self, cm: np.ndarray, title: str, filename: str) -> None:
        plt.figure(figsize=(5.5, 4.5))
        sns.heatmap(
            cm,
            annot=True,
            fmt=",d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Legit (0)", "Fraud (1)"],
            yticklabels=["Legit (0)", "Fraud (1)"],
        )
        plt.ylabel("Actual Class")
        plt.xlabel("Predicted Class")
        plt.title(title, fontweight="bold")
        plt.savefig(os.path.join(self.evaluation_dir, filename), dpi=220, bbox_inches="tight")
        plt.close()

    def plot_threshold_tradeoff(self, thresh_df: pd.DataFrame, opt_threshold: float) -> None:
        plt.figure(figsize=(8.5, 5))
        plt.plot(thresh_df["Threshold"], thresh_df["Precision"], label="Precision", color="#22c55e", lw=2)
        plt.plot(thresh_df["Threshold"], thresh_df["Recall"], label="Recall", color="#3b82f6", lw=2)
        plt.plot(thresh_df["Threshold"], thresh_df["F1_Score"], label="F1-Score", color="#f59e0b", lw=2.3)
        plt.axvline(opt_threshold, color="#ef4444", linestyle="--", lw=1.8, label=f"Selected ({opt_threshold:.3f})")
        plt.xlabel("Classification Threshold")
        plt.ylabel("Score")
        plt.title("Precision / Recall / F1 Trade-Off Across Classification Thresholds", fontweight="bold")
        plt.legend()
        plt.grid(alpha=0.25)
        plt.savefig(
            os.path.join(self.evaluation_dir, "threshold_tradeoff.png"),
            dpi=220,
            bbox_inches="tight",
        )
        plt.close()
