"""
src/models/trainer.py
---------------------
Leakage-free Multi-Model Training, Stratified Cross-Validation, and
Imbalance-Strategy Ablation module.

Selected Classifiers (justified for 300k+ tabular fraud transactions):
- Logistic Regression (linear baseline)
- Decision Tree (interpretable non-linear rule baseline)
- Random Forest (bagging ensemble)
- XGBoost, LightGBM, CatBoost (state-of-the-art GBDTs for imbalanced tabular data)
Note: Kernel SVM is intentionally excluded due to O(n^2)-O(n^3) training scaling.
"""

import json
import os
import time
from typing import Any, Dict, List, Tuple

import joblib
import mlflow
import numpy as np
import pandas as pd
import yaml
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.utils.logger import get_logger

logger = get_logger("trainer")


def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class ModelTrainer:
    """Trains, cross-validates (without leakage), and compares fraud classifiers."""

    def __init__(self, config_path: str = "config/config.yaml"):
        self.config = load_config(config_path)
        self.imbalance_strategy = self.config["models"]["imbalance_strategy"]
        self.cv_splits = self.config["models"].get("cv_splits", 5)
        self.random_state = self.config["data"]["random_state"]
        self.artifact_dir = self.config["models"]["artifact_dir"]
        self.evaluation_dir = self.config["models"]["evaluation_dir"]
        self.reports_dir = self.config["models"].get("reports_dir", "artifacts/reports")
        os.makedirs(self.artifact_dir, exist_ok=True)
        os.makedirs(self.evaluation_dir, exist_ok=True)
        os.makedirs(self.reports_dir, exist_ok=True)

        try:
            mlflow.set_tracking_uri(self.config["mlflow"]["tracking_uri"])
            mlflow.set_experiment(self.config["mlflow"]["experiment_name"])
            self.mlflow_enabled = True
        except Exception as exc:
            logger.warning(f"MLflow initialization skipped: {exc}")
            self.mlflow_enabled = False

    @staticmethod
    def get_class_weights(y: pd.Series | np.ndarray) -> Dict[int, float]:
        """Calculate inverse-frequency balanced class weights."""
        y_arr = np.asarray(y)
        neg_count = int((y_arr == 0).sum())
        pos_count = int((y_arr == 1).sum())
        total = len(y_arr)
        return {
            0: total / (2.0 * max(neg_count, 1)),
            1: total / (2.0 * max(pos_count, 1)),
        }

    def build_candidate_models(self, y_train: pd.Series | np.ndarray, strategy: str) -> Dict[str, Any]:
        """Instantiate justified baseline and ensemble classifiers."""
        weights = self.get_class_weights(y_train)
        scale_pos_weight = weights[1] / weights[0]
        use_weights = strategy == "class_weights"

        return {
            "Logistic Regression": LogisticRegression(
                max_iter=self.config["models"]["logistic_regression"]["max_iter"],
                solver=self.config["models"]["logistic_regression"]["solver"],
                class_weight="balanced" if use_weights else None,
                random_state=self.random_state,
            ),
            "Decision Tree": DecisionTreeClassifier(
                max_depth=self.config["models"].get("decision_tree", {}).get("max_depth", 10),
                min_samples_leaf=self.config["models"].get("decision_tree", {}).get("min_samples_leaf", 10),
                class_weight="balanced" if use_weights else None,
                random_state=self.random_state,
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=self.config["models"]["random_forest"]["n_estimators"],
                max_depth=self.config["models"]["random_forest"]["max_depth"],
                class_weight="balanced" if use_weights else None,
                n_jobs=self.config["models"]["random_forest"]["n_jobs"],
                random_state=self.random_state,
            ),
            "XGBoost": XGBClassifier(
                n_estimators=self.config["models"]["xgboost"]["n_estimators"],
                max_depth=self.config["models"]["xgboost"]["max_depth"],
                learning_rate=self.config["models"]["xgboost"]["learning_rate"],
                eval_metric=self.config["models"]["xgboost"]["eval_metric"],
                scale_pos_weight=scale_pos_weight if use_weights else 1.0,
                random_state=self.random_state,
                n_jobs=self.config["models"]["xgboost"]["n_jobs"],
            ),
            "LightGBM": LGBMClassifier(
                n_estimators=self.config["models"]["lightgbm"]["n_estimators"],
                max_depth=self.config["models"]["lightgbm"]["max_depth"],
                learning_rate=self.config["models"]["lightgbm"]["learning_rate"],
                class_weight="balanced" if use_weights else None,
                random_state=self.random_state,
                n_jobs=self.config["models"]["lightgbm"]["n_jobs"],
                verbose=self.config["models"]["lightgbm"]["verbose"],
            ),
            "CatBoost": CatBoostClassifier(
                iterations=self.config["models"]["catboost"]["iterations"],
                depth=self.config["models"]["catboost"]["depth"],
                learning_rate=self.config["models"]["catboost"]["learning_rate"],
                auto_class_weights="Balanced" if use_weights else None,
                random_state=self.random_state,
                verbose=self.config["models"]["catboost"]["verbose"],
            ),
        }

    def wrap_with_sampler(self, estimator: Any, strategy: str) -> Any:
        """
        Wrap classifier in an imblearn Pipeline so SMOTE / RUS happens
        strictly inside each CV training fold (zero validation leakage).
        """
        if strategy == "smote":
            sampler = SMOTE(random_state=self.random_state)
            return ImbPipeline(steps=[("sampler", sampler), ("clf", clone(estimator))])
        if strategy == "rus":
            sampler = RandomUnderSampler(random_state=self.random_state)
            return ImbPipeline(steps=[("sampler", sampler), ("clf", clone(estimator))])
        return clone(estimator)

    def _cross_validate_model(
        self,
        estimator: Any,
        X_train: np.ndarray,
        y_train: np.ndarray,
        strategy: str,
    ) -> Dict[str, float]:
        """Run leakage-free Stratified K-Fold CV on training data."""
        skf = StratifiedKFold(n_splits=self.cv_splits, shuffle=True, random_state=self.random_state)
        metrics_folds: Dict[str, List[float]] = {
            "precision": [],
            "recall": [],
            "f1": [],
            "roc_auc": [],
            "pr_auc": [],
        }

        for tr_idx, val_idx in skf.split(X_train, y_train):
            pipe = self.wrap_with_sampler(estimator, strategy)
            pipe.fit(X_train[tr_idx], y_train[tr_idx])
            y_val_pred = pipe.predict(X_train[val_idx])
            y_val_prob = pipe.predict_proba(X_train[val_idx])[:, 1]

            metrics_folds["precision"].append(float(precision_score(y_train[val_idx], y_val_pred, zero_division=0)))
            metrics_folds["recall"].append(float(recall_score(y_train[val_idx], y_val_pred, zero_division=0)))
            metrics_folds["f1"].append(float(f1_score(y_train[val_idx], y_val_pred, zero_division=0)))
            metrics_folds["roc_auc"].append(float(roc_auc_score(y_train[val_idx], y_val_prob)))
            metrics_folds["pr_auc"].append(float(average_precision_score(y_train[val_idx], y_val_prob)))

        return {
            "CV_Precision_Mean": float(np.mean(metrics_folds["precision"])),
            "CV_Precision_Std": float(np.std(metrics_folds["precision"])),
            "CV_Recall_Mean": float(np.mean(metrics_folds["recall"])),
            "CV_Recall_Std": float(np.std(metrics_folds["recall"])),
            "CV_F1_Mean": float(np.mean(metrics_folds["f1"])),
            "CV_F1_Std": float(np.std(metrics_folds["f1"])),
            "CV_ROC_AUC_Mean": float(np.mean(metrics_folds["roc_auc"])),
            "CV_PR_AUC_Mean": float(np.mean(metrics_folds["pr_auc"])),
            "CV_PR_AUC_Std": float(np.std(metrics_folds["pr_auc"])),
        }

    def run_imbalance_ablation(
        self, X_train: np.ndarray, y_train: pd.Series, X_test: np.ndarray, y_test: pd.Series
    ) -> pd.DataFrame:
        """
        Compare Original vs. Class Weights vs. SMOTE (inside pipeline) using XGBoost
        to empirically justify imbalance strategy selection.
        """
        logger.info("Running imbalance handling ablation (Original vs Class Weights vs SMOTE)...")
        y_tr_arr = np.asarray(y_train)
        y_te_arr = np.asarray(y_test)
        rows = []
        for strat in ["original", "class_weights", "smote"]:
            xgb = self.build_candidate_models(y_tr_arr, strat)["XGBoost"]
            cv_stats = self._cross_validate_model(xgb, X_train, y_tr_arr, strat)
            full_pipe = self.wrap_with_sampler(xgb, strat)
            full_pipe.fit(X_train, y_tr_arr)
            y_prob = full_pipe.predict_proba(X_test)[:, 1]
            y_pred = full_pipe.predict(X_test)
            rows.append(
                {
                    "Strategy": strat,
                    "CV_PR_AUC_Mean": round(cv_stats["CV_PR_AUC_Mean"], 5),
                    "CV_F1_Mean": round(cv_stats["CV_F1_Mean"], 5),
                    "Test_Precision": round(float(precision_score(y_te_arr, y_pred, zero_division=0)), 5),
                    "Test_Recall": round(float(recall_score(y_te_arr, y_pred, zero_division=0)), 5),
                    "Test_F1": round(float(f1_score(y_te_arr, y_pred, zero_division=0)), 5),
                    "Test_PR_AUC": round(float(average_precision_score(y_te_arr, y_prob)), 5),
                }
            )
        ablation_df = pd.DataFrame(rows)
        ablation_path = os.path.join(self.reports_dir, "imbalance_comparison.csv")
        ablation_df.to_csv(ablation_path, index=False)
        logger.info(f"Imbalance strategy comparison saved to {ablation_path}")
        return ablation_df

    def train_baseline_models(
        self,
        X_train: np.ndarray,
        y_train: pd.Series,
        X_test: np.ndarray,
        y_test: pd.Series,
        feature_names: List[str],
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Cross-validate and evaluate all selected classifiers.
        Returns (test_comparison_df, cv_results_df).
        """
        y_tr_arr = np.asarray(y_train)
        y_te_arr = np.asarray(y_test)
        models = self.build_candidate_models(y_tr_arr, self.imbalance_strategy)

        test_results: List[Dict[str, Any]] = []
        cv_results: List[Dict[str, Any]] = []

        for name, base_estimator in models.items():
            logger.info(f"Cross-validating and training: {name} (strategy={self.imbalance_strategy})...")
            t0 = time.perf_counter()

            cv_stats = self._cross_validate_model(
                base_estimator, X_train, y_tr_arr, self.imbalance_strategy
            )

            fitted_pipe = self.wrap_with_sampler(base_estimator, self.imbalance_strategy)
            fitted_pipe.fit(X_train, y_tr_arr)
            fit_seconds = time.perf_counter() - t0

            y_pred = fitted_pipe.predict(X_test)
            y_prob = fitted_pipe.predict_proba(X_test)[:, 1]

            acc = float(accuracy_score(y_te_arr, y_pred))
            prec = float(precision_score(y_te_arr, y_pred, zero_division=0))
            rec = float(recall_score(y_te_arr, y_pred, zero_division=0))
            f1 = float(f1_score(y_te_arr, y_pred, zero_division=0))
            roc_auc = float(roc_auc_score(y_te_arr, y_prob))
            pr_auc = float(average_precision_score(y_te_arr, y_prob))
            bal_acc = float(balanced_accuracy_score(y_te_arr, y_pred))
            mcc = float(matthews_corrcoef(y_te_arr, y_pred))

            test_results.append(
                {
                    "Model": name,
                    "Accuracy": acc,
                    "Precision": prec,
                    "Recall": rec,
                    "F1-Score": f1,
                    "ROC-AUC": roc_auc,
                    "PR-AUC": pr_auc,
                    "Balanced_Accuracy": bal_acc,
                    "MCC": mcc,
                    "Train_Time_Sec": round(fit_seconds, 2),
                }
            )
            cv_results.append({"Model": name, **cv_stats})

            model_path = os.path.join(
                self.artifact_dir, f"{name.lower().replace(' ', '_')}.joblib"
            )
            joblib.dump(fitted_pipe, model_path)

            if self.mlflow_enabled:
                try:
                    with mlflow.start_run(run_name=f"baseline_{name.lower().replace(' ', '_')}"):
                        mlflow.log_param("imbalance_strategy", self.imbalance_strategy)
                        mlflow.log_metrics(
                            {
                                "cv_pr_auc_mean": cv_stats["CV_PR_AUC_Mean"],
                                "cv_f1_mean": cv_stats["CV_F1_Mean"],
                                "test_f1": f1,
                                "test_pr_auc": pr_auc,
                                "test_roc_auc": roc_auc,
                                "test_recall": rec,
                                "test_precision": prec,
                            }
                        )
                except Exception as exc:
                    logger.warning(f"MLflow logging skipped for {name}: {exc}")

            logger.info(
                f"{name} | CV PR-AUC: {cv_stats['CV_PR_AUC_Mean']:.4f} | "
                f"Test PR-AUC: {pr_auc:.4f}, F1: {f1:.4f}, Recall: {rec:.4f}, Prec: {prec:.4f}"
            )

        comparison_df = (
            pd.DataFrame(test_results)
            .sort_values(by=["PR-AUC", "F1-Score"], ascending=False)
            .reset_index(drop=True)
        )
        cv_df = (
            pd.DataFrame(cv_results)
            .sort_values(by=["CV_F1_Mean", "CV_PR_AUC_Mean"], ascending=False)
            .reset_index(drop=True)
        )

        comp_path = os.path.join(self.evaluation_dir, "model_comparison.csv")
        cv_path = os.path.join(self.evaluation_dir, "cv_results.csv")
        comparison_df.to_csv(comp_path, index=False)
        cv_df.to_csv(cv_path, index=False)

        rationale = {
            "selected_models": [
                "Logistic Regression: Fast linear benchmark highlighting non-linear boundaries in financial fraud.",
                "Decision Tree: Interpretable rule baseline demonstrating single-tree splits on balance errors.",
                "Random Forest: Parallel bagging ensemble capturing feature interactions without overfitting.",
                "XGBoost: Regularized gradient boosting excelling on sparse/imbalanced tabular signals.",
                "LightGBM: Histogram-based GBDT offering fast training on 300k–6M+ rows.",
                "CatBoost: Symmetric oblivious-tree boosting strong on numerical-categorical interactions.",
            ],
            "excluded_models": {
                "Support Vector Machine (RBF Kernel)": (
                    "Excluded intentionally because kernel SVM scales O(n^2) to O(n^3) in training sample count "
                    "(prohibitive on 300k–6.36M transactions), lacks native probability calibration without Platt scaling overhead, "
                    "and cannot use fast TreeSHAP."
                )
            },
            "selection_objective": "Stratified 5-Fold CV F1-Score (balancing Precision & Recall on imbalanced fraud) with CV PR-AUC as tie-breaker.",
        }
        with open(os.path.join(self.reports_dir, "model_selection_rationale.json"), "w", encoding="utf-8") as f:
            json.dump(rationale, f, indent=2)

        logger.info(f"Saved model comparison to {comp_path} and CV results to {cv_path}")
        return comparison_df, cv_df

    def get_best_model_name(self, cv_df: pd.DataFrame) -> str:
        """Select top-performing candidate based on Stratified CV F1-Score (tie-break CV PR-AUC)."""
        best_model = str(cv_df.iloc[0]["Model"])
        logger.info(f"Top candidate by CV F1-Score: {best_model}")
        return best_model
