"""
src/models/tune.py
------------------
Leakage-free Hyperparameter Optimization (Optuna + Stratified K-Fold CV)
and Out-of-Fold (OOF) Classification Threshold Tuning.
"""

import json
import os
from typing import Any, Dict, Tuple

import joblib
import mlflow
import numpy as np
import optuna
import pandas as pd
import yaml
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from xgboost import XGBClassifier

from src.models.trainer import ModelTrainer
from src.utils.logger import get_logger

logger = get_logger("tune")
optuna.logging.set_verbosity(optuna.logging.WARNING)


def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class ModelTuner:
    """Optimizes hyperparameters via Stratified CV PR-AUC and selects OOF decision threshold."""

    def __init__(self, config_path: str = "config/config.yaml"):
        self.config = load_config(config_path)
        self.artifact_dir = self.config["models"]["artifact_dir"]
        self.evaluation_dir = self.config["models"]["evaluation_dir"]
        self.reports_dir = self.config["models"].get("reports_dir", "artifacts/reports")
        self.cv_splits = self.config["models"].get("cv_splits", 5)
        self.random_state = self.config["data"]["random_state"]
        os.makedirs(self.artifact_dir, exist_ok=True)
        os.makedirs(self.evaluation_dir, exist_ok=True)
        os.makedirs(self.reports_dir, exist_ok=True)

        try:
            mlflow.set_tracking_uri(self.config["mlflow"]["tracking_uri"])
            mlflow.set_experiment(self.config["mlflow"]["experiment_name"])
            self.mlflow_enabled = True
        except Exception:
            self.mlflow_enabled = False

    def get_best_baseline_name(self) -> str:
        """Read Stratified CV results (preferred) or comparison table to select best candidate."""
        cv_path = os.path.join(self.evaluation_dir, "cv_results.csv")
        if os.path.exists(cv_path):
            df = pd.read_csv(cv_path)
            return str(df.iloc[0]["Model"])
        comp_path = os.path.join(self.evaluation_dir, "model_comparison.csv")
        if os.path.exists(comp_path):
            df = pd.read_csv(comp_path)
            return str(df.iloc[0]["Model"])
        logger.warning("No CV or comparison file found; defaulting tuner to XGBoost.")
        return "XGBoost"

    def _build_estimator(
        self, model_name: str, params: Dict[str, Any], strategy: str, scale_pos_weight: float
    ) -> Any:
        p = params.copy()
        p["random_state"] = self.random_state
        use_weights = strategy == "class_weights"

        if model_name == "XGBoost":
            p["eval_metric"] = "logloss"
            p["n_jobs"] = -1
            if use_weights:
                p["scale_pos_weight"] = scale_pos_weight
            return XGBClassifier(**p)
        if model_name == "LightGBM":
            p["n_jobs"] = -1
            p["verbose"] = -1
            if use_weights:
                p["class_weight"] = "balanced"
            return LGBMClassifier(**p)
        if model_name == "CatBoost":
            p["verbose"] = 0
            if use_weights:
                p["auto_class_weights"] = "Balanced"
            return CatBoostClassifier(**p)

        p["n_jobs"] = -1
        if use_weights:
            p["class_weight"] = "balanced"
        return RandomForestClassifier(**p)

    def tune_model(
        self,
        X_train: np.ndarray,
        y_train: pd.Series,
        model_name: str,
        n_trials: int = 12,
    ) -> Dict[str, Any]:
        """Run Optuna search optimizing Stratified CV PR-AUC without fold leakage."""
        logger.info(f"Tuning {model_name} with {n_trials} Optuna trials ({self.cv_splits}-fold Stratified CV)...")
        trainer = ModelTrainer()
        strategy = trainer.imbalance_strategy
        y_tr_arr = np.asarray(y_train)
        weights = trainer.get_class_weights(y_tr_arr)
        scale_pos_weight = weights[1] / weights[0]

        skf = StratifiedKFold(n_splits=self.cv_splits, shuffle=True, random_state=self.random_state)

        def objective(trial: optuna.Trial) -> float:
            if model_name == "XGBoost":
                params = {
                    "n_estimators": trial.suggest_int("n_estimators", 120, 350),
                    "max_depth": trial.suggest_int("max_depth", 3, 8),
                    "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
                    "subsample": trial.suggest_float("subsample", 0.7, 1.0),
                    "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
                    "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                }
            elif model_name == "LightGBM":
                params = {
                    "n_estimators": trial.suggest_int("n_estimators", 120, 350),
                    "max_depth": trial.suggest_int("max_depth", 3, 8),
                    "num_leaves": trial.suggest_int("num_leaves", 15, 127),
                    "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
                    "subsample": trial.suggest_float("subsample", 0.7, 1.0),
                }
            elif model_name == "CatBoost":
                params = {
                    "iterations": trial.suggest_int("iterations", 120, 350),
                    "depth": trial.suggest_int("depth", 4, 8),
                    "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
                    "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
                }
            else:
                params = {
                    "n_estimators": trial.suggest_int("n_estimators", 80, 200),
                    "max_depth": trial.suggest_int("max_depth", 6, 16),
                    "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 15),
                }

            base_est = self._build_estimator(model_name, params, strategy, scale_pos_weight)
            scores = []
            for tr_idx, val_idx in skf.split(X_train, y_tr_arr):
                pipe = trainer.wrap_with_sampler(base_est, strategy)
                pipe.fit(X_train[tr_idx], y_tr_arr[tr_idx])
                y_val_prob = pipe.predict_proba(X_train[val_idx])[:, 1]
                scores.append(float(average_precision_score(y_tr_arr[val_idx], y_val_prob)))
            return float(np.mean(scores))

        sampler = optuna.samplers.TPESampler(seed=self.random_state)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.optimize(objective, n_trials=n_trials)

        logger.info(f"Optuna tuning complete. Best CV PR-AUC: {study.best_value:.5f}")
        logger.info(f"Best parameters: {study.best_params}")

        return {
            "model_name": model_name,
            "best_params": study.best_params,
            "best_cv_pr_auc": float(study.best_value),
        }

    def find_oof_optimal_threshold(
        self, X_train: np.ndarray, y_train: pd.Series, model_name: str, best_params: Dict[str, Any]
    ) -> Tuple[float, float]:
        """
        Compute out-of-fold validation probabilities on X_train and select the threshold
        maximizing F1-score without ever touching X_test.
        """
        trainer = ModelTrainer()
        strategy = trainer.imbalance_strategy
        y_tr_arr = np.asarray(y_train)
        weights = trainer.get_class_weights(y_tr_arr)
        scale_pos_weight = weights[1] / weights[0]

        base_est = self._build_estimator(model_name, best_params, strategy, scale_pos_weight)
        pipe = trainer.wrap_with_sampler(base_est, strategy)

        skf = StratifiedKFold(n_splits=self.cv_splits, shuffle=True, random_state=self.random_state)
        oof_probs = cross_val_predict(
            pipe, X_train, y_tr_arr, cv=skf, method="predict_proba", n_jobs=-1
        )[:, 1]

        precisions, recalls, thresholds = precision_recall_curve(y_tr_arr, oof_probs)
        f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-10)
        best_idx = int(np.argmax(f1_scores))
        best_thresh = float(thresholds[best_idx])
        best_f1 = float(f1_scores[best_idx])

        logger.info(
            f"OOF Threshold Optimization -> Best Threshold: {best_thresh:.4f} (OOF F1: {best_f1:.4f})"
        )
        return best_thresh, best_f1

    def train_final_model(
        self, X_train: np.ndarray, y_train: pd.Series, tune_results: Dict[str, Any]
    ) -> Any:
        """Fit final tuned estimator on full X_train, determine OOF threshold, and persist."""
        model_name = tune_results["model_name"]
        best_params = tune_results["best_params"]

        oof_thresh, oof_f1 = self.find_oof_optimal_threshold(
            X_train, y_train, model_name, best_params
        )

        trainer = ModelTrainer()
        strategy = trainer.imbalance_strategy
        y_tr_arr = np.asarray(y_train)
        weights = trainer.get_class_weights(y_tr_arr)
        scale_pos_weight = weights[1] / weights[0]

        base_est = self._build_estimator(model_name, best_params, strategy, scale_pos_weight)
        final_model = trainer.wrap_with_sampler(base_est, strategy)
        final_model.fit(X_train, y_tr_arr)

        model_path = os.path.join(self.artifact_dir, self.config["models"]["saved_model"])
        joblib.dump(final_model, model_path)
        logger.info(f"Final tuned model saved to {model_path}")

        summary = {
            "model_name": model_name,
            "imbalance_strategy": strategy,
            "best_params": best_params,
            "best_cv_pr_auc": tune_results["best_cv_pr_auc"],
            "oof_best_threshold": oof_thresh,
            "oof_best_f1": oof_f1,
        }
        with open(os.path.join(self.reports_dir, "tuning_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        if self.mlflow_enabled:
            try:
                with mlflow.start_run(run_name=f"tuned_{model_name.lower().replace(' ', '_')}"):
                    mlflow.log_params(best_params)
                    mlflow.log_metric("best_cv_pr_auc", tune_results["best_cv_pr_auc"])
                    mlflow.log_metric("oof_best_threshold", oof_thresh)
                    mlflow.log_metric("oof_best_f1", oof_f1)
            except Exception as exc:
                logger.warning(f"MLflow logging skipped for tuned model: {exc}")

        return final_model
