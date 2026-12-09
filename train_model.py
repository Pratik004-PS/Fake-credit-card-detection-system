"""
train_model.py
--------------
End-to-End reproducible Data Science training script for FraudShield AI.

Pipeline stages:
1. Data Collection & EDA artifact generation (eda.py)
2. Leakage-free Preprocessing: duplicate removal, IQR audit, stratified 80/20 split,
   train-only StandardScaler (saved to models/scaler.joblib)
3. Stratified Cross-Validation & Training of 6 ML classifiers:
   - Logistic Regression
   - Decision Tree
   - Random Forest
   - Support Vector Machine (Calibrated LinearSVC)
   - K-Nearest Neighbors
   - XGBoost
   Using imblearn Pipeline with SMOTE applied strictly inside training folds only.
4. Held-out Test Set Evaluation, Threshold Analysis, Feature Importance & Model Selection
5. Persistence of best_model.joblib and evaluation artifacts (never retrained on app startup)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from eda import run_eda
from model_evaluation import (
    evaluate_single_model,
    save_evaluation_artifacts,
    select_best_model,
)
from preprocessing import preprocess_dataset
from utils.helpers import (
    MODELS_DIR,
    ensure_models_dir,
    load_dataset,
)


def build_model_pipelines(random_state: int = 42, smote_ratio: float = 0.15) -> Dict[str, ImbPipeline]:
    """
    Construct imblearn Pipelines for all 6 candidate algorithms.
    SMOTE runs strictly inside fit/CV folds so zero synthetic data leaks into validation/test.
    """
    candidates = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            C=1.0,
            random_state=random_state,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8,
            min_samples_leaf=10,
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=120,
            max_depth=12,
            min_samples_leaf=4,
            n_jobs=-1,
            random_state=random_state,
        ),
        "Support Vector Machine": CalibratedClassifierCV(
            estimator=LinearSVC(C=1.0, max_iter=3000, random_state=random_state),
            cv=3,
            method="sigmoid",
        ),
        "K-Nearest Neighbors": KNeighborsClassifier(
            n_neighbors=5,
            weights="distance",
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="aucpr",
            n_jobs=-1,
            random_state=random_state,
        ),
    }

    pipelines: Dict[str, ImbPipeline] = {}
    for name, estimator in candidates.items():
        pipelines[name] = ImbPipeline(
            steps=[
                ("smote", SMOTE(sampling_strategy=smote_ratio, random_state=random_state)),
                ("classifier", estimator),
            ]
        )
    return pipelines


def train_and_evaluate(
    dataset_path: str | Path | None = None,
    models_dir: Path | None = None,
    cv_splits: int = 3,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Execute the full training, cross-validation, evaluation, and artifact saving workflow."""
    out_dir = ensure_models_dir(models_dir)

    print("[1/5] Loading European Credit Card Fraud Detection dataset...")
    df = load_dataset(dataset_path)
    if df is None:
        raise FileNotFoundError(
            "Dataset not found at data/creditcard.csv. Please place creditcard.csv inside data/ first."
        )

    print("[2/5] Running Exploratory Data Analysis & persisting summary artifacts...")
    run_eda(dataset_path=dataset_path, models_dir=out_dir)

    print("[3/5] Running leakage-free preprocessing (dedup, IQR audit, stratified split, train-only scaler)...")
    prep = preprocess_dataset(df, test_size=0.2, random_state=random_state, models_dir=out_dir)

    print(f"[4/5] Training & cross-validating 6 classifiers ({cv_splits}-fold Stratified CV)...")
    pipelines = build_model_pipelines(random_state=random_state)
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    scoring = {
        "pr_auc": "average_precision",
        "recall": "recall",
        "f1": "f1",
    }

    evaluations: Dict[str, Dict[str, Any]] = {}
    fitted_models: Dict[str, Any] = {}

    for name, pipe in pipelines.items():
        t0 = time.perf_counter()
        cv_scores = cross_validate(
            pipe,
            prep.X_train,
            prep.y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
        )
        pipe.fit(prep.X_train, prep.y_train)
        elapsed = time.perf_counter() - t0

        cv_summary = {
            "cv_pr_auc_mean": float(np.mean(cv_scores["test_pr_auc"])),
            "cv_recall_mean": float(np.mean(cv_scores["test_recall"])),
            "cv_f1_mean": float(np.mean(cv_scores["test_f1"])),
        }

        ev = evaluate_single_model(
            model_name=name,
            model=pipe,
            X_test=prep.X_test,
            y_test=prep.y_test,
            cv_summary=cv_summary,
            train_seconds=elapsed,
        )
        evaluations[name] = ev
        fitted_models[name] = pipe

        m = ev["metrics"]
        print(
            f"  - {name:<23} | PR-AUC: {m['pr_auc']:.4f} | ROC-AUC: {m['roc_auc']:.4f} | "
            f"Prec: {m['precision']:.4f} | Rec: {m['recall']:.4f} | F1: {m['f1_score']:.4f} | {elapsed:.1f}s"
        )

    print("[5/5] Selecting best model & saving Joblib + evaluation artifacts...")
    best_name, _ = select_best_model(evaluations)
    best_model = fitted_models[best_name]
    joblib.dump(best_model, out_dir / "best_model.joblib")

    payload = save_evaluation_artifacts(
        evaluations=evaluations,
        best_model_name=best_name,
        best_model=best_model,
        X_test=prep.X_test,
        y_test=prep.y_test,
        models_dir=out_dir,
    )

    print(
        f"\nSelected Best Model: {best_name} "
        f"(Test PR-AUC={evaluations[best_name]['metrics']['pr_auc']:.4f}, "
        f"Recommended Threshold={payload['recommended_threshold']:.2f})"
    )
    print(f"Artifacts saved in: {out_dir}")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train FraudShield AI models on creditcard.csv")
    parser.add_argument("--data", type=str, default=None, help="Optional path to creditcard.csv")
    parser.add_argument("--cv-splits", type=int, default=3, help="Stratified CV folds (default: 3)")
    args = parser.parse_args()
    train_and_evaluate(dataset_path=args.data, cv_splits=args.cv_splits)
