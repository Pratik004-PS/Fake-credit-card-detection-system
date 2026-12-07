"""
run_pipeline.py
---------------
End-to-End Data Science Pipeline Orchestrator:
1. Data Understanding & Full-Dataset Profiling
2. Data Cleaning & Anomaly Auditing
3. Exploratory Data Analysis (EDA) Plots & Interpretations
4. Feature Engineering, VIF Multicollinearity & Mutual Information Selection
5. Leakage-Free Preprocessing (Train/Test Split -> ColumnTransformer)
6. Imbalance Strategy Ablation & 6-Model Stratified 5-Fold CV Benchmarking
7. Optuna Hyperparameter Tuning & Out-of-Fold Threshold Optimization
8. Held-Out Test Evaluation, Business Impact & Legacy Rule Benchmark
9. Explainable AI (Global & Local SHAP)
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

from src.eda.eda_analyzer import EDAAnalyzer
from src.evaluation.evaluator import ModelEvaluator
from src.explainability.explain import FraudExplainer
from src.feature_engineering.feature_selector import FeatureSelectorAnalyzer
from src.feature_engineering.features import FeatureEngineer
from src.models.trainer import ModelTrainer
from src.models.tune import ModelTuner
from src.preprocessing.cleaner import DataCleaner
from src.preprocessing.data_loader import DataLoader
from src.preprocessing.data_understanding import DataProfiler
from src.preprocessing.preprocessor import DataPreprocessor
from src.utils.logger import get_logger

logger = get_logger("pipeline")


def run_end_to_end(n_tune_trials: int = 6, skip_baselines: bool = False) -> None:
    logger.info("=" * 70)
    logger.info("STARTING END-TO-END DATA SCIENCE FRAUD ANALYTICS PIPELINE")
    logger.info("=" * 70)

    # 1. Data Understanding & Full Profiling (reuse cached profile if already generated)
    reports_dir = "artifacts/reports"
    profile_path = os.path.join(reports_dir, "dataset_profile.json")
    eda_sample_path = os.path.join("data/processed", "eda_sample.csv")

    if os.path.exists(profile_path) and os.path.exists(eda_sample_path):
        logger.info("Loading existing full-dataset profile and stratified EDA sample...")
        with open(profile_path, "r", encoding="utf-8") as f:
            dataset_profile = json.load(f)
        eda_df = pd.read_csv(eda_sample_path)
    else:
        profiler = DataProfiler()
        dataset_profile = profiler.run()
        eda_df = pd.read_csv(eda_sample_path)

    # 2. Exploratory Data Analysis
    eda_insights_path = os.path.join(reports_dir, "eda_insights.json")
    if not (skip_baselines and os.path.exists(eda_insights_path)):
        eda = EDAAnalyzer()
        eda.generate_all(eda_df, dataset_profile)
    else:
        logger.info("Reusing existing EDA artifacts (--skip-baselines).")

    # 3. Load Stratified Modeling Dataset & Run Data Cleaning Audit
    loader = DataLoader()
    raw_df = loader.load_data()

    cleaner = DataCleaner()
    cleaned_df, _ = cleaner.audit_and_clean(raw_df, drop_duplicates=True, save_report=True)

    # 4. Feature Engineering
    fe = FeatureEngineer()
    engineered_df = fe.transform_df(cleaned_df)

    # 5. Stratified Train/Test Split BEFORE any fitting, scaling, selection, or resampling
    prep = DataPreprocessor()
    X_train, X_test, y_train, y_test = prep.split_data(engineered_df)
    raw_test_df = cleaned_df.loc[X_test.index].copy()

    # Training-only imputation fit
    cleaner.fit_imputer(X_train)
    X_train = cleaner.transform_imputer(X_train)
    X_test = cleaner.transform_imputer(X_test)

    # 6. Multicollinearity (VIF) & Feature Selection strictly on Training Data
    vif_path = os.path.join(reports_dir, "vif_analysis.csv")
    fs_path = os.path.join(reports_dir, "feature_selection_report.csv")
    if not (skip_baselines and os.path.exists(vif_path) and os.path.exists(fs_path)):
        selector = FeatureSelectorAnalyzer()
        selector.compute_vif(X_train)
        selector.rank_features(X_train, y_train)
    else:
        logger.info("Reusing existing VIF & feature selection reports (--skip-baselines).")

    # 7. Fit ColumnTransformer on X_train ONLY
    prep_path = os.path.join("artifacts/models", "preprocessor.joblib")
    if skip_baselines and os.path.exists(prep_path):
        prep.load_pipeline()
        X_train_trans = prep.transform(X_train)
    else:
        X_train_trans = prep.fit_transform(X_train)
        prep.save_pipeline()
    X_test_trans = prep.transform(X_test)

    # 8. Imbalance Strategy Ablation + 6-Model Stratified CV & Comparison
    trainer = ModelTrainer()
    cv_path = "artifacts/evaluation/cv_results.csv"
    if skip_baselines and os.path.exists(cv_path):
        logger.info("Using existing CV & model comparison artifacts (--skip-baselines)...")
        cv_df = pd.read_csv(cv_path).sort_values(
            by=["CV_F1_Mean", "CV_PR_AUC_Mean"], ascending=False
        ).reset_index(drop=True)
        cv_df.to_csv(cv_path, index=False)
        best_candidate = trainer.get_best_model_name(cv_df)
    else:
        trainer.run_imbalance_ablation(X_train_trans, y_train, X_test_trans, y_test)
        comparison_df, cv_df = trainer.train_baseline_models(
            X_train_trans, y_train, X_test_trans, y_test, prep.feature_names_out_
        )
        best_candidate = trainer.get_best_model_name(cv_df)

    # 9. Optuna Tuning + Out-of-Fold Threshold Optimization
    tuner = ModelTuner()
    tune_results = tuner.tune_model(X_train_trans, y_train, best_candidate, n_trials=n_tune_trials)
    best_model = tuner.train_final_model(X_train_trans, y_train, tune_results)

    # 10. Held-Out Test Evaluation & Business Impact
    evaluator = ModelEvaluator()
    eval_report = evaluator.evaluate(X_test_trans, y_test, raw_test_df=raw_test_df)

    # Save representative test transactions (all frauds + sample legit) for Dashboard XAI
    y_test_prob = best_model.predict_proba(X_test_trans)[:, 1]
    raw_test_df["actual_isFraud"] = y_test.values
    raw_test_df["predicted_prob"] = y_test_prob
    fraud_rows = raw_test_df[raw_test_df["actual_isFraud"] == 1]
    legit_rows = raw_test_df[raw_test_df["actual_isFraud"] == 0].sample(
        n=min(400, int((raw_test_df["actual_isFraud"] == 0).sum())), random_state=42
    )
    test_sample_df = pd.concat([fraud_rows, legit_rows], ignore_index=True)
    test_sample_df.to_csv("artifacts/evaluation/test_sample_transactions.csv", index=False)

    # 11. Explainable AI (SHAP Global + Local Waterfalls)
    explainer = FraudExplainer()
    fraud_idx = np.where(y_test.values == 1)[0]
    legit_idx = np.where(y_test.values == 0)[0]
    rng = np.random.default_rng(42)
    sample_legit_idx = rng.choice(legit_idx, size=min(800, len(legit_idx)), replace=False)
    shap_indices = np.concatenate([fraud_idx, sample_legit_idx])
    X_shap_sample = X_test_trans[shap_indices]

    explainer.save_global_importance_plots(X_shap_sample, prep.feature_names_out_)

    if len(fraud_idx) > 0:
        highest_fraud_pos = fraud_idx[int(np.argmax(y_test_prob[fraud_idx]))]
        explainer.save_local_waterfall_plot(
            X_test_trans[highest_fraud_pos],
            prep.feature_names_out_,
            filename="shap_waterfall_fraud.png",
            title="SHAP Local Waterfall — Confirmed Fraudulent Transaction",
        )
    if len(legit_idx) > 0:
        lowest_legit_pos = legit_idx[int(np.argmin(y_test_prob[legit_idx]))]
        explainer.save_local_waterfall_plot(
            X_test_trans[lowest_legit_pos],
            prep.feature_names_out_,
            filename="shap_waterfall_legit.png",
            title="SHAP Local Waterfall — Confirmed Legitimate Transaction",
        )

    logger.info("Pipeline execution finished cleanly!")
    print("\n=== BEST MODEL EVALUATION SUMMARY ===")
    print(f"Best Model: {eval_report['model_name']}")
    print(f"OOF Tuned Threshold: {eval_report['best_threshold']:.4f}")
    print("Test Metrics (Tuned):", json.dumps(eval_report["metrics_at_opt"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run End-to-End Fraud Analytics Pipeline")
    parser.add_argument("--n-trials", type=int, default=6, help="Optuna tuning trials")
    parser.add_argument("--skip-baselines", action="store_true", help="Reuse existing CV/baseline artifacts")
    args = parser.parse_args()
    run_end_to_end(n_tune_trials=args.n_trials, skip_baselines=args.skip_baselines)
