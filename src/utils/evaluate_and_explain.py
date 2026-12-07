"""
src/utils/evaluate_and_explain.py
---------------------------------
Standalone helper to run evaluation and SHAP explainability on existing trained artifacts.
"""

import numpy as np

from src.evaluation.evaluator import ModelEvaluator
from src.explainability.explain import FraudExplainer
from src.feature_engineering.features import FeatureEngineer
from src.preprocessing.cleaner import DataCleaner
from src.preprocessing.data_loader import DataLoader
from src.preprocessing.preprocessor import DataPreprocessor
from src.utils.logger import get_logger

logger = get_logger("evaluate_and_explain")


def main() -> None:
    logger.info("Running evaluation and SHAP explainability workflow...")

    loader = DataLoader()
    raw_df = loader.load_data()
    cleaned_df, _ = DataCleaner().audit_and_clean(raw_df, save_report=False)

    fe = FeatureEngineer()
    engineered_df = fe.transform_df(cleaned_df)

    prep = DataPreprocessor()
    _, X_test, _, y_test = prep.split_data(engineered_df)
    raw_test_df = cleaned_df.loc[X_test.index].copy()

    prep.load_pipeline()
    X_test_trans = prep.transform(X_test)

    evaluator = ModelEvaluator()
    evaluator.evaluate(X_test_trans, y_test, raw_test_df=raw_test_df)

    explainer = FraudExplainer()
    fraud_idx = np.where(y_test.values == 1)[0]
    legit_idx = np.where(y_test.values == 0)[0]
    rng = np.random.default_rng(42)
    sample_legit = rng.choice(legit_idx, size=min(800, len(legit_idx)), replace=False)
    shap_idx = np.concatenate([fraud_idx, sample_legit])
    explainer.save_global_importance_plots(X_test_trans[shap_idx], prep.feature_names_out_)

    logger.info("Evaluation and SHAP assets generated successfully!")


if __name__ == "__main__":
    main()
