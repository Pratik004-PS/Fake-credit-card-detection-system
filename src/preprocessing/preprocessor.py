"""
src/preprocessing/preprocessor.py
---------------------------------
Leakage-free Scikit-Learn preprocessing pipeline.
Combines RobustScaler (heavy-tailed financial amounts & balances),
StandardScaler (bounded/cyclical/log features), OneHotEncoder (transaction type),
and passthrough for binary risk indicators.
"""

import os
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

from src.utils.logger import get_logger

logger = get_logger("preprocessor")


def load_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class DataPreprocessor:
    """Builds, fits (on train only), saves, and applies ColumnTransformer pipelines."""

    def __init__(self, config_path: str = "config/config.yaml"):
        self.config = load_config(config_path)
        self.target_col = self.config["features"]["target"]
        self.drop_cols = self.config["features"]["drop_cols"]
        self.artifact_dir = self.config["models"]["artifact_dir"]
        self.preprocessor_filename = self.config["models"]["saved_preprocessor"]

        self.cat_cols: List[str] = list(self.config["features"]["categorical"])

        # Heavy-tailed financial amounts, balances, and discrepancies -> RobustScaler
        self.robust_num_cols: List[str] = [
            "amount",
            "oldbalanceOrg",
            "newbalanceOrig",
            "oldbalanceDest",
            "newbalanceDest",
            "errorBalanceOrig",
            "errorBalanceDest",
            "balance_delta_orig",
            "balance_delta_dest",
            "amountOrigRatio",
            "amountDestRatio",
        ]

        # Bounded / cyclical / log-compressed continuous features -> StandardScaler
        self.std_num_cols: List[str] = [
            "log_amount",
            "step",
            "hour",
            "day",
            "hour_sin",
            "hour_cos",
        ]

        # Binary engineered flags -> passthrough
        self.pass_through_cols: List[str] = [
            "is_weekend",
            "is_high_risk_hour",
            "isHighValue",
            "is_zero_amount",
            "is_account_drained",
            "origZeroBalance",
            "destZeroBalance",
            "isMerchantDest",
            "is_fraud_eligible_type",
        ]

        self.pipeline: ColumnTransformer | None = None
        self.feature_names_out_: List[str] = []

    def split_data(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Stratified train/test split performed BEFORE any fitting or resampling."""
        logger.info("Splitting dataset into stratified train and test splits...")
        X = df.drop(
            columns=[self.target_col] + [c for c in self.drop_cols if c in df.columns],
            errors="ignore",
        )
        y = df[self.target_col].astype(np.int8)

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.config["data"]["test_size"],
            random_state=self.config["data"]["random_state"],
            stratify=y,
        )

        logger.info(
            f"Train split: {len(X_train):,} samples (Fraud: {int(y_train.sum()):,}) | "
            f"Test split: {len(X_test):,} samples (Fraud: {int(y_test.sum()):,})"
        )
        return X_train, X_test, y_train, y_test

    def build_pipeline(self) -> ColumnTransformer:
        """Create scikit-learn ColumnTransformer using RobustScaler + StandardScaler + OneHotEncoder."""
        logger.info("Building ColumnTransformer preprocessing pipeline...")

        robust_transformer = Pipeline(steps=[("robust_scaler", RobustScaler())])
        std_transformer = Pipeline(steps=[("standard_scaler", StandardScaler())])
        categorical_transformer = Pipeline(
            steps=[("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
        )

        preprocessor = ColumnTransformer(
            transformers=[
                ("robust_num", robust_transformer, self.robust_num_cols),
                ("std_num", std_transformer, self.std_num_cols),
                ("cat", categorical_transformer, self.cat_cols),
                ("pass", "passthrough", self.pass_through_cols),
            ],
            remainder="drop",
        )

        self.pipeline = preprocessor
        return preprocessor

    def fit_transform(self, X_train: pd.DataFrame) -> np.ndarray:
        """Fit preprocessing pipeline strictly on training split and transform."""
        if self.pipeline is None:
            self.build_pipeline()

        logger.info("Fitting preprocessing pipeline on training data only...")
        X_train_transformed = self.pipeline.fit_transform(X_train)
        self.save_feature_names()
        return X_train_transformed

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transform validation/test/inference records using fitted pipeline."""
        if self.pipeline is None:
            raise RuntimeError("Pipeline is not fitted yet. Call fit_transform or load_pipeline first.")
        return self.pipeline.transform(X)

    def save_feature_names(self) -> None:
        """Extract exact output feature names matching ColumnTransformer column order."""
        cat_encoder = self.pipeline.named_transformers_["cat"].named_steps["onehot"]
        cat_features = list(cat_encoder.get_feature_names_out(self.cat_cols))
        self.feature_names_out_ = (
            self.robust_num_cols + self.std_num_cols + cat_features + self.pass_through_cols
        )
        logger.info(f"Preprocessed feature count: {len(self.feature_names_out_)}")

    def save_pipeline(self) -> None:
        """Persist fitted ColumnTransformer and output feature names to disk."""
        os.makedirs(self.artifact_dir, exist_ok=True)
        path = os.path.join(self.artifact_dir, self.preprocessor_filename)
        payload = {
            "pipeline": self.pipeline,
            "feature_names_out": self.feature_names_out_,
        }
        joblib.dump(payload, path)
        logger.info(f"Preprocessing pipeline saved to {path}")

    def load_pipeline(self) -> ColumnTransformer:
        """Load fitted preprocessor pipeline from disk."""
        path = os.path.join(self.artifact_dir, self.preprocessor_filename)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Saved pipeline not found at {path}")
        payload = joblib.load(path)
        self.pipeline = payload["pipeline"]
        self.feature_names_out_ = payload["feature_names_out"]
        logger.info(f"Preprocessing pipeline loaded from {path}")
        return self.pipeline

    def transform_single_record(self, record: Dict[str, Any]) -> np.ndarray:
        """Transform a single engineered transaction dict into model input matrix."""
        if self.pipeline is None:
            self.load_pipeline()

        df = pd.DataFrame([record])
        required_cols = (
            self.robust_num_cols + self.std_num_cols + self.cat_cols + self.pass_through_cols
        )
        for col in required_cols:
            if col not in df.columns:
                df[col] = "TRANSFER" if col in self.cat_cols else 0.0

        return self.transform(df)
