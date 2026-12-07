"""
src/feature_engineering/feature_selector.py
-------------------------------------------
Multicollinearity (VIF) and Leakage-Free Feature Selection analysis.
Runs strictly on training data to rank feature predictive power via
Mutual Information and Tree Importance without peeking at test data.
"""

import json
import os
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LinearRegression

from src.feature_engineering.features import FEATURE_RATIONALE
from src.utils.logger import get_logger

logger = get_logger("feature_selector")


class FeatureSelectorAnalyzer:
    """Computes VIF multicollinearity and Mutual Information / tree-based feature rankings."""

    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)
        self.reports_dir = self.config["models"].get("reports_dir", "artifacts/reports")
        self.random_state = self.config["data"]["random_state"]
        os.makedirs(self.reports_dir, exist_ok=True)

    def compute_vif(self, X_train_num: pd.DataFrame, max_rows: int = 50000) -> pd.DataFrame:
        """
        Compute Variance Inflation Factor (VIF = 1 / (1 - R^2)) for numeric features
        strictly on training data.
        """
        logger.info("Computing Variance Inflation Factor (VIF) on training numeric features...")
        df_sub = X_train_num.select_dtypes(include=[np.number]).copy()
        if len(df_sub) > max_rows:
            df_sub = df_sub.sample(n=max_rows, random_state=self.random_state)

        # Drop zero-variance columns before regression
        non_const_cols = [c for c in df_sub.columns if df_sub[c].std() > 1e-9]
        df_sub = df_sub[non_const_cols].astype(np.float64).fillna(0.0)

        # Standardize for numerical stability on huge financial balances
        stds = df_sub.std().replace(0, 1.0)
        df_scaled = (df_sub - df_sub.mean()) / stds

        vif_rows: List[Dict[str, Any]] = []
        reg = LinearRegression()
        cols = list(df_scaled.columns)
        for col in cols:
            others = [c for c in cols if c != col]
            reg.fit(df_scaled[others].values, df_scaled[col].values)
            r2 = float(reg.score(df_scaled[others].values, df_scaled[col].values))
            r2 = min(max(r2, 0.0), 0.999999)
            vif = float(1.0 / (1.0 - r2))
            severity = (
                "Severe (>10)" if vif > 10 else ("Moderate (5-10)" if vif > 5 else "Low (<5)")
            )
            vif_rows.append(
                {
                    "Feature": col,
                    "R_Squared": round(r2, 4),
                    "VIF": round(vif, 2),
                    "Collinearity_Level": severity,
                }
            )

        vif_df = pd.DataFrame(vif_rows).sort_values("VIF", ascending=False).reset_index(drop=True)
        vif_path = os.path.join(self.reports_dir, "vif_analysis.csv")
        vif_df.to_csv(vif_path, index=False)
        logger.info(f"VIF analysis saved to {vif_path}")
        return vif_df

    def rank_features(
        self, X_train: pd.DataFrame, y_train: pd.Series, max_rows: int = 60000
    ) -> pd.DataFrame:
        """
        Rank numeric/encoded training features using Mutual Information and
        a balanced shallow Random Forest (leakage-free: training split only).
        """
        logger.info("Running leakage-free feature selection (Mutual Information + RF Importance)...")
        X_num = X_train.select_dtypes(include=[np.number]).copy().fillna(0.0)
        if len(X_num) > max_rows:
            # Stratified subsample from X_train only
            pos_idx = y_train[y_train == 1].index
            neg_idx = y_train[y_train == 0].index.to_series().sample(
                n=min(max_rows - len(pos_idx), len(y_train[y_train == 0])),
                random_state=self.random_state,
            ).index
            sel_idx = pos_idx.append(neg_idx)
            X_sub = X_num.loc[sel_idx]
            y_sub = y_train.loc[sel_idx]
        else:
            X_sub = X_num
            y_sub = y_train

        mi_scores = mutual_info_classif(
            X_sub.values, y_sub.values, random_state=self.random_state
        )

        rf = RandomForestClassifier(
            n_estimators=80,
            max_depth=10,
            class_weight="balanced",
            random_state=self.random_state,
            n_jobs=-1,
        )
        rf.fit(X_sub.values, y_sub.values)

        rows = []
        for col, mi, rf_imp in zip(X_sub.columns, mi_scores, rf.feature_importances_):
            meta = FEATURE_RATIONALE.get(col, {})
            rows.append(
                {
                    "Feature": col,
                    "Mutual_Information": round(float(mi), 5),
                    "RF_Gini_Importance": round(float(rf_imp), 5),
                    "Category": meta.get("category", "Raw Predictor"),
                    "Rationale": meta.get("rationale", "Core PaySim transaction attribute."),
                }
            )

        rank_df = (
            pd.DataFrame(rows)
            .sort_values(by=["Mutual_Information", "RF_Gini_Importance"], ascending=False)
            .reset_index(drop=True)
        )
        out_path = os.path.join(self.reports_dir, "feature_selection_report.csv")
        rank_df.to_csv(out_path, index=False)

        rationale_path = os.path.join(self.reports_dir, "feature_rationale.json")
        with open(rationale_path, "w", encoding="utf-8") as f:
            json.dump(FEATURE_RATIONALE, f, indent=2)

        logger.info(f"Feature selection report saved to {out_path}")
        return rank_df
